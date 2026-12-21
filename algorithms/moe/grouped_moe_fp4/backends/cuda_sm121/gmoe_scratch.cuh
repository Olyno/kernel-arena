// SM121 caller-owned workspace contract for moe/grouped_moe_fp4:
// activation scratch is sized by launch geometry (tokens*top_k*inter floats), kept at
// GMOE_WS_ALIGN-byte alignment, and never shared across concurrent streams. Callers with
// their own scratch hand it to grouped_moe_fp4_cuda_launch_ws; the legacy entry point
// acquires from a per-stream pool built on the stream-ordered allocator, so a release is
// stream-ordered on the stream that used the block and no caller path performs a
// device-wide synchronisation or serialises behind another stream's scratch.
#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include <mutex>

#define GMOE_WS_ALIGN 256u
#define GMOE_WS_SLOTS 8

namespace {

inline size_t gmoe_ws_used_bytes(int tokens, int top_k, int inter) {
    if (tokens <= 0 || top_k <= 0 || inter <= 0) return 0u;
    return static_cast<size_t>(tokens) * static_cast<size_t>(top_k) *
           static_cast<size_t>(inter) * sizeof(float);
}

inline size_t gmoe_ws_align_up(size_t bytes) {
    return (bytes + (GMOE_WS_ALIGN - 1u)) & ~(static_cast<size_t>(GMOE_WS_ALIGN) - 1u);
}

// One slot per active stream. `reserved` is what the block asked the allocator for
// (used + alignment headroom); `used` is the geometry byte count of the last acquire.
struct GmoeScratchSlot {
    cudaStream_t stream = nullptr;
    void* base = nullptr;
    void* aligned = nullptr;
    size_t reserved = 0u;
    size_t used = 0u;
};

std::mutex g_gmoe_pool_mu;
GmoeScratchSlot g_gmoe_pool[GMOE_WS_SLOTS];
unsigned g_gmoe_evict = 0u;

inline void* gmoe_ws_headroom(void* base) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(base);
    return reinterpret_cast<void*>(
        (raw + (GMOE_WS_ALIGN - 1u)) & ~(static_cast<uintptr_t>(GMOE_WS_ALIGN) - 1u));
}

inline void gmoe_slot_release(GmoeScratchSlot& slot) {
    if (slot.base) cudaFreeAsync(slot.base, slot.stream);
    slot = GmoeScratchSlot{};
}

// Returns an alignment-honoured block with room for `used` bytes, or null when `used`
// is zero or the stream-ordered allocation failed (the caller then takes the shared-
// memory fallback path, which needs no scratch at all).
inline void* gmoe_scratch_acquire(cudaStream_t stream, size_t used) {
    if (used == 0u) return nullptr;
    const size_t request = used + GMOE_WS_ALIGN;
    std::lock_guard<std::mutex> lock(g_gmoe_pool_mu);
    for (GmoeScratchSlot& slot : g_gmoe_pool) {
        if (slot.stream != stream || !slot.aligned) continue;
        if (slot.reserved >= request) {
            slot.used = used;
            return slot.aligned;
        }
        cudaFreeAsync(slot.base, slot.stream);
        slot.base = nullptr;
        slot.aligned = nullptr;
        slot.reserved = 0u;
        slot.used = 0u;
        if (cudaMallocAsync(&slot.base, request, stream) != cudaSuccess) return nullptr;
        slot.aligned = gmoe_ws_headroom(slot.base);
        slot.reserved = request;
        slot.used = used;
        return slot.aligned;
    }
    GmoeScratchSlot& slot = g_gmoe_pool[g_gmoe_evict % GMOE_WS_SLOTS];
    ++g_gmoe_evict;
    gmoe_slot_release(slot);  // stream-ordered on the victim's own stream: still safe
                              // while that stream's earlier scratch users are pending
    if (cudaMallocAsync(&slot.base, request, stream) != cudaSuccess) return nullptr;
    slot.aligned = gmoe_ws_headroom(slot.base);
    slot.stream = stream;
    slot.reserved = request;
    slot.used = used;
    return slot.aligned;
}

}  // namespace

extern "C" unsigned long long grouped_moe_fp4_workspace_bytes(int tokens, int top_k, int inter) {
    return static_cast<unsigned long long>(gmoe_ws_used_bytes(tokens, top_k, inter));
}

extern "C" unsigned long long grouped_moe_fp4_workspace_reserved(int tokens, int top_k, int inter) {
    const size_t used = gmoe_ws_used_bytes(tokens, top_k, inter);
    return static_cast<unsigned long long>(used == 0u ? 0u : gmoe_ws_align_up(used));
}

extern "C" unsigned int grouped_moe_fp4_workspace_alignment(void) { return GMOE_WS_ALIGN; }

extern "C" void grouped_moe_fp4_scratch_stats(
    unsigned long long* reserved, unsigned long long* used, int* slots
) {
    unsigned long long total_reserved = 0ull, total_used = 0ull;
    int in_use = 0;
    std::lock_guard<std::mutex> lock(g_gmoe_pool_mu);
    for (const GmoeScratchSlot& slot : g_gmoe_pool) {
        if (!slot.aligned) continue;
        ++in_use;
        total_reserved += slot.reserved;
        total_used += slot.used;
    }
    if (reserved) *reserved = total_reserved;
    if (used) *used = total_used;
    if (slots) *slots = in_use;
}

// Completion-safe reset: every block is freed on the stream that owned it, so pending
// scratch users on that stream still see the storage until the stream passes the free.
extern "C" int grouped_moe_fp4_scratch_reset(void) {
    std::lock_guard<std::mutex> lock(g_gmoe_pool_mu);
    int freed = 0;
    for (GmoeScratchSlot& slot : g_gmoe_pool) {
        if (!slot.aligned) continue;
        ++freed;
        gmoe_slot_release(slot);
    }
    return freed;
}
