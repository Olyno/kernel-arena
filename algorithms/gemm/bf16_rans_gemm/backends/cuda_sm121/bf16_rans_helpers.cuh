// SPDX-License-Identifier: Apache-2.0
// Adapted from the B16R v2 exponent-pair rANS BF16 design by Layr Labs.
// Helper header: warp-interleaved kNS=4 12-bit rANS stream with plain cp.async.cg
// 512B double-buffered ring, lop3.b32(0xEA) BF16x2 pack, MMA m16n8k16, and raw fallback.
#ifndef BF16_RANS_HELPERS_CUH
#define BF16_RANS_HELPERS_CUH

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr uint32_t kBrMagic = 0x52363142u;
constexpr uint32_t kBrVersion = 2u;
constexpr uint32_t kBrRansM = 4096u;
constexpr uint32_t kBrRansL = 65536u;
constexpr uint32_t kBrEscSym = 15u;
constexpr int kBrTileN = 32;
constexpr int kBrStepK = 32;
constexpr int kBrRowStride = kBrStepK + 4;
constexpr int kBrNumStates = 4;
constexpr int kBrLanes = 32;
constexpr int kBrRingWords = 512;
constexpr int kBrHalfWords = 256;
constexpr int kBrMaxBatchWords = 128;
constexpr size_t kBrHdrBytes = 48u;
constexpr size_t kBrLutOff = kBrHdrBytes;
constexpr size_t kBrMetaOff = kBrLutOff + static_cast<size_t>(kBrRansM) * 4u;
constexpr size_t kBrStreamStateBytes = static_cast<size_t>(kBrNumStates * kBrLanes) * 4u;
constexpr size_t kBrSubSmBytes = static_cast<size_t>(kBrLanes) * 16u;

__host__ __device__ __forceinline__ size_t br_align16(const size_t value) {
    return (value + 15u) & ~static_cast<size_t>(15u);
}

__host__ __device__ __forceinline__ uint32_t br_load_u32(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0])
        | (static_cast<uint32_t>(ptr[1]) << 8)
        | (static_cast<uint32_t>(ptr[2]) << 16)
        | (static_cast<uint32_t>(ptr[3]) << 24);
}

__device__ __forceinline__ uint32_t br_smem_u32(const void* ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
    (void)ptr;
    return 0u;
#endif
}

// Plain 16B cp.async.cg without cache-hint descriptors to avoid sm_121a odd-UR hazards.
__device__ __forceinline__ void br_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(br_smem_u32(dst)), "l"(src) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void br_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int GROUP_COUNT>
__device__ __forceinline__ void br_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(GROUP_COUNT) : "memory");
#endif
}

__device__ __forceinline__ uint32_t br_pack_bf16x2_u16(
    const uint32_t sm_pair,
    const uint32_t exp0,
    const uint32_t exp1
) {
    const uint32_t sm0 = sm_pair & 0xFFu;
    const uint32_t sm1 = (sm_pair >> 8) & 0xFFu;
    const uint32_t sm_packed = ((sm0 & 0x80u) << 8)
        | (sm0 & 0x7Fu)
        | ((sm1 & 0x80u) << 24)
        | ((sm1 & 0x7Fu) << 16);
    const uint32_t exp_shifted = (exp0 << 7) | (exp1 << 23);
    const uint32_t mask = 0x807F807Fu;
    uint32_t out = 0u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(sm_packed), "r"(mask), "r"(exp_shifted));
#else
    out = (sm_packed & mask) | exp_shifted;
#endif
    return out;
}

__device__ __forceinline__ uint32_t br_f2bf16x2(const float lo, const float hi) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
    uint32_t word = 0u;
    memcpy(&word, &pair, sizeof(word));
    return word;
}

__device__ __forceinline__ void br_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Warp-interleaved kNS=4 rANS stream backed by a 512B x 2 double-buffered SMEM ring.
struct BrWarpStream {
    uint16_t* wbuf;
    const uint16_t* rans_ptr;
    const uint8_t* esc_ptr;
    uint32_t state0;
    uint32_t state1;
    uint32_t state2;
    uint32_t state3;
    uint32_t w_rd;
    uint32_t w_next_load;
    uint32_t w_total_words;
    uint32_t epos;
    uint32_t lane_lt;
    uint32_t base_exp;
    int lane;
    int w_avail;
    int next_half;
    int inflight;

    __device__ __forceinline__ void init(
        uint16_t* ring_ptr,
        const uint32_t* init_states,
        const uint16_t* stream_rans,
        const uint32_t rans_words,
        const uint8_t* stream_esc,
        const uint32_t exp_base,
        const int lane_id
    ) {
        wbuf = ring_ptr;
        rans_ptr = stream_rans;
        esc_ptr = stream_esc;
        state0 = __ldg(init_states + lane_id);
        state1 = __ldg(init_states + kBrLanes + lane_id);
        state2 = __ldg(init_states + kBrLanes * 2 + lane_id);
        state3 = __ldg(init_states + kBrLanes * 3 + lane_id);
        w_rd = 0u;
        w_total_words = rans_words;
        epos = 0u;
        lane_lt = (1u << lane_id) - 1u;
        base_exp = exp_base;
        lane = lane_id;

        const int lane_off = lane_id * 8;
        br_cp16(wbuf + lane_off, rans_ptr + lane_off);
        br_cp_commit();
        br_cp_wait<0>();
        __syncwarp();

        w_next_load = static_cast<uint32_t>(kBrHalfWords);
        w_avail = kBrHalfWords;
        next_half = kBrHalfWords;
        inflight = 0;

        if (w_next_load < w_total_words) {
            br_cp16(wbuf + next_half + lane_off, rans_ptr + w_next_load + lane_off);
            br_cp_commit();
            w_next_load += static_cast<uint32_t>(kBrHalfWords);
            next_half ^= kBrHalfWords;
            inflight = 1;
        }
    }

    __device__ __forceinline__ void ensure_ready() {
        if (w_avail < kBrMaxBatchWords && inflight != 0) {
            br_cp_wait<0>();
            __syncwarp();
            w_avail += kBrHalfWords;
            inflight = 0;
        }

        // Only overwrite next_half once all unread words live in the opposite half.
        if (
            inflight == 0
            && w_avail <= kBrHalfWords
            && w_next_load < w_total_words
        ) {
            const int lane_off = lane * 8;
            br_cp16(wbuf + next_half + lane_off, rans_ptr + w_next_load + lane_off);
            br_cp_commit();
            w_next_load += static_cast<uint32_t>(kBrHalfWords);
            next_half ^= kBrHalfWords;
            inflight = 1;
        }
    }

    __device__ __forceinline__ void drain() {
        if (inflight != 0) {
            br_cp_wait<0>();
            __syncwarp();
            inflight = 0;
        }
    }

    __device__ __forceinline__ uint32_t unmap_exp_warp(const uint32_t sym4) {
        const bool is_esc = (sym4 == kBrEscSym);
        const uint32_t esc_mask = __ballot_sync(0xFFFFFFFFu, is_esc);
        uint32_t exp_val = (sym4 == 0u) ? 0u : (base_exp + (sym4 - 1u));

        if (esc_mask != 0u) {
            if (is_esc) {
                const uint32_t rank = static_cast<uint32_t>(__popc(esc_mask & lane_lt));
                exp_val = static_cast<uint32_t>(__ldg(esc_ptr + epos + rank));
            }
            epos += static_cast<uint32_t>(__popc(esc_mask));
        }

        return exp_val;
    }

    __device__ __forceinline__ void decode4(
        const uint32_t* __restrict__ lut,
        const uint32_t sm_pair0,
        const uint32_t sm_pair1,
        const uint32_t sm_pair2,
        const uint32_t sm_pair3,
        uint32_t& out0,
        uint32_t& out1,
        uint32_t& out2,
        uint32_t& out3
    ) {
        ensure_ready();

        // Phase 1: Issue all 4 LUT lookups and IMAD updates back-to-back (4x ILP).
        const uint32_t lut_mask = kBrRansM - 1u;
        const uint32_t entry0 = lut[state0 & lut_mask];
        const uint32_t entry1 = lut[state1 & lut_mask];
        const uint32_t entry2 = lut[state2 & lut_mask];
        const uint32_t entry3 = lut[state3 & lut_mask];

        state0 = (((entry0 >> 8) & 0xFFFu) + 1u) * (state0 >> 12) + (entry0 >> 20);
        state1 = (((entry1 >> 8) & 0xFFFu) + 1u) * (state1 >> 12) + (entry1 >> 20);
        state2 = (((entry2 >> 8) & 0xFFFu) + 1u) * (state2 >> 12) + (entry2 >> 20);
        state3 = (((entry3 >> 8) & 0xFFFu) + 1u) * (state3 >> 12) + (entry3 >> 20);

        // Phase 2: Coalesced warp ballots and prefix sums for all 4 states.
        const bool need0 = (state0 < kBrRansL);
        const bool need1 = (state1 < kBrRansL);
        const bool need2 = (state2 < kBrRansL);
        const bool need3 = (state3 < kBrRansL);
        const uint32_t mask0 = __ballot_sync(0xFFFFFFFFu, need0);
        const uint32_t mask1 = __ballot_sync(0xFFFFFFFFu, need1);
        const uint32_t mask2 = __ballot_sync(0xFFFFFFFFu, need2);
        const uint32_t mask3 = __ballot_sync(0xFFFFFFFFu, need3);
        const uint32_t cnt0 = static_cast<uint32_t>(__popc(mask0));
        const uint32_t cnt1 = static_cast<uint32_t>(__popc(mask1));
        const uint32_t cnt2 = static_cast<uint32_t>(__popc(mask2));
        const uint32_t cnt3 = static_cast<uint32_t>(__popc(mask3));
        const uint32_t pos0 = w_rd;
        const uint32_t pos1 = pos0 + cnt0;
        const uint32_t pos2 = pos1 + cnt1;
        const uint32_t pos3 = pos2 + cnt2;
        const uint32_t total = cnt0 + cnt1 + cnt2 + cnt3;
        const uint32_t ring_mask = static_cast<uint32_t>(kBrRingWords - 1);

        w_rd = (pos0 + total) & ring_mask;
        w_avail -= static_cast<int>(total);

        // Phase 3: Conditional renorms from contiguous warp-shared SMEM ring.
        if (need0) {
            const uint32_t rank0 = static_cast<uint32_t>(__popc(mask0 & lane_lt));
            state0 = (state0 << 16) | static_cast<uint32_t>(wbuf[(pos0 + rank0) & ring_mask]);
        }

        if (need1) {
            const uint32_t rank1 = static_cast<uint32_t>(__popc(mask1 & lane_lt));
            state1 = (state1 << 16) | static_cast<uint32_t>(wbuf[(pos1 + rank1) & ring_mask]);
        }

        if (need2) {
            const uint32_t rank2 = static_cast<uint32_t>(__popc(mask2 & lane_lt));
            state2 = (state2 << 16) | static_cast<uint32_t>(wbuf[(pos2 + rank2) & ring_mask]);
        }

        if (need3) {
            const uint32_t rank3 = static_cast<uint32_t>(__popc(mask3 & lane_lt));
            state3 = (state3 << 16) | static_cast<uint32_t>(wbuf[(pos3 + rank3) & ring_mask]);
        }

        // Phase 4: Unmap exponents (single VOTE.ANY fast path when no escapes occur).
        const uint32_t sym0 = entry0 & 0xFFu;
        const uint32_t sym1 = entry1 & 0xFFu;
        const uint32_t sym2 = entry2 & 0xFFu;
        const uint32_t sym3 = entry3 & 0xFFu;
        const uint32_t s0l = sym0 & 0x0Fu;
        const uint32_t s0h = (sym0 >> 4) & 0x0Fu;
        const uint32_t s1l = sym1 & 0x0Fu;
        const uint32_t s1h = (sym1 >> 4) & 0x0Fu;
        const uint32_t s2l = sym2 & 0x0Fu;
        const uint32_t s2h = (sym2 >> 4) & 0x0Fu;
        const uint32_t s3l = sym3 & 0x0Fu;
        const uint32_t s3h = (sym3 >> 4) & 0x0Fu;
        const bool any_esc_lane =
            (s0l == kBrEscSym) || (s0h == kBrEscSym)
            || (s1l == kBrEscSym) || (s1h == kBrEscSym)
            || (s2l == kBrEscSym) || (s2h == kBrEscSym)
            || (s3l == kBrEscSym) || (s3h == kBrEscSym);
        const bool has_esc = (__any_sync(0xFFFFFFFFu, any_esc_lane) != 0);

        if (!has_esc) {
            const uint32_t e0l = (s0l == 0u) ? 0u : (base_exp + (s0l - 1u));
            const uint32_t e0h = (s0h == 0u) ? 0u : (base_exp + (s0h - 1u));
            const uint32_t e1l = (s1l == 0u) ? 0u : (base_exp + (s1l - 1u));
            const uint32_t e1h = (s1h == 0u) ? 0u : (base_exp + (s1h - 1u));
            const uint32_t e2l = (s2l == 0u) ? 0u : (base_exp + (s2l - 1u));
            const uint32_t e2h = (s2h == 0u) ? 0u : (base_exp + (s2h - 1u));
            const uint32_t e3l = (s3l == 0u) ? 0u : (base_exp + (s3l - 1u));
            const uint32_t e3h = (s3h == 0u) ? 0u : (base_exp + (s3h - 1u));

            out0 = br_pack_bf16x2_u16(sm_pair0, e0l, e0h);
            out1 = br_pack_bf16x2_u16(sm_pair1, e1l, e1h);
            out2 = br_pack_bf16x2_u16(sm_pair2, e2l, e2h);
            out3 = br_pack_bf16x2_u16(sm_pair3, e3l, e3h);
        } else {
            const uint32_t e0l = unmap_exp_warp(s0l);
            const uint32_t e0h = unmap_exp_warp(s0h);
            const uint32_t e1l = unmap_exp_warp(s1l);
            const uint32_t e1h = unmap_exp_warp(s1h);
            const uint32_t e2l = unmap_exp_warp(s2l);
            const uint32_t e2h = unmap_exp_warp(s2h);
            const uint32_t e3l = unmap_exp_warp(s3l);
            const uint32_t e3h = unmap_exp_warp(s3h);

            out0 = br_pack_bf16x2_u16(sm_pair0, e0l, e0h);
            out1 = br_pack_bf16x2_u16(sm_pair1, e1l, e1h);
            out2 = br_pack_bf16x2_u16(sm_pair2, e2l, e2h);
            out3 = br_pack_bf16x2_u16(sm_pair3, e3l, e3h);
        }
    }
};

__global__ void __launch_bounds__(128) br_raw_fallback_kernel(
    const int num_m,
    const int num_n,
    const int num_k,
    const float* __restrict__ input_x,
    const uint8_t* __restrict__ blob,
    float* __restrict__ out
) {
    const int col_n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (col_n >= num_n) return;

    const uint16_t* w_row = reinterpret_cast<const uint16_t*>(blob) + static_cast<size_t>(col_n) * num_k;

    for (int row_m = 0; row_m < num_m; ++row_m) {
        const float* x_row = input_x + static_cast<size_t>(row_m) * num_k;
        float acc = 0.0f;

        for (int col_k = 0; col_k < num_k; ++col_k) {
            const float x_val = __bfloat162float(__float2bfloat16_rn(x_row[col_k]));
            uint16_t bits = w_row[col_k];
            if ((bits & 0x7F80u) == 0x7F80u) bits = 0u;
            const uint32_t w_u32 = static_cast<uint32_t>(bits) << 16;
            float w_val = 0.0f;
            memcpy(&w_val, &w_u32, sizeof(w_val));
            acc += x_val * w_val;
        }

        out[static_cast<size_t>(row_m) * num_n + col_n] = acc;
    }
}

}  // namespace

#endif  // BF16_RANS_HELPERS_CUH
