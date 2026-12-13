// KVCC (arXiv:2612.16243) Zero-Allocation KV Plugin C++ ABI Specification.
// Provides a CUDA-Graph-safe POD descriptor struct and inline device/host hooks
// for composable KV eviction, mixed-precision quantization, two-limb margin gating,
// and sparse page selection without dynamic allocation or host synchronization.
#pragma once

#include <stdint.h>

#if defined(__CUDACC__)
#define KVCC_HD __host__ __device__ __forceinline__
#define KVCC_DEV __device__ __forceinline__
#else
#define KVCC_HD inline
#define KVCC_DEV inline
#endif

namespace kvcc {

enum KvccQuantMode : uint32_t {
    KVCC_QUANT_NONE       = 0u,
    KVCC_QUANT_INT8_SYM   = 1u,  // Per-group symmetric INT8 (amax / 127)
    KVCC_QUANT_RES2B      = 2u,  // AQUA-KV (arXiv:2501.19392) 6b base + 2b residual
    KVCC_QUANT_TWOLIMB_M4 = 3u,  // ZenMargin two-limb NVFP4/INT4 with online margin gate
    KVCC_QUANT_MIXED_4_8  = 4u,  // Mixed 4/8-bit saliency-gated tile storage
};

enum KvccPolicyFlags : uint32_t {
    KVCC_FLAG_NONE           = 0u,
    KVCC_FLAG_CUDA_GRAPH     = 1u << 0,  // Descriptor immutable during graph replay
    KVCC_FLAG_EVICT_SINK     = 1u << 1,  // Pin attention-sink prefix tokens
    KVCC_FLAG_EVICT_RECENT   = 1u << 2,  // Pin sliding recent window tokens
    KVCC_FLAG_SPARSE_PAGES   = 1u << 3,  // Enable block-sparse page predicate mask
    KVCC_FLAG_MARGIN_GATE    = 1u << 4,  // Enable online 1%-5% residual margin gate
};

// Fixed-size POD descriptor passed by value to CUDA Graph captured kernels.
// Zero pointers to host memory, zero heap allocations, 64-byte aligned.
struct alignas(64) KvccPluginDesc {
    uint32_t abi_version;      // Set to 0x00010000u
    uint32_t quant_mode;       // KvccQuantMode
    uint32_t policy_flags;     // Bitmask of KvccPolicyFlags
    uint32_t group_size;       // Elements per quantization group (e.g. 64)

    int32_t  n_kv_heads;       // KV head count
    int32_t  head_dim;         // Head dimension
    int32_t  sink_tokens;      // Protected prefix sink count
    int32_t  recent_window;    // Protected recent sliding window count

    int32_t  page_tokens;      // Tokens per KV page
    int32_t  max_pages;        // Fixed graph-capacity page count
    float    margin_threshold; // Online margin gate threshold (0.01f .. 0.05f)
    float    evict_keep_ratio; // Fraction of non-pinned KV blocks retained (0..1]

    // Non-owning device workspace pointers pre-allocated before CUDA Graph capture.
    void*    k_storage;        // Quantized K payload buffer
    void*    v_storage;        // Quantized V payload buffer
    float*   k_scales;         // Per-group K scales
    float*   v_scales;         // Per-group V scales
    uint8_t* page_prec_mask;   // Per-page bit/precision flag (0: 4-bit/skip, 1: 8-bit/keep)
    float*   evict_scores;     // Pre-allocated running attention saliency scores
};

KVCC_HD KvccPluginDesc make_default_desc(
    uint32_t quant_mode,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t group_size,
    int32_t page_tokens,
    int32_t max_pages
) {
    KvccPluginDesc d{};
    d.abi_version = 0x00010000u;
    d.quant_mode = quant_mode;
    d.policy_flags = KVCC_FLAG_CUDA_GRAPH | KVCC_FLAG_EVICT_SINK | KVCC_FLAG_EVICT_RECENT;
    d.group_size = static_cast<uint32_t>(group_size);
    d.n_kv_heads = n_kv_heads;
    d.head_dim = head_dim;
    d.sink_tokens = 4;
    d.recent_window = 64;
    d.page_tokens = page_tokens;
    d.max_pages = max_pages;
    d.margin_threshold = 0.03f;
    d.evict_keep_ratio = 1.0f;
    return d;
}

KVCC_HD bool kvcc_is_token_pinned(const KvccPluginDesc& d, int32_t tok_pos, int32_t seq_len) {
    if ((d.policy_flags & KVCC_FLAG_EVICT_SINK) && tok_pos < d.sink_tokens) {
        return true;
    }
    if ((d.policy_flags & KVCC_FLAG_EVICT_RECENT) && tok_pos >= (seq_len - d.recent_window)) {
        return true;
    }
    return false;
}

KVCC_HD bool kvcc_page_is_high_prec(const KvccPluginDesc& d, int32_t kv_head, int32_t page_id) {
    if (!d.page_prec_mask || page_id < 0 || page_id >= d.max_pages) {
        return true;
    }
    const uint32_t idx = static_cast<uint32_t>(page_id) * static_cast<uint32_t>(d.n_kv_heads) +
                         static_cast<uint32_t>(kv_head);
    return (d.page_prec_mask[idx] & 1u) != 0u;
}

KVCC_HD bool kvcc_margin_gate_triggered(const KvccPluginDesc& d, float abs_residual, float amax) {
    if ((d.policy_flags & KVCC_FLAG_MARGIN_GATE) == 0u || amax <= 0.0f) {
        return false;
    }
    return abs_residual > (d.margin_threshold * amax);
}

KVCC_DEV void kvcc_pack_sym_int8_pair(
    float val, float inv_scale, int8_t& out_q, uint8_t& out_res2
) {
#if defined(__CUDACC__)
    const float clamped = fmaxf(-127.0f, fminf(127.0f, val * inv_scale));
    const int32_t qi = static_cast<int32_t>(rintf(clamped));
    out_q = static_cast<int8_t>(qi);
    out_res2 = static_cast<uint8_t>(qi & 3);
#else
    float scaled = val * inv_scale;
    if (scaled > 127.0f) scaled = 127.0f;
    if (scaled < -127.0f) scaled = -127.0f;
    const int32_t qi = static_cast<int32_t>(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
    out_q = static_cast<int8_t>(qi);
    out_res2 = static_cast<uint8_t>(qi & 3);
#endif
}

}  // namespace kvcc
