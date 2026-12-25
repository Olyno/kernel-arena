// SPDX-License-Identifier: Apache-2.0
// Adapted from the gqa16_decode tree-verify remap design by Layr Labs.
// Helper header: warp reductions, plain cp.async.cg staging (0 odd-UR descriptors),
// 5-bit packed tree remap decoding, and generic fallback kernel.
#ifndef GQA_VERIFY_TREE_HELPERS_CUH
#define GQA_VERIFY_TREE_HELPERS_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kGvtMaxQ = 32;
constexpr int kGvtTileK = 16;
constexpr int kGvtThreads = 128;
constexpr int kGvtWarps = kGvtThreads / 32;

__device__ __forceinline__ float gvt_warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void gvt_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void gvt_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void gvt_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void gvt_decode_tree_row(
    int qt, int prefix_len, int window_left,
    const int32_t* __restrict__ tree_remap,
    int& use_tree, int& seq_sub, int& base_sub, uint32_t& remap_packed,
    int& pos_q, int& prefix_start
) {
    use_tree = (tree_remap != nullptr && tree_remap[0] == -1) ? 1 : 0;
    seq_sub = qt + 1;
    base_sub = 0;
    remap_packed = 0u;
    pos_q = prefix_len + qt;
    if (use_tree) {
        seq_sub = tree_remap[1 + 3 * qt + 0];
        base_sub = tree_remap[1 + 3 * qt + 1];
        remap_packed = static_cast<uint32_t>(tree_remap[1 + 3 * qt + 2]);
        if (seq_sub < 0) seq_sub = 0;
        pos_q = prefix_len + (seq_sub > 0 ? seq_sub - 1 : 0);
    }
    prefix_start = 0;
    if (window_left >= 0 && pos_q > window_left) {
        prefix_start = pos_q - window_left;
    }
    if (prefix_start > prefix_len) prefix_start = prefix_len;
}

__device__ __forceinline__ int gvt_draft_slot(
    int j, int use_tree, int base_sub, uint32_t remap_packed, int q_tokens
) {
    const int slot = use_tree
        ? ((j < 6) ? (base_sub + static_cast<int>((remap_packed >> (5 * j)) & 0x1Fu))
                   : (base_sub + j))
        : j;
    return (slot >= 0 && slot < q_tokens) ? slot : -1;
}

// Generic warp-per-(qt, qh) fallback for arbitrary head_dim D or non-aligned buffers.
__global__ void __launch_bounds__(128) gvt_generic_kernel(
    int q_tokens, int Q_heads, int KV_heads, int D,
    int prefix_len, int window_left, float scale,
    const float* __restrict__ q,
    const float* __restrict__ k_prefix,
    const float* __restrict__ v_prefix,
    const float* __restrict__ k_draft,
    const float* __restrict__ v_draft,
    const int32_t* __restrict__ tree_remap,
    float* __restrict__ out
) {
    const int qh = static_cast<int>(blockIdx.x) * kGvtWarps + static_cast<int>(threadIdx.x >> 5);
    const int qt = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (qt >= q_tokens || qh >= Q_heads) return;

    const int gqa = Q_heads / KV_heads;
    const int kvh = qh / gqa;
    const size_t kv_tok_stride = static_cast<size_t>(KV_heads) * static_cast<size_t>(D);
    const float* qp = q + (static_cast<size_t>(qt) * Q_heads + qh) * D;
    float* op = out + (static_cast<size_t>(qt) * Q_heads + qh) * D;

    int use_tree = 0, seq_sub = 0, base_sub = 0, pos_q = 0, prefix_start = 0;
    uint32_t remap_packed = 0u;
    gvt_decode_tree_row(qt, prefix_len, window_left, tree_remap,
                        use_tree, seq_sub, base_sub, remap_packed, pos_q, prefix_start);

    for (int d = lane; d < D; d += 32) op[d] = 0.0f;
    float m = -1e30f;
    float l = 0.0f;

    auto step_kv = [&](const float* kp, const float* vp) {
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) dot = fmaf(qp[d], kp[d], dot);
        const float sc = gvt_warp_sum_f32(dot) * scale;
        const float m_new = fmaxf(sc, m);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        l = l * alpha + p;
        m = m_new;
        for (int d = lane; d < D; d += 32) op[d] = fmaf(p, vp[d], op[d] * alpha);
    };

    for (int pk = prefix_start; pk < prefix_len; ++pk) {
        const size_t off = static_cast<size_t>(pk) * kv_tok_stride + static_cast<size_t>(kvh) * D;
        step_kv(k_prefix + off, v_prefix + off);
    }
    const int n_draft = use_tree ? seq_sub : (qt + 1);
    for (int j = 0; j < n_draft; ++j) {
        const int pos_k = prefix_len + j;
        if (window_left >= 0 && pos_k < pos_q - window_left) continue;
        const int slot = gvt_draft_slot(j, use_tree, base_sub, remap_packed, q_tokens);
        if (slot < 0) continue;
        const size_t off = static_cast<size_t>(slot) * kv_tok_stride + static_cast<size_t>(kvh) * D;
        step_kv(k_draft + off, v_draft + off);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = lane; d < D; d += 32) op[d] *= inv_l;
}

}  // namespace

#endif  // GQA_VERIFY_TREE_HELPERS_CUH
