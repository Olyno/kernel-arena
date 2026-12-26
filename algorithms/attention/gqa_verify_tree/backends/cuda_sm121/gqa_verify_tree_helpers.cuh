// SPDX-License-Identifier: Apache-2.0
// Adapted from the gqa16_decode tree-verify remap design by Layr Labs.
// Helper header: warp reductions, plain cp.async.cg staging (0 odd-UR descriptors),
// vector load/store traits, 5-bit packed + parent-index tree decode, and generic kernel.
#ifndef GQA_VERIFY_TREE_HELPERS_CUH
#define GQA_VERIFY_TREE_HELPERS_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kGvtMaxQ = 32;
constexpr int kGvtThreads = 128;
constexpr int kGvtWarps = kGvtThreads / 32;
constexpr int kGvtRemapPackedTag = -1;
constexpr int kGvtRemapParentTag = -2;
constexpr int kGvtPackedDepthLimit = 6;

template <int VEC_W>
struct GvtVecTraits;

template <>
struct GvtVecTraits<2> {
    using Vec = float2;

    __device__ __forceinline__ static Vec zero() {
        return make_float2(0.0f, 0.0f);
    }

    __device__ __forceinline__ static float dot(const Vec& lhs, const Vec& rhs, float acc) {
        acc = fmaf(lhs.x, rhs.x, acc);
        return fmaf(lhs.y, rhs.y, acc);
    }

    __device__ __forceinline__ static void accum(Vec& out_vec, const Vec& val_vec, const float prob, const float alpha) {
        out_vec.x = fmaf(prob, val_vec.x, out_vec.x * alpha);
        out_vec.y = fmaf(prob, val_vec.y, out_vec.y * alpha);
    }

    __device__ __forceinline__ static Vec scale(const Vec& vec, const float factor) {
        return make_float2(vec.x * factor, vec.y * factor);
    }
};

template <>
struct GvtVecTraits<4> {
    using Vec = float4;

    __device__ __forceinline__ static Vec zero() {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __device__ __forceinline__ static float dot(const Vec& lhs, const Vec& rhs, float acc) {
        acc = fmaf(lhs.x, rhs.x, acc);
        acc = fmaf(lhs.y, rhs.y, acc);
        acc = fmaf(lhs.z, rhs.z, acc);
        return fmaf(lhs.w, rhs.w, acc);
    }

    __device__ __forceinline__ static void accum(Vec& out_vec, const Vec& val_vec, const float prob, const float alpha) {
        out_vec.x = fmaf(prob, val_vec.x, out_vec.x * alpha);
        out_vec.y = fmaf(prob, val_vec.y, out_vec.y * alpha);
        out_vec.z = fmaf(prob, val_vec.z, out_vec.z * alpha);
        out_vec.w = fmaf(prob, val_vec.w, out_vec.w * alpha);
    }

    __device__ __forceinline__ static Vec scale(const Vec& vec, const float factor) {
        return make_float4(vec.x * factor, vec.y * factor, vec.z * factor, vec.w * factor);
    }
};

__device__ __forceinline__ float gvt_warp_sum_f32(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }

    return value;
}

__device__ __forceinline__ void gvt_cp16(void* const dst, const void* const src) {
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

template <int PENDING>
__device__ __forceinline__ void gvt_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(PENDING));
#endif
}

__device__ __forceinline__ int gvt_prefix_start(const int pos_q, const int prefix_len, const int window_left) {
    int prefix_start = 0;

    if (window_left >= 0 && pos_q > window_left) {
        prefix_start = pos_q - window_left;
    }

    if (prefix_start > prefix_len) prefix_start = prefix_len;
    return prefix_start;
}

__device__ __forceinline__ int gvt_tree_mode(const int32_t* __restrict__ tree_remap) {
    if (tree_remap == nullptr) return 0;
    if (tree_remap[0] == kGvtRemapPackedTag) return 1;
    if (tree_remap[0] == kGvtRemapParentTag) return 2;
    return 0;
}

// Rebuilds ancestor slot order in shared memory (zero local-memory stack usage).
__device__ __forceinline__ int gvt_decode_parent_chain(
    const int query_token,
    const int q_tokens,
    const int32_t* __restrict__ tree_remap,
    int* const shared_slots
) {
    int depth = 0;
    int cur = query_token;
    uint32_t visited = 0u;

    while (cur >= 0 && cur < q_tokens && depth < q_tokens) {
        const uint32_t bit = 1u << cur;
        if ((visited & bit) != 0u) break;
        visited |= bit;
        shared_slots[depth] = cur;
        ++depth;
        cur = tree_remap[1 + cur];
    }

    for (int i = 0; i < depth / 2; ++i) {
        const int swapped = shared_slots[i];
        shared_slots[i] = shared_slots[depth - 1 - i];
        shared_slots[depth - 1 - i] = swapped;
    }

    return depth;
}

__device__ __forceinline__ void gvt_decode_tree_row(
    const int qt,
    const int prefix_len,
    const int window_left,
    const int32_t* __restrict__ tree_remap,
    int& tree_mode,
    int& seq_sub,
    int& base_sub,
    uint32_t& remap_packed,
    int& pos_q,
    int& prefix_start
) {
    tree_mode = gvt_tree_mode(tree_remap);
    seq_sub = qt + 1;
    base_sub = 0;
    remap_packed = 0u;
    pos_q = prefix_len + qt;

    if (tree_mode == 1) {
        seq_sub = tree_remap[1 + 3 * qt + 0];
        base_sub = tree_remap[1 + 3 * qt + 1];
        remap_packed = static_cast<uint32_t>(tree_remap[1 + 3 * qt + 2]);
        if (seq_sub < 0) seq_sub = 0;
        pos_q = prefix_len + (seq_sub > 0 ? seq_sub - 1 : 0);
    }

    prefix_start = gvt_prefix_start(pos_q, prefix_len, window_left);
}

__device__ __forceinline__ int gvt_draft_slot(
    const int step_idx,
    const int tree_mode,
    const int base_sub,
    const uint32_t remap_packed,
    const int* const shared_slots,
    const int q_tokens
) {
    int slot = step_idx;

    if (tree_mode == 1) {
        slot = (step_idx < kGvtPackedDepthLimit)
            ? (base_sub + static_cast<int>((remap_packed >> (5 * step_idx)) & 0x1Fu))
            : (base_sub + step_idx);
    } else if (tree_mode == 2) {
        slot = shared_slots[step_idx];
    }

    return (slot >= 0 && slot < q_tokens) ? slot : -1;
}

// Generic warp-per-(qt, qh) fallback for arbitrary head_dim D, gqa > 16, or unaligned buffers.
__global__ void __launch_bounds__(kGvtThreads) gvt_generic_kernel(
    const int q_tokens,
    const int Q_heads,
    const int KV_heads,
    const int D,
    const int prefix_len,
    const int window_left,
    const float scale,
    const float* __restrict__ q,
    const float* __restrict__ k_prefix,
    const float* __restrict__ v_prefix,
    const float* __restrict__ k_draft,
    const float* __restrict__ v_draft,
    const int32_t* __restrict__ tree_remap,
    float* __restrict__ out
) {
    __shared__ int shared_slots[kGvtMaxQ];
    __shared__ int shared_seq_sub;

    const int tid = static_cast<int>(threadIdx.x);
    const int qt = static_cast<int>(blockIdx.y);
    const int qh = static_cast<int>(blockIdx.x) * kGvtWarps + (tid >> 5);
    const int lane = tid & 31;
    if (qt >= q_tokens) return;

    int tree_mode = 0;
    int seq_sub = 0;
    int base_sub = 0;
    int pos_q = 0;
    int prefix_start = 0;
    uint32_t remap_packed = 0u;
    gvt_decode_tree_row(
        qt, prefix_len, window_left, tree_remap,
        tree_mode, seq_sub, base_sub, remap_packed, pos_q, prefix_start
    );

    if (tree_mode == 2) {
        if (tid == 0) {
            shared_seq_sub = gvt_decode_parent_chain(qt, q_tokens, tree_remap, shared_slots);
        }

        __syncthreads();
        seq_sub = shared_seq_sub;
        pos_q = prefix_len + (seq_sub > 0 ? seq_sub - 1 : 0);
        prefix_start = gvt_prefix_start(pos_q, prefix_len, window_left);
    }

    if (qh >= Q_heads) return;

    const int gqa_ratio = Q_heads / KV_heads;
    const int kvh = qh / gqa_ratio;
    const size_t kv_tok_stride = static_cast<size_t>(KV_heads) * static_cast<size_t>(D);
    const size_t qo_off = (static_cast<size_t>(qt) * static_cast<size_t>(Q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(D);
    const float* const query_ptr = q + qo_off;
    float* const out_ptr = out + qo_off;

    for (int i = lane; i < D; i += 32) {
        out_ptr[i] = 0.0f;
    }

    float max_score = -1e30f;
    float sum_exp = 0.0f;

    auto step_kv = [&](const float* const key_ptr, const float* const val_ptr) {
        float dot = 0.0f;

        for (int i = lane; i < D; i += 32) {
            dot = fmaf(__ldg(query_ptr + i), __ldg(key_ptr + i), dot);
        }

        const float score = gvt_warp_sum_f32(dot) * scale;
        const float max_new = fmaxf(score, max_score);
        const float alpha = (sum_exp > 0.0f) ? expf(max_score - max_new) : 0.0f;
        const float weight = expf(score - max_new);
        sum_exp = sum_exp * alpha + weight;
        max_score = max_new;

        for (int i = lane; i < D; i += 32) {
            out_ptr[i] = fmaf(weight, __ldg(val_ptr + i), out_ptr[i] * alpha);
        }
    };

    for (int pk = prefix_start; pk < prefix_len; ++pk) {
        const size_t off = static_cast<size_t>(pk) * kv_tok_stride + static_cast<size_t>(kvh) * static_cast<size_t>(D);
        step_kv(k_prefix + off, v_prefix + off);
    }

    for (int step_idx = 0; step_idx < seq_sub; ++step_idx) {
        const int pos_k = prefix_len + step_idx;
        if (window_left >= 0 && pos_k < pos_q - window_left) continue;
        const int slot = gvt_draft_slot(step_idx, tree_mode, base_sub, remap_packed, shared_slots, q_tokens);
        if (slot < 0) continue;
        const size_t off = static_cast<size_t>(slot) * kv_tok_stride + static_cast<size_t>(kvh) * static_cast<size_t>(D);
        step_kv(k_draft + off, v_draft + off);
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    for (int i = lane; i < D; i += 32) {
        out_ptr[i] *= inv_sum;
    }
}

}  // namespace

#endif  // GQA_VERIFY_TREE_HELPERS_CUH
