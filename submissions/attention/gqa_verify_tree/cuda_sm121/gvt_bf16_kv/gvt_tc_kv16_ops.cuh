#pragma once

// PTX Tensor-Core m16n8k16 traits, swizzled cp.async helpers, and tree-mask metadata
// builder for SM121a BF16/FP16 KV Flash-Decode tree-verify GQA attention.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "../../../../../algorithms/attention/gqa_verify_tree/backends/cuda_sm121/gqa_verify_tree_helpers.cuh"

namespace gvt_tc16 {

constexpr float kLog2e = 1.4426950408889634074f;
constexpr int kTileM = 16;
constexpr int kTileN = 16;
constexpr int kWarps = 4;

template <typename KvT>
struct TcOps;

template <>
struct TcOps<__nv_bfloat16> {
    using Pair = __nv_bfloat162;

    __device__ __forceinline__ static unsigned pack_f2(const float lhs, const float rhs) {
        const Pair pair = __floats2bfloat162_rn(lhs, rhs);
        return *reinterpret_cast<const unsigned*>(&pair);
    }

    __device__ __forceinline__ static void mma(
        float& d0, float& d1, float& d2, float& d3,
        const unsigned a0, const unsigned a1, const unsigned a2, const unsigned a3,
        const unsigned b0, const unsigned b1
    ) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
};

template <>
struct TcOps<__half> {
    using Pair = __half2;

    __device__ __forceinline__ static unsigned pack_f2(const float lhs, const float rhs) {
        const Pair pair = __floats2half2_rn(lhs, rhs);
        return *reinterpret_cast<const unsigned*>(&pair);
    }

    __device__ __forceinline__ static void mma(
        float& d0, float& d1, float& d2, float& d3,
        const unsigned a0, const unsigned a1, const unsigned a2, const unsigned a3,
        const unsigned b0, const unsigned b1
    ) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
};

__device__ __forceinline__ void ldmatrix_x2(const void* ptr, unsigned& r0, unsigned& r1) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(sa));
}

__device__ __forceinline__ void ldmatrix_x2_t(const void* ptr, unsigned& r0, unsigned& r1) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(sa));
}

__device__ __forceinline__ float fast_exp2(const float val) {
    float out = 0.0f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(val));
    return out;
}

__device__ __forceinline__ float reduce4_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
    return fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
}

__device__ __forceinline__ float reduce4_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    return val + __shfl_xor_sync(0xffffffffu, val, 1);
}

__device__ __forceinline__ int swz128b(const int row, const int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ void cp_kv16(void* dst, const void* src, const bool valid) {
    if (valid) {
        gvt_cp16(dst, src);
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// Compute per-query (pos_q, pstart, anc_mask) and per-slot draft depth in shared memory.
__device__ __forceinline__ void build_tree_meta(
    const int tid,
    const int q_tokens,
    const int qt_base,
    const int qt_blk,
    const int prefix_len,
    const int window_left,
    const int32_t* __restrict__ tree_remap,
    int* s_pstart,
    int* s_pos_q,
    uint32_t* s_anc_mask,
    int* s_slot_depth
) {
    const int tree_mode = gvt_tree_mode(tree_remap);
    if (tid < q_tokens) {
        int depth = tid;
        if (tree_mode == 1) {
            const int seq_sub = tree_remap[1 + 3 * tid + 0];
            depth = (seq_sub > 0) ? (seq_sub - 1) : 0;
        } else if (tree_mode == 2) {
            int cur = tid;
            int steps = 0;
            uint32_t visited = 0u;
            while (cur >= 0 && cur < q_tokens && steps < q_tokens) {
                const uint32_t bit = 1u << cur;
                if ((visited & bit) != 0u) break;
                visited |= bit;
                ++steps;
                cur = tree_remap[1 + cur];
            }
            depth = (steps > 0) ? (steps - 1) : 0;
        }
        s_slot_depth[tid] = depth;
    }

    if (tid < qt_blk) {
        const int qt_cur = qt_base + tid;
        uint32_t mask = 0u;
        int pos_q = prefix_len;
        int pstart = prefix_len;
        if (qt_cur < q_tokens) {
            if (tree_mode == 0) {
                pos_q = prefix_len + qt_cur;
                for (int s = 0; s <= qt_cur; ++s) mask |= (1u << s);
            } else if (tree_mode == 1) {
                const int seq_sub = tree_remap[1 + 3 * qt_cur + 0];
                const int base_sub = tree_remap[1 + 3 * qt_cur + 1];
                const uint32_t packed = static_cast<uint32_t>(tree_remap[1 + 3 * qt_cur + 2]);
                const int lim = (seq_sub > 0) ? seq_sub : 0;
                pos_q = prefix_len + (lim > 0 ? lim - 1 : 0);
                for (int st = 0; st < lim; ++st) {
                    const int slot = (st < kGvtPackedDepthLimit)
                        ? (base_sub + static_cast<int>((packed >> (5 * st)) & 0x1Fu))
                        : (base_sub + st);
                    if (slot >= 0 && slot < q_tokens) mask |= (1u << slot);
                }
            } else {
                int cur = qt_cur;
                int steps = 0;
                while (cur >= 0 && cur < q_tokens && steps < q_tokens) {
                    const uint32_t bit = 1u << cur;
                    if ((mask & bit) != 0u) break;
                    mask |= bit;
                    ++steps;
                    cur = tree_remap[1 + cur];
                }
                pos_q = prefix_len + (steps > 0 ? steps - 1 : 0);
            }
            pstart = gvt_prefix_start(pos_q, prefix_len, window_left);
        }
        s_pos_q[tid] = pos_q;
        s_pstart[tid] = pstart;
        s_anc_mask[tid] = mask;
    }
}

}  // namespace gvt_tc16
