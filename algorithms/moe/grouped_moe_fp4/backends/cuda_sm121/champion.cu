// SM121 Challenger (`grouped_moe_full4_ldg`) for moe/grouped_moe_fp4:
// Unbranched Full4 (nr==4 / nc==4) specialization over (hidden%32==0, inter%32==0) fast path +
// +4-float bank-free SMEM padding + coalesced float4 weight/scale __ldg and float4 stores, 0 spills.
// Activation scratch is a caller-owned, geometry-sized workspace (gmoe_scratch.cuh):
// grouped_moe_fp4_cuda_launch_ws takes the caller's scratch, the legacy entry point acquires a
// stream-isolated block from the per-stream pool, and no shared mutable device global exists.
// When neither scratch source works, the shared-memory fallback kernels
// (gmoe_generic_fallback.cuh) cover any geometry with zero scratch.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "fused_swiglu_finalize.cuh"
#include "gmoe_e2m1.cuh"
#include "gmoe_generic_fallback.cuh"
#include "gmoe_scratch.cuh"

namespace {

__global__ void __launch_bounds__(256) gmoe_gate_up_u4_bf_kernel(
    int tokens, int hidden, int inter, int top_k,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ gate_w_fp4,
    const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4,
    const float* __restrict__ up_scales,
    float* __restrict__ act_out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j0 = static_cast<int>(blockIdx.x) * 32 + warp * 4;
    const int k = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(blockIdx.z);
    if (t >= tokens || k >= top_k) return;

    // Padded SMEM: 9 float4s per 32-float chunk avoids 32-way bank conflicts across lanes.
    extern __shared__ float4 smem_x4[];
    const float4* __restrict__ xt4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * hidden);
    const int hidden4 = hidden >> 2;
    for (int i = tid; i < hidden4; i += 256) {
        const int g2 = i >> 3;
        const int sub = i & 7;
        smem_x4[g2 * 9 + sub] = __ldg(xt4 + i);
    }
    __syncthreads();

    if (j0 >= inter) return;

    const int ex = __ldg(expert_ids + t * top_k + k);
    const int groups_h = hidden >> 4;
    const int groups_h2 = groups_h >> 1;
    const size_t gu_bytes_e = static_cast<size_t>(inter) * (hidden >> 1);
    const size_t gu_sc_e = static_cast<size_t>(inter) * groups_h;

    const uint4* __restrict__ gp = reinterpret_cast<const uint4*>(
        gate_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j0) * (hidden >> 1));
    const float2* __restrict__ gs = reinterpret_cast<const float2*>(
        gate_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j0) * groups_h);
    const uint4* __restrict__ up = reinterpret_cast<const uint4*>(
        up_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j0) * (hidden >> 1));
    const float2* __restrict__ us = reinterpret_cast<const float2*>(
        up_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j0) * groups_h);

    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;
    for (int g2 = lane; g2 < groups_h2; g2 += 32) {
        const float4 a0 = smem_x4[g2 * 9 + 0];
        const float4 a1 = smem_x4[g2 * 9 + 1];
        const float4 a2 = smem_x4[g2 * 9 + 2];
        const float4 a3 = smem_x4[g2 * 9 + 3];
        const float4 b0 = smem_x4[g2 * 9 + 4];
        const float4 b1 = smem_x4[g2 * 9 + 5];
        const float4 b2 = smem_x4[g2 * 9 + 6];
        const float4 b3 = smem_x4[g2 * 9 + 7];

        {
            const uint4 gw = __ldg(gp + g2);
            const float2 gsc = __ldg(gs + g2);
            const uint4 uw = __ldg(up + g2);
            const float2 usc = __ldg(us + g2);
            ga0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.x, gw.y), a0, a1, a2, a3), gsc.x, ga0);
            ga0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.z, gw.w), b0, b1, b2, b3), gsc.y, ga0);
            ua0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.x, uw.y), a0, a1, a2, a3), usc.x, ua0);
            ua0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.z, uw.w), b0, b1, b2, b3), usc.y, ua0);
        }
        {
            const uint4 gw = __ldg(gp + groups_h2 + g2);
            const float2 gsc = __ldg(gs + groups_h2 + g2);
            const uint4 uw = __ldg(up + groups_h2 + g2);
            const float2 usc = __ldg(us + groups_h2 + g2);
            ga1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.x, gw.y), a0, a1, a2, a3), gsc.x, ga1);
            ga1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.z, gw.w), b0, b1, b2, b3), gsc.y, ga1);
            ua1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.x, uw.y), a0, a1, a2, a3), usc.x, ua1);
            ua1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.z, uw.w), b0, b1, b2, b3), usc.y, ua1);
        }
        {
            const uint4 gw = __ldg(gp + 2 * groups_h2 + g2);
            const float2 gsc = __ldg(gs + 2 * groups_h2 + g2);
            const uint4 uw = __ldg(up + 2 * groups_h2 + g2);
            const float2 usc = __ldg(us + 2 * groups_h2 + g2);
            ga2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.x, gw.y), a0, a1, a2, a3), gsc.x, ga2);
            ga2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.z, gw.w), b0, b1, b2, b3), gsc.y, ga2);
            ua2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.x, uw.y), a0, a1, a2, a3), usc.x, ua2);
            ua2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.z, uw.w), b0, b1, b2, b3), usc.y, ua2);
        }
        {
            const uint4 gw = __ldg(gp + 3 * groups_h2 + g2);
            const float2 gsc = __ldg(gs + 3 * groups_h2 + g2);
            const uint4 uw = __ldg(up + 3 * groups_h2 + g2);
            const float2 usc = __ldg(us + 3 * groups_h2 + g2);
            ga3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.x, gw.y), a0, a1, a2, a3), gsc.x, ga3);
            ga3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.z, gw.w), b0, b1, b2, b3), gsc.y, ga3);
            ua3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.x, uw.y), a0, a1, a2, a3), usc.x, ua3);
            ua3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.z, uw.w), b0, b1, b2, b3), usc.y, ua3);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ga0 += __shfl_xor_sync(0xffffffffu, ga0, off);
        ua0 += __shfl_xor_sync(0xffffffffu, ua0, off);
        ga1 += __shfl_xor_sync(0xffffffffu, ga1, off);
        ua1 += __shfl_xor_sync(0xffffffffu, ua1, off);
        ga2 += __shfl_xor_sync(0xffffffffu, ga2, off);
        ua2 += __shfl_xor_sync(0xffffffffu, ua2, off);
        ga3 += __shfl_xor_sync(0xffffffffu, ga3, off);
        ua3 += __shfl_xor_sync(0xffffffffu, ua3, off);
    }

    if (lane == 0) {
        const size_t base = (static_cast<size_t>(t) * top_k + k) * inter + j0;
        *reinterpret_cast<float4*>(act_out + base) = make_float4(
            (ga0 / (1.0f + __expf(-ga0))) * ua0,
            (ga1 / (1.0f + __expf(-ga1))) * ua1,
            (ga2 / (1.0f + __expf(-ga2))) * ua2,
            (ga3 / (1.0f + __expf(-ga3))) * ua3);
    }
}

__global__ void __launch_bounds__(256) gmoe_down_u4_bf_kernel(
    int tokens, int hidden, int inter, int top_k,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ act_in,
    const uint8_t* __restrict__ down_w_fp4,
    const float* __restrict__ down_scales,
    float* __restrict__ out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c_base = static_cast<int>(blockIdx.x) * 32 + warp * 4;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= tokens) return;

    extern __shared__ float4 smem_a4[];
    const int tk_inter4 = (top_k * inter) >> 2;
    const float4* __restrict__ src_a4 = reinterpret_cast<const float4*>(
        act_in + static_cast<size_t>(t) * top_k * inter);
    for (int i = tid; i < tk_inter4; i += 256) {
        const int g2 = i >> 3;
        const int sub = i & 7;
        smem_a4[g2 * 9 + sub] = src_a4[i];
    }
    __syncthreads();

    if (c_base >= hidden) return;

    const int groups_i = inter >> 4;
    const int groups_i2 = groups_i >> 1;
    const int padded_stride_k = groups_i2 * 9;
    const size_t dn_bytes_e = static_cast<size_t>(hidden) * (inter >> 1);
    const size_t dn_sc_e = static_cast<size_t>(hidden) * groups_i;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int ex = __ldg(expert_ids + t * top_k + k);
        const float wt = __ldg(expert_weights + t * top_k + k);
        const uint4* __restrict__ dp = reinterpret_cast<const uint4*>(
            down_w_fp4 + static_cast<size_t>(ex) * dn_bytes_e + static_cast<size_t>(c_base) * (inter >> 1));
        const float2* __restrict__ ds = reinterpret_cast<const float2*>(
            down_scales + static_cast<size_t>(ex) * dn_sc_e + static_cast<size_t>(c_base) * groups_i);
        const float4* __restrict__ ka4 = smem_a4 + static_cast<size_t>(k) * padded_stride_k;

        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        for (int g2 = lane; g2 < groups_i2; g2 += 32) {
            const float4 a0 = ka4[g2 * 9 + 0];
            const float4 a1 = ka4[g2 * 9 + 1];
            const float4 a2 = ka4[g2 * 9 + 2];
            const float4 a3 = ka4[g2 * 9 + 3];
            const float4 b0 = ka4[g2 * 9 + 4];
            const float4 b1 = ka4[g2 * 9 + 5];
            const float4 b2 = ka4[g2 * 9 + 6];
            const float4 b3 = ka4[g2 * 9 + 7];
            {
                const uint4 dw = __ldg(dp + g2);
                const float2 sc = __ldg(ds + g2);
                da0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.x, dw.y), a0, a1, a2, a3), sc.x, da0);
                da0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.z, dw.w), b0, b1, b2, b3), sc.y, da0);
            }
            {
                const uint4 dw = __ldg(dp + groups_i2 + g2);
                const float2 sc = __ldg(ds + groups_i2 + g2);
                da1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.x, dw.y), a0, a1, a2, a3), sc.x, da1);
                da1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.z, dw.w), b0, b1, b2, b3), sc.y, da1);
            }
            {
                const uint4 dw = __ldg(dp + 2 * groups_i2 + g2);
                const float2 sc = __ldg(ds + 2 * groups_i2 + g2);
                da2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.x, dw.y), a0, a1, a2, a3), sc.x, da2);
                da2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.z, dw.w), b0, b1, b2, b3), sc.y, da2);
            }
            {
                const uint4 dw = __ldg(dp + 3 * groups_i2 + g2);
                const float2 sc = __ldg(ds + 3 * groups_i2 + g2);
                da3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.x, dw.y), a0, a1, a2, a3), sc.x, da3);
                da3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.z, dw.w), b0, b1, b2, b3), sc.y, da3);
            }
        }
        tot0 = fmaf(wt, da0, tot0);
        tot1 = fmaf(wt, da1, tot1);
        tot2 = fmaf(wt, da2, tot2);
        tot3 = fmaf(wt, da3, tot3);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot0 += __shfl_xor_sync(0xffffffffu, tot0, off);
        tot1 += __shfl_xor_sync(0xffffffffu, tot1, off);
        tot2 += __shfl_xor_sync(0xffffffffu, tot2, off);
        tot3 += __shfl_xor_sync(0xffffffffu, tot3, off);
    }
    if (lane == 0) {
        float* yt = out + static_cast<size_t>(t) * hidden + c_base;
        *reinterpret_cast<float4*>(yt) = make_float4(tot0, tot1, tot2, tot3);
    }
}

inline bool gmoe_fast_ready(int group_size, int hidden, int inter, int top_k) {
    const size_t smem_gu = static_cast<size_t>(hidden >> 5) * 9u * sizeof(float4);
    const size_t smem_dn = static_cast<size_t>((top_k * inter) >> 5) * 9u * sizeof(float4);
    return group_size == 16 && (hidden & 31) == 0 && (inter & 31) == 0 &&
           smem_gu <= 49152u && smem_dn <= 49152u;
}

// `ws`/`ws_bytes` carry the caller's geometry-sized scratch into the fast path; a null,
// undersized or misaligned workspace degrades to the per-stream pool, and a failed pool
// acquire (null) degrades to the shared-memory fallback, which needs no scratch at all.
void gmoe_run(
    int tokens, int hidden, int inter, int top_k, int group_size,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* gate_w_fp4, const float* gate_scales,
    const uint8_t* up_w_fp4, const float* up_scales,
    const uint8_t* down_w_fp4, const float* down_scales,
    float* out, float* ws, size_t ws_bytes, cudaStream_t stream
) {
    if (gmoe_fast_ready(group_size, hidden, inter, top_k)) {
        const size_t used = gmoe_ws_used_bytes(tokens, top_k, inter);
        float* act = nullptr;
        if (ws != nullptr && ws_bytes >= used &&
            (reinterpret_cast<uintptr_t>(ws) & (GMOE_WS_ALIGN - 1u)) == 0u) {
            act = ws;
        } else {
            act = static_cast<float*>(gmoe_scratch_acquire(stream, used));
        }
        if (act != nullptr) {
            const size_t smem_gu = static_cast<size_t>(hidden >> 5) * 9u * sizeof(float4);
            const size_t smem_dn = static_cast<size_t>((top_k * inter) >> 5) * 9u * sizeof(float4);
            gmoe_gate_up_u4_bf_kernel<<<dim3((inter + 31) / 32, top_k, tokens), 256, smem_gu, stream>>>(
                tokens, hidden, inter, top_k, x, expert_ids,
                gate_w_fp4, gate_scales, up_w_fp4, up_scales, act
            );
            gmoe_down_u4_bf_kernel<<<dim3((hidden + 31) / 32, tokens), 256, smem_dn, stream>>>(
                tokens, hidden, inter, top_k, expert_ids, expert_weights, act,
                down_w_fp4, down_scales, out
            );
            return;
        }
    }
    const int n_out = tokens * hidden;
    gmoe_zero_out_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(n_out, out);
    const size_t smem = static_cast<size_t>(hidden + inter) * sizeof(float);
    gmoe_generic_tk_kernel<<<dim3(tokens, top_k), 256, smem, stream>>>(
        tokens, hidden, inter, top_k, group_size, x, expert_ids, expert_weights,
        gate_w_fp4, gate_scales, up_w_fp4, up_scales, down_w_fp4, down_scales, out
    );
}

}  // namespace

// Backward-compatible legacy entry point: stream-isolated scratch comes from the
// stream-ordered per-stream pool; it never serialises behind another stream's scratch.
extern "C" void grouped_moe_fp4_cuda_launch(
    int tokens, int hidden, int inter, int n_experts, int top_k, int group_size,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* gate_w_fp4, const float* gate_scales,
    const uint8_t* up_w_fp4, const float* up_scales,
    const uint8_t* down_w_fp4, const float* down_scales,
    float* out, cudaStream_t stream
) {
    (void)n_experts;
    gmoe_run(tokens, hidden, inter, top_k, group_size,
             x, expert_ids, expert_weights,
             gate_w_fp4, gate_scales, up_w_fp4, up_scales,
             down_w_fp4, down_scales, out, nullptr, 0u, stream);
}

// Caller-owned workspace entry point: `ws` must hold grouped_moe_fp4_workspace_bytes(
// tokens, top_k, inter) bytes at GMOE_WS_ALIGN-byte alignment. No allocation, copy,
// event or synchronisation happens here, so the launch is legal to capture into a graph.
extern "C" void grouped_moe_fp4_cuda_launch_ws(
    int tokens, int hidden, int inter, int n_experts, int top_k, int group_size,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* gate_w_fp4, const float* gate_scales,
    const uint8_t* up_w_fp4, const float* up_scales,
    const uint8_t* down_w_fp4, const float* down_scales,
    float* out, void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    (void)n_experts;
    gmoe_run(tokens, hidden, inter, top_k, group_size,
             x, expert_ids, expert_weights,
             gate_w_fp4, gate_scales, up_w_fp4, up_scales,
             down_w_fp4, down_scales, out,
             static_cast<float*>(ws), static_cast<size_t>(ws_bytes), stream);
}
