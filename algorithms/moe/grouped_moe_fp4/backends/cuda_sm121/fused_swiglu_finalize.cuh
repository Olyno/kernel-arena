// SM121 fused helpers for moe/grouped_moe_fp4:
// 1) swiglu_nvfp4_quant: reads gate/up FP32, computes h = silu(gate)*up in registers,
//    stages h in shared memory only, and writes group-16 NVFP4 (E2M1 packed payload,
//    F8_E4M3FN group scales, per-row FP32 scale2) without ever materializing h in DRAM.
// 2) moe_weighted_finalize: coalesced single-pass weighted expert-sum plus optional
//    shared-expert contribution. Zero register spills, zero global atomics.
// The quantization contract mirrors the CPU C99 oracle exactly (FP64 math, one FP32
// round of h, RNE F8_E4M3 scale encoding, midpoint-rounded E2M1 nibbles).
#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define FUSE_SWQ_THREADS 256
#define FUSE_SWQ_GROUP 16
#define FUSE_SWQ_SMEM_BUDGET 49152u

namespace {

__device__ __forceinline__ float fuse_silu_mul_f32(float g, float u) {
    const double gd = (double)g;
    const double ud = (double)u;
    return (float)((gd / (1.0 + exp(-gd))) * ud);
}

__device__ __forceinline__ uint8_t fuse_fp8_e4m3_code(double v) {
    if (!(v > 0.0)) return 0u;
    if (v >= 464.0) return 0x7Eu;
    int x = 0;
    (void)frexp(v, &x);
    const int E = x - 1;
    double q;
    long mi;
    if (E < -6) {
        q = v * 512.0;
        mi = (long)q;
        const double fr = q - (double)mi;
        if (fr > 0.5 || (fr == 0.5 && (mi & 1L) != 0L)) ++mi;
        if (mi >= 8L) return 0x08u;
        return (uint8_t)mi;
    }
    q = ldexp(v, 3 - E);
    mi = (long)q;
    {
        const double fr = q - (double)mi;
        if (fr > 0.5 || (fr == 0.5 && (mi & 1L) != 0L)) ++mi;
    }
    int e = E;
    if (mi == 16L) { mi = 8L; ++e; }
    const int eb = e + 7;
    if (eb > 15) return 0x7Eu;
    return (uint8_t)((eb << 3) | (int)(mi - 8L));
}

__device__ __forceinline__ double fuse_fp8_e4m3_val(uint8_t code) {
    const int e = code >> 3;
    const int m = code & 7;
    if (e == 0) return (double)m * 0.001953125;
    return ldexp(1.0 + (double)m / 8.0, e - 7);
}

__device__ __forceinline__ uint8_t fuse_e2m1_nib(double q, int neg) {
    uint8_t mag;
    if (q >= 5.0) mag = 7u;
    else if (q >= 3.5) mag = 6u;
    else if (q >= 2.5) mag = 5u;
    else if (q >= 1.75) mag = 4u;
    else if (q >= 1.25) mag = 3u;
    else if (q >= 0.75) mag = 2u;
    else if (q >= 0.25) mag = 1u;
    else mag = 0u;
    return (uint8_t)(mag | (neg ? 8 : 0));
}

/* Shared-memory tree max without warp shuffles; sm_part has blockDim floats,
 * every thread returns with sm_part[0] holding the block max. */
__device__ __forceinline__ float fuse_block_max(float v, float* sm_part) {
    const int tid = static_cast<int>(threadIdx.x);
    sm_part[tid] = v;
    __syncthreads();
    for (int s = FUSE_SWQ_THREADS / 2; s >= 1; s >>= 1) {
        if (tid < s) sm_part[tid] = fmaxf(sm_part[tid], sm_part[tid + s]);
        __syncthreads();
    }
    return sm_part[0];
}

/* Quantize one 16-element group of already-computed h32 values (shared or registers). */
__device__ __forceinline__ void fuse_swq_quant_group(
    const float* hh, int n, double s2d, uint8_t* scale_out, uint8_t* packed8_out
) {
    float gam = 0.0f;
    for (int i = 0; i < n; ++i) gam = fmaxf(gam, fabsf(hh[i]));
    const uint8_t c8 = fuse_fp8_e4m3_code((double)gam / 6.0 / s2d);
    *scale_out = c8;
    const double s_eff = fuse_fp8_e4m3_val(c8) * s2d;
    if (s_eff == 0.0) {
        *reinterpret_cast<uint2*>(packed8_out) = make_uint2(0u, 0u);
        return;
    }
    uint8_t bytes[8];
    for (int p = 0; p < 8; ++p) {
        const float h0 = hh[p * 2];
        const float h1 = hh[p * 2 + 1];
        const uint8_t n0 = fuse_e2m1_nib(fabs((double)h0) / s_eff, signbit(h0) != 0);
        const uint8_t n1 = fuse_e2m1_nib(fabs((double)h1) / s_eff, signbit(h1) != 0);
        bytes[p] = (uint8_t)(n0 | (uint8_t)(n1 << 4));
    }
    uint2 w;
    w.x = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    w.y = (uint32_t)bytes[4] | ((uint32_t)bytes[5] << 8) | ((uint32_t)bytes[6] << 16) | ((uint32_t)bytes[7] << 24);
    *reinterpret_cast<uint2*>(packed8_out) = w;
}

/* Fast path: one block per row, h staged in dynamic shared memory only.
 * Dynamic shared: inter floats + FUSE_SWQ_THREADS partial-max floats. */
__global__ void __launch_bounds__(FUSE_SWQ_THREADS) fuse_swq_smem_kernel(
    int pairs, int inter,
    const float* __restrict__ gate, const float* __restrict__ up,
    uint8_t* __restrict__ q_packed, uint8_t* __restrict__ q_scales, float* __restrict__ q_scale2
) {
    extern __shared__ float sm_h[];
    float* sm_part = sm_h + inter;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int groups = inter / FUSE_SWQ_GROUP;

    const float4* g4 = reinterpret_cast<const float4*>(gate + static_cast<size_t>(row) * inter);
    const float4* u4 = reinterpret_cast<const float4*>(up + static_cast<size_t>(row) * inter);

    float amax_t = 0.0f;
    for (int g0 = tid; g0 < groups; g0 += FUSE_SWQ_THREADS) {
        const int c0 = g0 * (FUSE_SWQ_GROUP / 4);
        for (int c = 0; c < FUSE_SWQ_GROUP / 4; ++c) {
            const float4 gv = __ldg(g4 + c0 + c);
            const float4 uv = __ldg(u4 + c0 + c);
            float* dst = sm_h + g0 * FUSE_SWQ_GROUP + c * 4;
            dst[0] = fuse_silu_mul_f32(gv.x, uv.x);
            dst[1] = fuse_silu_mul_f32(gv.y, uv.y);
            dst[2] = fuse_silu_mul_f32(gv.z, uv.z);
            dst[3] = fuse_silu_mul_f32(gv.w, uv.w);
            amax_t = fmaxf(amax_t, fmaxf(fmaxf(fabsf(dst[0]), fabsf(dst[1])),
                                         fmaxf(fabsf(dst[2]), fabsf(dst[3]))));
        }
    }

    const float rowmax = fuse_block_max(amax_t, sm_part);
    const float scale2 = (float)((double)rowmax / (6.0 * 448.0));
    if (tid == 0) q_scale2[row] = scale2;

    uint8_t* pk = q_packed + static_cast<size_t>(row) * (inter / 2);
    uint8_t* sc = q_scales + static_cast<size_t>(row) * groups;
    if (scale2 == 0.0f) {
        for (int g0 = tid; g0 < groups; g0 += FUSE_SWQ_THREADS) {
            *reinterpret_cast<uint2*>(pk + g0 * 8) = make_uint2(0u, 0u);
            sc[g0] = 0u;
        }
        return;
    }

    const double s2d = (double)scale2;
    for (int g0 = tid; g0 < groups; g0 += FUSE_SWQ_THREADS) {
        fuse_swq_quant_group(sm_h + g0 * FUSE_SWQ_GROUP, FUSE_SWQ_GROUP, s2d, sc + g0, pk + g0 * 8);
    }
}

/* Large-row fallback (inter too big for shared memory): two passes over gate/up,
 * h recomputed from registers, row max handed over through a device array. */
__global__ void __launch_bounds__(FUSE_SWQ_THREADS) fuse_swq_amax_kernel(
    int inter,
    const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ q_scale2
) {
    __shared__ float sm_part[FUSE_SWQ_THREADS];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int groups = inter / FUSE_SWQ_GROUP;

    const float4* g4 = reinterpret_cast<const float4*>(gate + static_cast<size_t>(row) * inter);
    const float4* u4 = reinterpret_cast<const float4*>(up + static_cast<size_t>(row) * inter);

    float amax_t = 0.0f;
    for (int g0 = tid; g0 < groups; g0 += FUSE_SWQ_THREADS) {
        const int c0 = g0 * (FUSE_SWQ_GROUP / 4);
        for (int c = 0; c < FUSE_SWQ_GROUP / 4; ++c) {
            const float4 gv = __ldg(g4 + c0 + c);
            const float4 uv = __ldg(u4 + c0 + c);
            const float h0 = fuse_silu_mul_f32(gv.x, uv.x);
            const float h1 = fuse_silu_mul_f32(gv.y, uv.y);
            const float h2 = fuse_silu_mul_f32(gv.z, uv.z);
            const float h3 = fuse_silu_mul_f32(gv.w, uv.w);
            amax_t = fmaxf(amax_t, fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
        }
    }

    const float rowmax = fuse_block_max(amax_t, sm_part);
    if (tid == 0) {
        q_scale2[row] = (float)((double)rowmax / (6.0 * 448.0));
    }
}

__global__ void __launch_bounds__(FUSE_SWQ_THREADS) fuse_swq_quant_kernel(
    int inter,
    const float* __restrict__ gate, const float* __restrict__ up,
    const float* __restrict__ q_scale2,
    uint8_t* __restrict__ q_packed, uint8_t* __restrict__ q_scales
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int groups = inter / FUSE_SWQ_GROUP;
    const float scale2 = q_scale2[row];

    const float4* g4 = reinterpret_cast<const float4*>(gate + static_cast<size_t>(row) * inter);
    const float4* u4 = reinterpret_cast<const float4*>(up + static_cast<size_t>(row) * inter);
    uint8_t* pk = q_packed + static_cast<size_t>(row) * (inter / 2);
    uint8_t* sc = q_scales + static_cast<size_t>(row) * groups;

    const double s2d = (double)scale2;
    for (int g0 = tid; g0 < groups; g0 += FUSE_SWQ_THREADS) {
        float hh[FUSE_SWQ_GROUP];
        const int c0 = g0 * (FUSE_SWQ_GROUP / 4);
        for (int c = 0; c < FUSE_SWQ_GROUP / 4; ++c) {
            const float4 gv = __ldg(g4 + c0 + c);
            const float4 uv = __ldg(u4 + c0 + c);
            hh[c * 4 + 0] = fuse_silu_mul_f32(gv.x, uv.x);
            hh[c * 4 + 1] = fuse_silu_mul_f32(gv.y, uv.y);
            hh[c * 4 + 2] = fuse_silu_mul_f32(gv.z, uv.z);
            hh[c * 4 + 3] = fuse_silu_mul_f32(gv.w, uv.w);
        }
        fuse_swq_quant_group(hh, FUSE_SWQ_GROUP, s2d, sc + g0, pk + g0 * 8);
    }
}

/* Zero-atomic coalesced finalize over float4 tiles of out[tokens, hidden]. */
__global__ void __launch_bounds__(256) fuse_finalize_v4_kernel(
    int hidden4, int top_k, long long n4,
    const float* __restrict__ expert_out, const float* __restrict__ expert_weights,
    const float* __restrict__ shared_out, const float* __restrict__ shared_gate,
    float* __restrict__ out
) {
    const long long idx = static_cast<long long>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n4) return;
    const int t = static_cast<int>(idx / hidden4);
    const int h4 = static_cast<int>(idx % hidden4);

    const float4* eo4 = reinterpret_cast<const float4*>(expert_out);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const float w = __ldg(expert_weights + static_cast<size_t>(t) * top_k + k);
        const float4 v = __ldg(eo4 + (static_cast<size_t>(t) * top_k + k) * hidden4 + h4);
        acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
    }
    if (shared_out) {
        const float sg = shared_gate ? __ldg(shared_gate + t) : 1.0f;
        const float4 sv = __ldg(reinterpret_cast<const float4*>(shared_out) + static_cast<size_t>(t) * hidden4 + h4);
        acc.x += sg * sv.x; acc.y += sg * sv.y; acc.z += sg * sv.z; acc.w += sg * sv.w;
    }
    reinterpret_cast<float4*>(out)[idx] = acc;
}

__global__ void __launch_bounds__(256) fuse_finalize_scalar_kernel(
    int hidden, int top_k, long long n,
    const float* __restrict__ expert_out, const float* __restrict__ expert_weights,
    const float* __restrict__ shared_out, const float* __restrict__ shared_gate,
    float* __restrict__ out
) {
    const long long idx = static_cast<long long>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n) return;
    const int t = static_cast<int>(idx / hidden);
    const int c = static_cast<int>(idx % hidden);

    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        acc += __ldg(expert_weights + static_cast<size_t>(t) * top_k + k)
             * __ldg(expert_out + (static_cast<size_t>(t) * top_k + k) * hidden + c);
    }
    if (shared_out) {
        const float sg = shared_gate ? __ldg(shared_gate + t) : 1.0f;
        acc += sg * __ldg(shared_out + static_cast<size_t>(t) * hidden + c);
    }
    out[idx] = acc;
}

}  // namespace

extern "C" void swiglu_nvfp4_quant_cuda_launch(
    int pairs, int inter, int group_size,
    const float* gate, const float* up,
    uint8_t* q_packed, uint8_t* q_scales, float* q_scale2, cudaStream_t stream
) {
    if (!gate || !up || !q_packed || !q_scales || !q_scale2) return;
    if (pairs <= 0 || inter <= 0 || group_size != FUSE_SWQ_GROUP || (inter % group_size) != 0) return;

    const size_t smem = (static_cast<size_t>(inter) + FUSE_SWQ_THREADS) * sizeof(float);
    if (smem <= FUSE_SWQ_SMEM_BUDGET) {
        fuse_swq_smem_kernel<<<pairs, FUSE_SWQ_THREADS, smem, stream>>>(
            pairs, inter, gate, up, q_packed, q_scales, q_scale2);
        return;
    }
    fuse_swq_amax_kernel<<<pairs, FUSE_SWQ_THREADS, 0, stream>>>(inter, gate, up, q_scale2);
    fuse_swq_quant_kernel<<<pairs, FUSE_SWQ_THREADS, 0, stream>>>(inter, gate, up, q_scale2, q_packed, q_scales);
}

extern "C" void moe_weighted_finalize_cuda_launch(
    int tokens, int hidden, int top_k,
    const float* expert_out, const float* expert_weights,
    const float* shared_out, const float* shared_gate,
    float* out, cudaStream_t stream
) {
    if (!expert_out || !expert_weights || !out) return;
    if (tokens <= 0 || hidden <= 0 || top_k <= 0) return;

    if ((hidden & 3) == 0) {
        const long long n4 = static_cast<long long>(tokens) * (hidden >> 2);
        const int blocks = static_cast<int>((n4 + 255) / 256);
        fuse_finalize_v4_kernel<<<blocks, 256, 0, stream>>>(
            hidden >> 2, top_k, n4, expert_out, expert_weights, shared_out, shared_gate, out);
    } else {
        const long long n = static_cast<long long>(tokens) * hidden;
        const int blocks = static_cast<int>((n + 255) / 256);
        fuse_finalize_scalar_kernel<<<blocks, 256, 0, stream>>>(
            hidden, top_k, n, expert_out, expert_weights, shared_out, shared_gate, out);
    }
}
