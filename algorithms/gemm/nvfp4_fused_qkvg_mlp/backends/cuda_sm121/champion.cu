// SM121a NVFP4 fused dense champions.
//
// Shape of the launch: one warp owns one weight row (or the gate/up row pair)
// and every lane strides byte columns; the effective weight bytes are decoded
// once per column tile and their cross-products are accumulated against a tile
// of up to 16 activation rows held live in registers, so weights stream once
// for M = 1..16 and larger M loops the tile cleanly with no global atomics.
// E2M1 and E4M3FN decode are register-resident integer bit surgery (no LUT
// traffic); each partial dot closes with a __shfl_down_sync butterfly and lane
// 0 folds SwiGLU (or the plain store) once per tile.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float e2m1_reg(uint8_t nib)
{
    const uint32_t q = (uint32_t)nib & 0x07u;
    const uint32_t mag = (q <= 1u)
        ? q * 0x3F000000u
        : (((q >> 1) + 126u) << 23) | ((q & 1u) << 22);
    const uint32_t bits = ((uint32_t)nib & 0x08u) ? (mag | 0x80000000u) : mag;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float e4m3fn_reg(uint8_t c)
{
    const uint32_t e = ((uint32_t)c >> 3) & 0x0Fu;
    const uint32_t m = (uint32_t)c & 0x07u;
    const uint32_t sgn = ((uint32_t)c & 0x80u) << 24;
    if (e == 15u && m == 7u) {
        return __uint_as_float(0x7FC00000u | sgn);
    }
    if (e == 0u) {
        const float v = (float)m * 0x1p-9f;
        return sgn ? -v : v;
    }
    return __uint_as_float(((e + 120u) << 23) | (m << 20) | sgn);
}

__device__ __forceinline__ void butterfly16(float* a)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            a[t] += __shfl_down_sync(0xffffffffu, a[t], off);
        }
    }
}

__device__ __forceinline__ int m_tile(int m0, int M)
{
    return (M - m0 < 16) ? (M - m0) : 16;
}

__global__ void __launch_bounds__(128) fused_gate_up_swiglu_kernel(
    int M, int N, int K, int group_size, float scale2,
    const float* __restrict__ x, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ scales, float* __restrict__ out)
{
    const int half = N >> 1;
    const int i = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (i >= half) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int groups = K / group_size;
    const int half_k = K >> 1;
    const uint8_t* wg = w_packed + (size_t)i * (size_t)half_k;
    const uint8_t* wu = wg + (size_t)half * (size_t)half_k;
    const uint8_t* sg_row = scales + (size_t)i * (size_t)groups;
    const uint8_t* su_row = sg_row + (size_t)half * (size_t)groups;

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int mt = m_tile(m0, M);
        float ag[16];
        float au[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }
        for (int b = lane; b < half_k; b += 32) {
            const int c0 = b << 1;
            const int gidx = c0 / group_size;
            const float sg = e4m3fn_reg(__ldg(sg_row + gidx)) * scale2;
            const float su = e4m3fn_reg(__ldg(su_row + gidx)) * scale2;
            const uint8_t bg = __ldg(wg + b);
            const uint8_t bu = __ldg(wu + b);
            const float w0g = sg * e2m1_reg((uint8_t)(bg & 0x0Fu));
            const float w1g = sg * e2m1_reg((uint8_t)(bg >> 4));
            const float w0u = su * e2m1_reg((uint8_t)(bu & 0x0Fu));
            const float w1u = su * e2m1_reg((uint8_t)(bu >> 4));
            const float* xrow = x + (size_t)m0 * (size_t)K + (size_t)c0;
            for (int t = 0; t < mt; ++t) {
                const float x0 = __ldg(xrow + (size_t)t * (size_t)K);
                const float x1 = __ldg(xrow + (size_t)t * (size_t)K + 1);
                ag[t] = fmaf(w0g, x0, ag[t]);
                ag[t] = fmaf(w1g, x1, ag[t]);
                au[t] = fmaf(w0u, x0, au[t]);
                au[t] = fmaf(w1u, x1, au[t]);
            }
        }
        butterfly16(ag);
        butterfly16(au);
        if (lane == 0) {
            for (int t = 0; t < mt; ++t) {
                const float gv = ag[t];
                const float sv = gv / (1.0f + expf(-gv));
                out[(size_t)(m0 + t) * (size_t)half + (size_t)i] = sv * au[t];
            }
        }
    }
}

__global__ void __launch_bounds__(128) fused_qkvg_kernel(
    int M, int N_tot, int K, int group_size, float scale2,
    const float* __restrict__ x, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ scales, float* __restrict__ out)
{
    const int r = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (r >= N_tot) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int groups = K / group_size;
    const int half_k = K >> 1;
    const uint8_t* wrow = w_packed + (size_t)r * (size_t)half_k;
    const uint8_t* srow = scales + (size_t)r * (size_t)groups;

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int mt = m_tile(m0, M);
        float a[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            a[t] = 0.0f;
        }
        for (int b = lane; b < half_k; b += 32) {
            const int c0 = b << 1;
            const float sg = e4m3fn_reg(__ldg(srow + c0 / group_size)) * scale2;
            const uint8_t bw = __ldg(wrow + b);
            const float w0 = sg * e2m1_reg((uint8_t)(bw & 0x0Fu));
            const float w1 = sg * e2m1_reg((uint8_t)(bw >> 4));
            const float* xrow = x + (size_t)m0 * (size_t)K + (size_t)c0;
            for (int t = 0; t < mt; ++t) {
                const float x0 = __ldg(xrow + (size_t)t * (size_t)K);
                const float x1 = __ldg(xrow + (size_t)t * (size_t)K + 1);
                a[t] = fmaf(w0, x0, a[t]);
                a[t] = fmaf(w1, x1, a[t]);
            }
        }
        butterfly16(a);
        if (lane == 0) {
            for (int t = 0; t < mt; ++t) {
                out[(size_t)(m0 + t) * (size_t)N_tot + (size_t)r] = a[t];
            }
        }
    }
}

}  // namespace

extern "C" void nvfp4_fused_gate_up_swiglu_cuda_launch(
    int M, int N, int K, int group_size, float scale2,
    const float* x, const uint8_t* w_packed, const uint8_t* scales, float* out,
    cudaStream_t stream)
{
    if (M <= 0 || N < 2 || (N & 1) || K <= 0 || group_size <= 0
        || (K % group_size) != 0) {
        return;
    }
    const int blocks = ((N >> 1) + 3) >> 2;
    fused_gate_up_swiglu_kernel<<<blocks, 128, 0, stream>>>(
        M, N, K, group_size, scale2, x, w_packed, scales, out);
}

extern "C" void nvfp4_fused_qkvg_cuda_launch(
    int M, int N_tot, int K, int group_size, float scale2,
    const float* x, const uint8_t* w_packed, const uint8_t* scales, float* out,
    cudaStream_t stream)
{
    if (M <= 0 || N_tot <= 0 || K <= 0 || group_size <= 0
        || (K % group_size) != 0) {
        return;
    }
    const int blocks = (N_tot + 3) >> 2;
    fused_qkvg_kernel<<<blocks, 128, 0, stream>>>(
        M, N_tot, K, group_size, scale2, x, w_packed, scales, out);
}
