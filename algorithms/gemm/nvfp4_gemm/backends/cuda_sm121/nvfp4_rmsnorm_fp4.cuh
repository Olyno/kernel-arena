// Fused single-pass RMSNorm + dynamic NVFP4 activation quantizer
// (E2M1 payload + F8_E4M3FN group-16 block scales + per-row FP32 scale2).
// One CTA per row; RMSNorm sum-of-squares and row amax reduce through warp
// shuffles and shared memory only -- no global atomics, no normalized FP32
// ever reaches DRAM. The quantization math mirrors the CPU oracle bit for bit
// (IEEE-754 double ladder), K must be a multiple of 16.
#pragma once
#ifndef NVFP4_RMSNORM_FP4_CUH_
#define NVFP4_RMSNORM_FP4_CUH_

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr double NV4N_E4M3_TINY = 0.001953125; /* 2^-9 */
constexpr double NV4N_E4M3_MAX = 448.0;
constexpr int NV4N_MAX_GROUPS = 1024; /* K <= 16384 */

__device__ __forceinline__ double nv4n_warp_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned long long b = __double_as_longlong(v);
        b = __shfl_down_sync(0xffffffffu, b, off);
        v += __longlong_as_double(b);
    }
    return v;
}

__device__ __forceinline__ double nv4n_warp_max_d(double v) {
    /* v >= 0, so IEEE bit patterns are ordered like the values themselves. */
    unsigned long long b = __double_as_longlong(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_down_sync(0xffffffffu, b, off);
        if (o > b) b = o;
    }
    return __longlong_as_double(b);
}

__device__ __forceinline__ double nv4n_e4m3_mag(unsigned c) {
    if (c < 8u) {
        return (double)c * 0.001953125; /* 2^-9 subnormal step */
    }
    const unsigned eb = c >> 3u;
    const double m = static_cast<double>(8u + (c & 7u));
    return (eb >= 10u) ? m * static_cast<double>(1u << (eb - 10u))
                       : m / static_cast<double>(1u << (10u - eb));
}

__device__ __forceinline__ uint8_t nv4n_f64_to_e4m3(double v) {
    unsigned best = 0u;
    double best_d = -1.0;
    for (unsigned c = 0u; c < 127u; ++c) {
        double d = v - nv4n_e4m3_mag(c);
        if (d < 0.0) d = -d;
        if (best_d < 0.0 || d < best_d || (d == best_d && (best & 1u) != 0u)) {
            best_d = d;
            best = c;
        }
    }
    return static_cast<uint8_t>(best);
}

__device__ __forceinline__ unsigned nv4n_e2m1_mag(double a) {
    /* a = |q| clamped to [0, 6]; RTNE onto {0,.5,1,1.5,2,3,4,6}, ties to even code. */
    if (a <= 0.25) return 0u;
    if (a < 0.75) return 1u;
    if (a <= 1.25) return 2u;
    if (a < 1.75) return 3u;
    if (a <= 2.5) return 4u;
    if (a < 3.5) return 5u;
    if (a <= 5.0) return 6u;
    return 7u;
}

__device__ __forceinline__ double nv4n_weight(const float* __restrict__ weight, int unit_offset, int i) {
    if (weight == nullptr) return 1.0;
    const double w = static_cast<double>(__ldg(weight + i));
    return unit_offset != 0 ? 1.0 + w : w;
}

template <bool CACHED>
__global__ void __launch_bounds__(256)
nv4n_rmsnorm_fp4_kernel(
    int K, double eps, int unit_offset,
    const float* __restrict__ x, const float* __restrict__ weight,
    uint8_t* __restrict__ x_packed, uint8_t* __restrict__ x_scales, float* __restrict__ x_scale2
) {
    extern __shared__ float srow[];
    __shared__ double s_gmax[NV4N_MAX_GROUPS];
    __shared__ double s_red[8];

    const int m = static_cast<int>(blockIdx.x);
    const int tx = static_cast<int>(threadIdx.x);
    const int groups = K >> 4;
    const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(K);

    double ssq = 0.0;
    for (int i = tx; i < K; i += 256) {
        const float xv = xr[i];
        if (CACHED) srow[i] = xv;
        const double v = static_cast<double>(xv);
        ssq += v * v;
    }
    ssq = nv4n_warp_sum_d(ssq);
    if ((tx & 31) == 0) s_red[tx >> 5] = ssq;
    __syncthreads();
    double total = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += s_red[w];
    const double denom = total / static_cast<double>(K) + eps;
    const double inv = (denom > 0.0) ? 1.0 / sqrt(denom) : 0.0;

    double local_amax = 0.0;
    for (int g = tx; g < groups; g += 256) {
        double gmax = 0.0;
        for (int p = 0; p < 16; ++p) {
            const int i = (g << 4) + p;
            const double xv = CACHED ? static_cast<double>(srow[i])
                                     : static_cast<double>(__ldg(xr + i));
            const double r = xv * inv * nv4n_weight(weight, unit_offset, i);
            const double a = (r < 0.0) ? -r : r;
            if (a > gmax) gmax = a;
        }
        s_gmax[g] = gmax;
        if (gmax > local_amax) local_amax = gmax;
    }
    local_amax = nv4n_warp_max_d(local_amax);
    __syncthreads(); /* protects the s_red reuse below from the phase-1 reads */
    if ((tx & 31) == 0) s_red[tx >> 5] = local_amax;
    __syncthreads();
    double row_amax = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const double o = s_red[w];
        if (o > row_amax) row_amax = o;
    }
    double scale2d = row_amax / 2688.0; /* 448 * 6 */
    if (scale2d < 1e-12) scale2d = 1e-12;
    if (tx == 0) x_scale2[m] = static_cast<float>(scale2d);

    uint8_t* packed_row = x_packed + static_cast<size_t>(m) * static_cast<size_t>(K >> 1);
    uint8_t* scales_row = x_scales + static_cast<size_t>(m) * static_cast<size_t>(groups);
    for (int g = tx; g < groups; g += 256) {
        double v = s_gmax[g] / (6.0 * scale2d);
        if (v < NV4N_E4M3_TINY) v = NV4N_E4M3_TINY;
        if (v > NV4N_E4M3_MAX) v = NV4N_E4M3_MAX;
        const uint8_t sb = nv4n_f64_to_e4m3(v);
        scales_row[g] = sb;
        const double u = static_cast<double>(nv4n_e4m3_mag(static_cast<unsigned>(sb))) * scale2d;
        for (int p = 0; p < 8; ++p) {
            const int i0 = (g << 4) + 2 * p;
            const int i1 = i0 + 1;
            const double x0 = CACHED ? static_cast<double>(srow[i0])
                                     : static_cast<double>(__ldg(xr + i0));
            const double x1 = CACHED ? static_cast<double>(srow[i1])
                                     : static_cast<double>(__ldg(xr + i1));
            double q0 = (x0 * inv * nv4n_weight(weight, unit_offset, i0)) / u;
            double q1 = (x1 * inv * nv4n_weight(weight, unit_offset, i1)) / u;
            if (q0 < -6.0) q0 = -6.0;
            if (q0 > 6.0) q0 = 6.0;
            if (q1 < -6.0) q1 = -6.0;
            if (q1 > 6.0) q1 = 6.0;
            const double a0 = (q0 < 0.0) ? -q0 : q0;
            const double a1 = (q1 < 0.0) ? -q1 : q1;
            const unsigned nib0 = nv4n_e2m1_mag(a0) | ((q0 < 0.0) ? 8u : 0u);
            const unsigned nib1 = nv4n_e2m1_mag(a1) | ((q1 < 0.0) ? 8u : 0u);
            packed_row[(g << 3) + p] = static_cast<uint8_t>(nib0 | (nib1 << 4));
        }
    }
}

}  // namespace

extern "C" void rmsnorm_nvfp4_quant_cuda_launch(
    int M, int K, float eps, int unit_offset,
    const float* x, const float* weight,
    uint8_t* x_packed, uint8_t* x_scales, float* x_scale2,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 15) != 0 || K > 16 * NV4N_MAX_GROUPS) return;

    const size_t dyn_bytes = static_cast<size_t>(K) * 4u;
    /* Static usage: s_gmax + s_red; stay below the 48 KiB default dynamic cap. */
    const size_t static_bytes =
        static_cast<size_t>(NV4N_MAX_GROUPS) * 8u + 8u * 8u;
    const bool cached = dyn_bytes <= (48u * 1024u) - static_bytes - 1024u;
    const dim3 grid(static_cast<unsigned>(M));
    const double eps_d = static_cast<double>(eps);
    if (cached) {
        nv4n_rmsnorm_fp4_kernel<true><<<grid, 256, (unsigned)dyn_bytes, stream>>>(
            K, eps_d, unit_offset, x, weight, x_packed, x_scales, x_scale2);
    } else {
        nv4n_rmsnorm_fp4_kernel<false><<<grid, 256, 0, stream>>>(
            K, eps_d, unit_offset, x, weight, x_packed, x_scales, x_scale2);
    }
}

#endif  // NVFP4_RMSNORM_FP4_CUH_
