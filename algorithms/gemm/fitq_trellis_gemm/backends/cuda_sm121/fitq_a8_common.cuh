#pragma once

// Shared FITQ 2.0 block-128 signed-int8 (A8) activation rotation and quantization
// kernels for SM121a. Operation order follows FORMAT.md section 4 exactly.

#include "fitq_rot_prologue.cuh"

namespace fitq2 {

constexpr int A8_QUANT_THREADS = 256;

__host__ __device__ __forceinline__ bool a8_block_size_valid(const int block_size) {
    return block_size == 0 || (block_size >= 16 && (block_size & (block_size - 1)) == 0);
}

__host__ __device__ __forceinline__ int a8_pow2_divisor(const int cols) {
    if (cols <= 0) return 0;
    int block = 1;
    while (block < (1 << 30) && (cols % (block << 1)) == 0) block <<= 1;
    return block;
}

__host__ __device__ __forceinline__ int a8_effective_block(const int cols, const int block_size) {
    if (block_size == 0) return cols;
    const int lpd = a8_pow2_divisor(cols);
    return (block_size < lpd) ? block_size : lpd;
}

__device__ __forceinline__ bool a8_sign_bit(const uint32_t* __restrict__ bits, const int idx) {
    return bits != nullptr && ((__ldg(bits + (idx >> 5)) >> (idx & 31)) & 1u) != 0u;
}

__device__ __forceinline__ double a8_dadd(const double a, const double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

__device__ __forceinline__ double a8_dsub(const double a, const double b) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}

__device__ __forceinline__ double a8_dmul(const double a, const double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

__device__ __forceinline__ double a8_ddiv(const double a, const double b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

__device__ __forceinline__ double a8_dsqrt(const double a) {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(a);
#else
    return sqrt(a);
#endif
}

__device__ __forceinline__ float a8_fdiv(const float a, const float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

__device__ __forceinline__ float a8_fmul(const float a, const float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

__device__ __forceinline__ int a8_rn_i32(const float a) {
#if defined(__CUDA_ARCH__)
    return __float2int_rn(a);
#else
    return (int)rintf(a);
#endif
}

__device__ __forceinline__ float a8_d2f(const double a) {
#if defined(__CUDA_ARCH__)
    return __double2float_rn(a);
#else
    return (float)a;
#endif
}

__device__ __forceinline__ double a8_fwht_block(
    double (*buf)[ROT_MAX_BLOCK], const int idx, const int eff
) {
    __syncthreads();
    int cur = 0;
    for (int h = 1; h < eff; h <<= 1) {
        const int nxt = cur ^ 1;
        const int pair = idx & ~h;
        const double a = buf[cur][pair];
        const double c = buf[cur][pair | h];
        buf[nxt][idx] = ((idx & h) == 0) ? a8_dadd(a, c) : a8_dsub(a, c);
        __syncthreads();
        cur = nxt;
    }
    return buf[cur][idx];
}

__global__ void __launch_bounds__(A8_QUANT_THREADS)
fitq_a8_copy_f32_kernel(const float* __restrict__ src, float* __restrict__ dst, const size_t count) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[i];
}

__global__ void __launch_bounds__(ROT_MAX_BLOCK)
fitq_a8_rotate_in_kernel(
    const int K, const int eff_in,
    const uint32_t* __restrict__ in_signs,
    const float* __restrict__ x, float* __restrict__ x_rot
) {
    __shared__ double s[2][ROT_MAX_BLOCK];
    const int row = static_cast<int>(blockIdx.y);
    const int base = static_cast<int>(blockIdx.x) * eff_in;
    const int i = static_cast<int>(threadIdx.x);
    const float* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(K);
    float* xr_row = x_rot + static_cast<size_t>(row) * static_cast<size_t>(K);
    const int col = base + i;
    double val = static_cast<double>(__ldg(x_row + col));
    if (a8_sign_bit(in_signs, col)) val = -val;
    s[0][i] = val;
    const double out = a8_fwht_block(s, i, eff_in);
    const double root = a8_dsqrt(static_cast<double>(eff_in));
    xr_row[col] = a8_d2f(a8_ddiv(out, root));
}

__global__ void __launch_bounds__(ROT_MAX_BLOCK)
fitq_a8_rotate_out_kernel(
    const int N, const int eff_out,
    const uint32_t* __restrict__ out_signs,
    const float* __restrict__ y_rot, float* __restrict__ out
) {
    __shared__ double s[2][ROT_MAX_BLOCK];
    const int row = static_cast<int>(blockIdx.y);
    const int base = static_cast<int>(blockIdx.x) * eff_out;
    const int i = static_cast<int>(threadIdx.x);
    const float* yr_row = y_rot + static_cast<size_t>(row) * static_cast<size_t>(N);
    float* out_row = out + static_cast<size_t>(row) * static_cast<size_t>(N);
    const int col = base + i;
    s[0][i] = static_cast<double>(__ldg(yr_row + col));
    double val = a8_fwht_block(s, i, eff_out);
    const double root = a8_dsqrt(static_cast<double>(eff_out));
    val = a8_ddiv(val, root);
    if (a8_sign_bit(out_signs, col)) val = -val;
    out_row[col] = a8_d2f(val);
}

__global__ void __launch_bounds__(A8_QUANT_THREADS)
fitq_a8_quant_kernel(
    const int K, const int a8_eff, const int nb,
    const float* __restrict__ x_rot, int8_t* __restrict__ x_q,
    float* __restrict__ scales, int32_t* __restrict__ bsum
) {
    const int row = static_cast<int>(blockIdx.y);
    const int blk = static_cast<int>(blockIdx.x);
    const int base = blk * a8_eff;
    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const float* xr = x_rot + static_cast<size_t>(row) * static_cast<size_t>(K);
    int8_t* qrow = x_q + static_cast<size_t>(row) * static_cast<size_t>(K);
    __shared__ float s_max[8];
    __shared__ float s_sinv;
    __shared__ int s_sum[8];

    float lmax = 0.0f;
    for (int i = tx; i < a8_eff; i += A8_QUANT_THREADS) {
        const float v = fabsf(__ldg(xr + base + i));
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        if (p > lmax) lmax = p;
    }
    if (lane == 0) s_max[warp] = lmax;
    __syncthreads();
    if (tx == 0) {
        float m = s_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_max[w] > m) m = s_max[w];
        }
        const float amax = (m > 1e-8f) ? m : 1e-8f;
        s_sinv = a8_fdiv(127.0f, amax);
        scales[static_cast<size_t>(row) * static_cast<size_t>(nb) + blk] = a8_fdiv(amax, 127.0f);
    }
    __syncthreads();
    const float sinv = s_sinv;

    int lsum = 0;
    for (int i = tx; i < a8_eff; i += A8_QUANT_THREADS) {
        const float scaled = a8_fmul(__ldg(xr + base + i), sinv);
        int q = a8_rn_i32(scaled);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qrow[base + i] = static_cast<int8_t>(q);
        lsum += q;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) s_sum[warp] = lsum;
    __syncthreads();
    if (tx == 0) {
        int total = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += s_sum[w];
        bsum[static_cast<size_t>(row) * static_cast<size_t>(nb) + blk] = total;
    }
}

}  // namespace fitq2
