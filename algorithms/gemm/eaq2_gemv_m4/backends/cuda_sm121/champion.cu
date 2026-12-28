// Baseline SM121 EAQ2 GEMV (1 output row per warp, no MMA, no K-loop barriers).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kWht32Scale = 0.17677669529663688f;

__device__ __forceinline__ float base_lloyd2(uint32_t code) {
    const uint32_t mag = ((code ^ (code >> 1)) & 1u) ? 0x3ee7d2c8u : 0x3fc1555du;
    return __uint_as_float(mag | (((~code) & 2u) << 30));
}

__device__ __forceinline__ float base_fp8_e4m3_f32(uint8_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t raw = 0u;
    const uint16_t packed = static_cast<uint16_t>(byte_val);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(raw) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&raw)).x;
#else
    const uint32_t sign = static_cast<uint32_t>(byte_val & 0x80u) << 24;
    const uint32_t exp = static_cast<uint32_t>(byte_val >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(byte_val & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) return NAN;
    if (exp == 0u) {
        if (mant == 0u) return sign ? -0.0f : 0.0f;
        const float mag = ldexpf(static_cast<float>(mant) / 8.0f, -6);
        return sign ? -mag : mag;
    }
    const float mag = ldexpf(1.0f + (static_cast<float>(mant) / 8.0f), static_cast<int>(exp) - 7);
    return sign ? -mag : mag;
#endif
}

__device__ __forceinline__ void base_fwht32(float* vec) {
    for (int stride = 1; stride < 32; stride <<= 1) {
        for (int i = 0; i < 32; i += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                const float a = vec[i + j];
                const float b = vec[i + j + stride];
                vec[i + j] = a + b;
                vec[i + j + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < 32; ++i) vec[i] *= kWht32Scale;
}

__device__ __forceinline__ float base_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__global__ void __launch_bounds__(128) eaq2_gemv_baseline_kernel(
    int M, int N, int K, int use_wht32,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ s_fp8,
    float* __restrict__ out
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;

    const int n_bytes = (K + 3) >> 2;
    const int n_grp = (K + 63) >> 6;
    const int full_blocks = K >> 5;
    const uint8_t* w_row = w_q + static_cast<size_t>(row) * n_bytes;
    const uint8_t* s_row = s_fp8 + static_cast<size_t>(row) * n_grp;

    for (int m = 0; m < M; ++m) {
        const float* x_row = x + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (int g = lane; g < n_grp; g += 32) {
            const int k0 = g << 6;
            const int g_len = (K - k0 < 64) ? (K - k0) : 64;
            const float sc = base_fp8_e4m3_f32(__ldg(s_row + g));
            float x_buf[64];
            for (int i = 0; i < g_len; ++i) x_buf[i] = __ldg(x_row + k0 + i);
            if (use_wht32) {
                const int blk0 = g << 1;
                if (blk0 < full_blocks) base_fwht32(x_buf);
                if (blk0 + 1 < full_blocks) base_fwht32(x_buf + 32);
            }
            float g_acc = 0.0f;
            for (int i = 0; i < g_len; ++i) {
                const int abs_k = k0 + i;
                const uint32_t code = (static_cast<uint32_t>(__ldg(w_row + (abs_k >> 2))) >> ((abs_k & 3) * 2)) & 3u;
                g_acc = fmaf(base_lloyd2(code), x_buf[i], g_acc);
            }
            acc = fmaf(g_acc, sc, acc);
        }
        const float sum = base_warp_sum(acc);
        if (lane == 0) out[static_cast<size_t>(m) * N + row] = sum;
    }
}

}  // namespace

extern "C" void eaq2_gemv_m4_cuda_launch(
    int M, int N, int K, int use_wht32,
    const float* x, const uint8_t* w_q, const uint8_t* s_fp8, float* out,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int blocks = (N + 3) >> 2;
    eaq2_gemv_baseline_kernel<<<blocks, 128, 0, stream>>>(
        M, N, K, use_wht32, x, w_q, s_fp8, out
    );
}
