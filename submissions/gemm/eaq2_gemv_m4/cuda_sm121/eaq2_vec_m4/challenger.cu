// Coalesced uint4 M<=4 EAQ2 vector GEMV challenger for SM121.
// Uses pure warp reduction (zero Tensor Core MMA, zero K-loop barriers),
// multi-row weight parallelism with shared __ldg activation loads, branchless
// Lloyd-Max 2-bit ALU decode, hardware FP8 E4M3FN conversion, optional fused
// WHT-32 register butterfly, and an exact scalar tail path for odd N/K shapes.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWarpsPerBlock * 32;
constexpr float kWht32Scale = 0.17677669529663688f;

__device__ __forceinline__ float eaq2_lloyd2(uint32_t code) {
    const uint32_t mag = ((code ^ (code >> 1)) & 1u) ? 0x3ee7d2c8u : 0x3fc1555du;
    return __uint_as_float(mag | (((~code) & 2u) << 30));
}

__device__ __forceinline__ float eaq2_fp8_e4m3_f32(uint8_t byte_val) {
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

__device__ __forceinline__ float eaq2_dot4_u8(uint32_t q8, float4 xv, float acc) {
    acc = fmaf(eaq2_lloyd2(q8), xv.x, acc);
    acc = fmaf(eaq2_lloyd2(q8 >> 2), xv.y, acc);
    acc = fmaf(eaq2_lloyd2(q8 >> 4), xv.z, acc);
    return fmaf(eaq2_lloyd2(q8 >> 6), xv.w, acc);
}

template <int M_BATCH>
__device__ __forceinline__ void eaq2_dot4_multi(
    uint32_t q8, int f4_idx, size_t k_stride_f4,
    const float4* __restrict__ x4, float (&g_acc)[M_BATCH]
) {
    const float w0 = eaq2_lloyd2(q8);
    const float w1 = eaq2_lloyd2(q8 >> 2);
    const float w2 = eaq2_lloyd2(q8 >> 4);
    const float w3 = eaq2_lloyd2(q8 >> 6);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const float4 xv = __ldg(x4 + static_cast<size_t>(m) * k_stride_f4 + f4_idx);
        float s = g_acc[m];
        s = fmaf(w0, xv.x, s);
        s = fmaf(w1, xv.y, s);
        s = fmaf(w2, xv.z, s);
        g_acc[m] = fmaf(w3, xv.w, s);
    }
}

__device__ __forceinline__ void eaq2_fwht32_reg(float vec[32]) {
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
#pragma unroll
        for (int i = 0; i < 32; i += stride * 2) {
#pragma unroll
            for (int j = 0; j < stride; ++j) {
                const float a = vec[i + j];
                const float b = vec[i + j + stride];
                vec[i + j] = a + b;
                vec[i + j + stride] = a - b;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) vec[i] *= kWht32Scale;
}

__device__ __forceinline__ float eaq2_dot32_u2(uint32_t w0, uint32_t w1, const float x[32], float acc) {
    const float4 x0 = make_float4(x[0], x[1], x[2], x[3]);
    const float4 x1 = make_float4(x[4], x[5], x[6], x[7]);
    const float4 x2 = make_float4(x[8], x[9], x[10], x[11]);
    const float4 x3 = make_float4(x[12], x[13], x[14], x[15]);
    const float4 x4 = make_float4(x[16], x[17], x[18], x[19]);
    const float4 x5 = make_float4(x[20], x[21], x[22], x[23]);
    const float4 x6 = make_float4(x[24], x[25], x[26], x[27]);
    const float4 x7 = make_float4(x[28], x[29], x[30], x[31]);
    acc = eaq2_dot4_u8(w0, x0, acc);
    acc = eaq2_dot4_u8(w0 >> 8, x1, acc);
    acc = eaq2_dot4_u8(w0 >> 16, x2, acc);
    acc = eaq2_dot4_u8(w0 >> 24, x3, acc);
    acc = eaq2_dot4_u8(w1, x4, acc);
    acc = eaq2_dot4_u8(w1 >> 8, x5, acc);
    acc = eaq2_dot4_u8(w1 >> 16, x6, acc);
    return eaq2_dot4_u8(w1 >> 24, x7, acc);
}

__device__ __forceinline__ float eaq2_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

template <int M_BATCH, int R_ROWS>
__global__ void __launch_bounds__(kThreads) eaq2_vec_m4_fast_kernel(
    int N, int K,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ s_fp8,
    float* __restrict__ out
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row0 = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp) * R_ROWS;
    if (row0 >= N) return;

    const int n_grp = K >> 6;
    const size_t k_stride_f4 = static_cast<size_t>(K >> 2);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q);

    float acc[R_ROWS][M_BATCH];
#pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[r][m] = 0.0f;
    }

#pragma unroll 1
    for (int g = lane; g < n_grp; g += 32) {
        const int f4_base = g << 4;
        uint4 wv[R_ROWS];
        float sc[R_ROWS];
#pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const size_t idx = static_cast<size_t>(row) * n_grp + g;
                wv[r] = __ldcs(w_u4 + idx);
                sc[r] = eaq2_fp8_e4m3_f32(__ldcs(s_fp8 + idx));
            } else {
                wv[r] = make_uint4(0u, 0u, 0u, 0u);
                sc[r] = 0.0f;
            }
        }

#pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            float g_acc[M_BATCH];
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) g_acc[m] = 0.0f;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const uint32_t word = (q == 0) ? wv[r].x : ((q == 1) ? wv[r].y : ((q == 2) ? wv[r].z : wv[r].w));
                const int wf4 = f4_base + (q << 2);
                eaq2_dot4_multi<M_BATCH>(word, wf4 + 0, k_stride_f4, x4, g_acc);
                eaq2_dot4_multi<M_BATCH>(word >> 8, wf4 + 1, k_stride_f4, x4, g_acc);
                eaq2_dot4_multi<M_BATCH>(word >> 16, wf4 + 2, k_stride_f4, x4, g_acc);
                eaq2_dot4_multi<M_BATCH>(word >> 24, wf4 + 3, k_stride_f4, x4, g_acc);
            }
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) acc[r][m] = fmaf(g_acc[m], sc[r], acc[r][m]);
        }
    }

#pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        const int row = row0 + r;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float sum = eaq2_warp_sum(acc[r][m]);
            if (lane == 0 && row < N) out[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

template <int M_BATCH, int R_ROWS>
__global__ void __launch_bounds__(kThreads) eaq2_vec_m4_wht32_kernel(
    int N, int K,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ s_fp8,
    float* __restrict__ out
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row0 = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp) * R_ROWS;
    if (row0 >= N) return;

    const int n_grp = K >> 6;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q);

    float acc[R_ROWS][M_BATCH];
#pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[r][m] = 0.0f;
    }

#pragma unroll 1
    for (int g = lane; g < n_grp; g += 32) {
        const int k0 = g << 6;
        uint4 wv[R_ROWS];
        float sc[R_ROWS];
#pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const size_t idx = static_cast<size_t>(row) * n_grp + g;
                wv[r] = __ldcs(w_u4 + idx);
                sc[r] = eaq2_fp8_e4m3_f32(__ldg(s_fp8 + idx));
            } else {
                wv[r] = make_uint4(0u, 0u, 0u, 0u);
                sc[r] = 0.0f;
            }
        }

#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float* xm = x + static_cast<size_t>(m) * K + k0;
            float g_acc[R_ROWS];
#pragma unroll
            for (int r = 0; r < R_ROWS; ++r) g_acc[r] = 0.0f;

            float xv[32];
            for (int h = 0; h < 2; ++h) {
                const int ho = h << 5;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 fv = __ldg(reinterpret_cast<const float4*>(xm + ho + i * 4));
                    xv[i * 4 + 0] = fv.x;
                    xv[i * 4 + 1] = fv.y;
                    xv[i * 4 + 2] = fv.z;
                    xv[i * 4 + 3] = fv.w;
                }
                eaq2_fwht32_reg(xv);
#pragma unroll
                for (int r = 0; r < R_ROWS; ++r) {
                    const uint32_t w0 = (h == 0) ? wv[r].x : wv[r].z;
                    const uint32_t w1 = (h == 0) ? wv[r].y : wv[r].w;
                    g_acc[r] = eaq2_dot32_u2(w0, w1, xv, g_acc[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < R_ROWS; ++r) acc[r][m] = fmaf(g_acc[r], sc[r], acc[r][m]);
        }
    }

#pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        const int row = row0 + r;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float sum = eaq2_warp_sum(acc[r][m]);
            if (lane == 0 && row < N) out[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

__device__ __forceinline__ float eaq2_tail_half(
    int k_start, int len, int use_wht32, const float* __restrict__ x_row, const uint8_t* __restrict__ w_row
) {
    float g_acc = 0.0f;
    if (use_wht32 && len == 32) {
        float xv[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) xv[i] = __ldg(x_row + k_start + i);
        eaq2_fwht32_reg(xv);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int abs_k = k_start + i;
            const uint32_t code = (static_cast<uint32_t>(__ldg(w_row + (abs_k >> 2))) >> ((abs_k & 3) * 2)) & 3u;
            g_acc = fmaf(eaq2_lloyd2(code), xv[i], g_acc);
        }
        return g_acc;
    }

    for (int i = 0; i < len; ++i) {
        const int abs_k = k_start + i;
        const uint32_t code = (static_cast<uint32_t>(__ldg(w_row + (abs_k >> 2))) >> ((abs_k & 3) * 2)) & 3u;
        g_acc = fmaf(eaq2_lloyd2(code), __ldg(x_row + abs_k), g_acc);
    }
    return g_acc;
}

__global__ void __launch_bounds__(kThreads) eaq2_vec_tail_kernel(
    int M, int N, int K, int use_wht32,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ s_fp8,
    float* __restrict__ out
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= N) return;

    const int n_bytes = (K + 3) >> 2;
    const int n_grp = (K + 63) >> 6;
    const uint8_t* w_row = w_q + static_cast<size_t>(row) * n_bytes;
    const uint8_t* s_row = s_fp8 + static_cast<size_t>(row) * n_grp;

    for (int m = 0; m < M; ++m) {
        const float* x_row = x + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (int g = lane; g < n_grp; g += 32) {
            const int k0 = g << 6;
            const int g_len = (K - k0 < 64) ? (K - k0) : 64;
            const float sc = eaq2_fp8_e4m3_f32(__ldg(s_row + g));
            const int len0 = (g_len > 32) ? 32 : g_len;
            float g_acc = eaq2_tail_half(k0, len0, use_wht32, x_row, w_row);
            if (g_len > 32) g_acc += eaq2_tail_half(k0 + 32, g_len - 32, use_wht32, x_row, w_row);
            acc = fmaf(g_acc, sc, acc);
        }
        const float sum = eaq2_warp_sum(acc);
        if (lane == 0) out[static_cast<size_t>(m) * N + row] = sum;
    }
}

template <int M_BATCH>
inline void launch_eaq2_fast(
    int N, int K, int use_wht32,
    const float* x, const uint8_t* w_q, const uint8_t* s_fp8, float* out,
    cudaStream_t stream
) {
    if (use_wht32) {
        constexpr int kRows = 2;
        const int blocks = (N + (kWarpsPerBlock * kRows) - 1) / (kWarpsPerBlock * kRows);
        eaq2_vec_m4_wht32_kernel<M_BATCH, kRows><<<blocks, kThreads, 0, stream>>>(N, K, x, w_q, s_fp8, out);
        return;
    }

    if constexpr (M_BATCH == 1) {
        constexpr int kRows = 1;
        const int blocks = (N + (kWarpsPerBlock * kRows) - 1) / (kWarpsPerBlock * kRows);
        eaq2_vec_m4_fast_kernel<M_BATCH, kRows><<<blocks, kThreads, 0, stream>>>(N, K, x, w_q, s_fp8, out);
        return;
    } else {
        constexpr int kRows = 2;
        const int blocks = (N + (kWarpsPerBlock * kRows) - 1) / (kWarpsPerBlock * kRows);
        eaq2_vec_m4_fast_kernel<M_BATCH, kRows><<<blocks, kThreads, 0, stream>>>(N, K, x, w_q, s_fp8, out);
    }
}

}  // namespace

extern "C" void eaq2_gemv_m4_cuda_launch(
    int M, int N, int K, int use_wht32,
    const float* x, const uint8_t* w_q, const uint8_t* s_fp8, float* out,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || !x || !w_q || !s_fp8 || !out) return;
    const bool aligned = ((((uintptr_t)x | (uintptr_t)w_q) & 15u) == 0u);
    if (M <= 4 && (K & 63) == 0 && aligned) {
        switch (M) {
            case 1: launch_eaq2_fast<1>(N, K, use_wht32, x, w_q, s_fp8, out, stream); return;
            case 2: launch_eaq2_fast<2>(N, K, use_wht32, x, w_q, s_fp8, out, stream); return;
            case 3: launch_eaq2_fast<3>(N, K, use_wht32, x, w_q, s_fp8, out, stream); return;
            case 4: launch_eaq2_fast<4>(N, K, use_wht32, x, w_q, s_fp8, out, stream); return;
            default: break;
        }
    }
    const int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    eaq2_vec_tail_kernel<<<blocks, kThreads, 0, stream>>>(
        M, N, K, use_wht32, x, w_q, s_fp8, out
    );
}
