// SM121a NVFP4 fused dense challenger.
// 8 warps (256 threads) per CTA, 1 warp per weight row (or gate/up pair),
// sharing a cooperative 8x64 activation tile (2 KB smem) loaded once per
// 32-byte weight step. Matches champion.cu's exact lane-strided FMA order
// for bitwise dispatch parity while cutting register pressure to 0 PTX spills
// and eliminating 8x redundant global activation loads.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;  // 256
constexpr int kTileM = 8;
constexpr int kTileB = 32;             // 32 packed bytes = 64 cols per step
constexpr int kTileC = kTileB * 2;     // 64

__device__ __forceinline__ float e2m1_reg(uint8_t nib) {
    const uint32_t q = (uint32_t)nib & 0x07u;
    const uint32_t mag = (q <= 1u)
        ? q * 0x3F000000u
        : (((q >> 1) + 126u) << 23) | ((q & 1u) << 22);
    const uint32_t bits = ((uint32_t)nib & 0x08u) ? (mag | 0x80000000u) : mag;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float e4m3fn_reg(uint8_t c) {
    const uint32_t e = ((uint32_t)c >> 3) & 0x0Fu;
    const uint32_t m = (uint32_t)c & 0x07u;
    const uint32_t sgn = ((uint32_t)c & 0x80u) << 24;
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u | sgn);
    if (e == 0u) {
        const float v = (float)m * 0x1p-9f;
        return sgn ? -v : v;
    }
    return __uint_as_float(((e + 120u) << 23) | (m << 20) | sgn);
}

__device__ __forceinline__ void butterfly8(float* a) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int t = 0; t < kTileM; ++t) {
            a[t] += __shfl_down_sync(0xffffffffu, a[t], off);
        }
    }
}

__device__ __forceinline__ void load_x_tile64(
    float s_x[kTileM][kTileC],
    const float* __restrict__ x,
    int m0, int mt, int K, int c_base
) {
    const int tid = (int)threadIdx.x;
    const int total = mt * kTileC;
    for (int idx = tid; idx < total; idx += kThreads) {
        const int t = idx >> 6;
        const int col = idx & 63;
        s_x[t][col] = __ldg(x + (size_t)(m0 + t) * (size_t)K + (size_t)(c_base + col));
    }
}

__global__ void __launch_bounds__(kThreads) fused_gate_up_swiglu_smem_k(
    int M, int N, int K, int group_size, float scale2,
    const float* __restrict__ x, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ scales, float* __restrict__ out
) {
    __shared__ float s_x[kTileM][kTileC];

    const int half = N >> 1;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int i = (int)blockIdx.x * kWarps + wid;
    const bool valid = (i < half);
    const int groups = K / group_size;
    const int half_k = K >> 1;
    const uint8_t* wg = valid ? (w_packed + (size_t)i * (size_t)half_k) : nullptr;
    const uint8_t* wu = valid ? (wg + (size_t)half * (size_t)half_k) : nullptr;
    const uint8_t* sg_row = valid ? (scales + (size_t)i * (size_t)groups) : nullptr;
    const uint8_t* su_row = valid ? (sg_row + (size_t)half * (size_t)groups) : nullptr;
    const int full_b = half_k & ~(kTileB - 1);

    for (int m0 = 0; m0 < M; m0 += kTileM) {
        const int mt = (M - m0 < kTileM) ? (M - m0) : kTileM;
        float ag[kTileM];
        float au[kTileM];
#pragma unroll
        for (int t = 0; t < kTileM; ++t) {
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }

        for (int b0 = 0; b0 < full_b; b0 += kTileB) {
            load_x_tile64(s_x, x, m0, mt, K, b0 << 1);
            __syncthreads();
            if (valid) {
                const int b = b0 + lane;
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
                const int lc = lane << 1;
                for (int t = 0; t < mt; ++t) {
                    const float x0 = s_x[t][lc];
                    const float x1 = s_x[t][lc + 1];
                    ag[t] = fmaf(w0g, x0, ag[t]);
                    ag[t] = fmaf(w1g, x1, ag[t]);
                    au[t] = fmaf(w0u, x0, au[t]);
                    au[t] = fmaf(w1u, x1, au[t]);
                }
            }
            __syncthreads();
        }

        if (valid) {
            const int b = full_b + lane;
            if (b < half_k) {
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
            butterfly8(ag);
            butterfly8(au);
            if (lane == 0) {
                for (int t = 0; t < mt; ++t) {
                    const float gv = ag[t];
                    const float sv = gv / (1.0f + expf(-gv));
                    out[(size_t)(m0 + t) * (size_t)half + (size_t)i] = sv * au[t];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads) fused_qkvg_smem_k(
    int M, int N_tot, int K, int group_size, float scale2,
    const float* __restrict__ x, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ scales, float* __restrict__ out
) {
    __shared__ float s_x[kTileM][kTileC];

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int r = (int)blockIdx.x * kWarps + wid;
    const bool valid = (r < N_tot);
    const int groups = K / group_size;
    const int half_k = K >> 1;
    const uint8_t* wr = valid ? (w_packed + (size_t)r * (size_t)half_k) : nullptr;
    const uint8_t* sr = valid ? (scales + (size_t)r * (size_t)groups) : nullptr;
    const int full_b = half_k & ~(kTileB - 1);

    for (int m0 = 0; m0 < M; m0 += kTileM) {
        const int mt = (M - m0 < kTileM) ? (M - m0) : kTileM;
        float a[kTileM];
#pragma unroll
        for (int t = 0; t < kTileM; ++t) a[t] = 0.0f;

        for (int b0 = 0; b0 < full_b; b0 += kTileB) {
            load_x_tile64(s_x, x, m0, mt, K, b0 << 1);
            __syncthreads();
            if (valid) {
                const int b = b0 + lane;
                const int c0 = b << 1;
                const float sg = e4m3fn_reg(__ldg(sr + c0 / group_size)) * scale2;
                const uint8_t bw = __ldg(wr + b);
                const float w0 = sg * e2m1_reg((uint8_t)(bw & 0x0Fu));
                const float w1 = sg * e2m1_reg((uint8_t)(bw >> 4));
                const int lc = lane << 1;
                for (int t = 0; t < mt; ++t) {
                    a[t] = fmaf(w0, s_x[t][lc], a[t]);
                    a[t] = fmaf(w1, s_x[t][lc + 1], a[t]);
                }
            }
            __syncthreads();
        }

        if (valid) {
            const int b = full_b + lane;
            if (b < half_k) {
                const int c0 = b << 1;
                const float sg = e4m3fn_reg(__ldg(sr + c0 / group_size)) * scale2;
                const uint8_t bw = __ldg(wr + b);
                const float w0 = sg * e2m1_reg((uint8_t)(bw & 0x0Fu));
                const float w1 = sg * e2m1_reg((uint8_t)(bw >> 4));
                const float* xrow = x + (size_t)m0 * (size_t)K + (size_t)c0;
                for (int t = 0; t < mt; ++t) {
                    a[t] = fmaf(w0, __ldg(xrow + (size_t)t * (size_t)K), a[t]);
                    a[t] = fmaf(w1, __ldg(xrow + (size_t)t * (size_t)K + 1), a[t]);
                }
            }
            butterfly8(a);
            if (lane == 0) {
                for (int t = 0; t < mt; ++t) {
                    out[(size_t)(m0 + t) * (size_t)N_tot + (size_t)r] = a[t];
                }
            }
        }
    }
}

}  // namespace

extern "C" void nvfp4_fused_gate_up_swiglu_cuda_launch(
    int M, int N, int K, int group_size, float scale2,
    const float* x, const uint8_t* w_packed, const uint8_t* scales, float* out,
    cudaStream_t stream
) {
    if (M <= 0 || N < 2 || (N & 1) || K <= 0 || group_size <= 0 || (K % group_size) != 0) return;
    const int blocks = ((N >> 1) + kWarps - 1) / kWarps;
    fused_gate_up_swiglu_smem_k<<<blocks, kThreads, 0, stream>>>(
        M, N, K, group_size, scale2, x, w_packed, scales, out);
}

extern "C" void nvfp4_fused_qkvg_cuda_launch(
    int M, int N_tot, int K, int group_size, float scale2,
    const float* x, const uint8_t* w_packed, const uint8_t* scales, float* out,
    cudaStream_t stream
) {
    if (M <= 0 || N_tot <= 0 || K <= 0 || group_size <= 0 || (K % group_size) != 0) return;
    const int blocks = (N_tot + kWarps - 1) / kWarps;
    fused_qkvg_smem_k<<<blocks, kThreads, 0, stream>>>(
        M, N_tot, K, group_size, scale2, x, w_packed, scales, out);
}
