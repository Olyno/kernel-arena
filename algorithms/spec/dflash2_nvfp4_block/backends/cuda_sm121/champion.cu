// SM121 challenger: W4A16 NVFP4 (E2M1 nibble + E4M3FN group scale + FP32 scale2)
// block-diffusion drafter trio. GEMM fast path assigns one warp per weight row,
// streams each packed byte exactly once and accumulates every activation row in
// registers (template-specialised for B = 1..16), reducing with __shfl_down_sync
// and writing without atomics or spills. A shape-generic fallback covers any
// legal B / K / group combination. Decoding is arithmetic (register-resident):
//   low nibble = even column, high nibble = odd column,
//   E2M1 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} with the top bit as sign,
//   E4M3FN scale = (1 + m/8) * 2^(e-7), subnormals m * 2^-9, 0x7F / 0xFF NaN.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ float e2m1_f(unsigned nib) {
    const unsigned m = nib & 7u;
    const float mag = (m < 2u)
        ? 0.5f * (float)m
        : (1.0f + 0.5f * (float)(m & 1u)) * (float)(1u << ((m >> 1u) - 1u));
    return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ float e4m3f_f(unsigned b) {
    const unsigned e = (b >> 3) & 15u;
    const unsigned m = b & 7u;
    const float sgn = (b & 0x80u) ? -1.0f : 1.0f;
    if (e == 0u) return sgn * ((float)m * 0.001953125f);  /* subnormal: m * 2^-9 */
    if (e == 15u && m == 7u) return (float)NAN;           /* E4M3FN NaN pattern */
    return sgn * ldexpf((float)(8u + m), (int)e - 10);    /* (1 + m/8) * 2^(e-7) */
}

// ---------------------------------------------------------------------------
// W4A16 NVFP4 GEMM: out[b][n] = scale2 * dot(decode(w[n]), x[b]).
// NB (compile-time batch) loads every packed weight byte once and reuses the
// decoded value across all NB activation rows from register accumulators.
// ---------------------------------------------------------------------------
template <int NB>
__global__ void __launch_bounds__(256, 2) nvfp4_gemm_fast_kernel(
    int N, int K, int group_size, int ngroups,
    const float* __restrict__ x, const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_scale, float scale2, float* __restrict__ out)
{
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    if (n >= N) return;
    const int half = K >> 1;
    const int gs = group_size >> 1;
    const uint8_t* __restrict__ qr = w_q + (size_t)n * (size_t)half;
    const uint8_t* __restrict__ sr = w_scale + (size_t)n * (size_t)ngroups;

    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    for (int p = lane; p < half; p += 32) {
        const float sc = e4m3f_f(__ldg(sr + (size_t)(p / gs)));
        const unsigned packed = (unsigned)__ldg(qr + p);
        const float sw0 = sc * e2m1_f(packed & 15u);
        const float sw1 = sc * e2m1_f(packed >> 4);
        const int c0 = 2 * p;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float2 xv = __ldg(reinterpret_cast<const float2*>(x + (size_t)b * (size_t)K + (size_t)c0));
            acc[b] = fmaf(sw0, xv.x, fmaf(sw1, xv.y, acc[b]));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down_sync(0xffffffffu, acc[b], (unsigned)off);
    }
    if (lane == 0) {
        const float s2 = scale2;
#pragma unroll
        for (int b = 0; b < NB; ++b) out[(size_t)b * (size_t)N + (size_t)n] = acc[b] * s2;
    }
}

// Shape-generic fallback: any legal B (including > 16), including partial
// trailing groups; one block per (weight row, 4-token chunk), no atomics.
__global__ void __launch_bounds__(256, 4) nvfp4_gemm_fb_kernel(
    int B, int N, int K, int group_size, int ngroups,
    const float* __restrict__ x, const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_scale, float scale2, float* __restrict__ out)
{
    const int n = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b0 = (int)blockIdx.y * 4;
    const int tb = (B - b0 < 4) ? (B - b0) : 4;
    const int half = K >> 1;
    const int gs = group_size >> 1;
    const uint8_t* __restrict__ qr = w_q + (size_t)n * (size_t)half;
    const uint8_t* __restrict__ sr = w_scale + (size_t)n * (size_t)ngroups;

    float acc[4];
#pragma unroll
    for (int bb = 0; bb < 4; ++bb) acc[bb] = 0.0f;

    for (int p = tid; p < half; p += 256) {
        const float sc = e4m3f_f(__ldg(sr + (size_t)(p / gs)));
        const unsigned packed = (unsigned)__ldg(qr + p);
        const float sw0 = sc * e2m1_f(packed & 15u);
        const float sw1 = sc * e2m1_f(packed >> 4);
        const int c0 = 2 * p;
#pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            if (bb < tb) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x + (size_t)(b0 + bb) * (size_t)K + (size_t)c0));
                acc[bb] = fmaf(sw0, xv.x, fmaf(sw1, xv.y, acc[bb]));
            }
        }
    }

    __shared__ float sred[32];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int bb = 0; bb < 4; ++bb) acc[bb] += __shfl_down_sync(0xffffffffu, acc[bb], (unsigned)off);
    }
    if (lane == 0) {
#pragma unroll
        for (int bb = 0; bb < 4; ++bb) sred[bb * 8 + warp] = acc[bb];
    }
    __syncthreads();
    if (warp == 0 && lane < tb) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += sred[lane * 8 + w];
        out[(size_t)(b0 + lane) * (size_t)N + (size_t)n] = v * scale2;
    }
}

// ---------------------------------------------------------------------------
// Causal grouped dynamic convolution along tokens: one thread per (b, h);
// history taps read prev_x rows when the token index is negative, else zero.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) grouped_dyn_conv_kernel(
    int B, int H, int taps, int group_size, int total,
    const float* __restrict__ x, const float* __restrict__ base_k,
    const float* __restrict__ dyn_w, const float* __restrict__ prev_x, float* __restrict__ out)
{
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= total) return;
    const int b = i / H;
    const int h = i - b * H;
    const int ng = H / group_size;
    const int gcol = h / group_size;
    float acc = 0.0f;
    for (int t = 0; t < taps; ++t) {
        const int bt = b - (taps - 1 - t);
        const float* __restrict__ row;
        if (bt >= 0) {
            row = x + (size_t)bt * (size_t)H;
        } else if (prev_x != nullptr && t < taps - 1) {
            row = prev_x + (size_t)t * (size_t)H;
        } else {
            continue;
        }
        const float coeff = __ldg(base_k + (size_t)t * (size_t)H + (size_t)h)
            + __ldg(dyn_w + ((size_t)b * (size_t)taps + (size_t)t) * (size_t)ng + (size_t)gcol);
        acc = fmaf(coeff, row[h], acc);
    }
    out[i] = acc;
}

// ---------------------------------------------------------------------------
// Sparse candidate-set NVFP4 vocabulary dot: one block per (b, candidate),
// gathering exactly the named packed head rows.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) sparse_nvfp4_head_kernel(
    int C, int H, int group_size, int nscale,
    const uint8_t* __restrict__ head_q, const uint8_t* __restrict__ head_scale,
    float scale2, const float* __restrict__ x, const int32_t* __restrict__ cand_ids,
    float softcap, float* __restrict__ logits)
{
    const int c = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int id = __ldg(cand_ids + (size_t)b * (size_t)C + (size_t)c);
    if (id < 0) {
        if (tid == 0) logits[(size_t)b * (size_t)C + (size_t)c] = 0.0f;
        return;
    }
    const int half = H >> 1;
    const int gs = group_size >> 1;
    const uint8_t* __restrict__ qr = head_q + (size_t)id * (size_t)half;
    const uint8_t* __restrict__ sr = head_scale + (size_t)id * (size_t)nscale;
    const float* __restrict__ xb = x + (size_t)b * (size_t)H;

    float acc = 0.0f;
    for (int p = tid; p < half; p += 256) {
        const float sc = e4m3f_f(__ldg(sr + (size_t)(p / gs)));
        const unsigned packed = (unsigned)__ldg(qr + p);
        const float sw0 = sc * e2m1_f(packed & 15u);
        const float sw1 = sc * e2m1_f(packed >> 4);
        const float2 xv = __ldg(reinterpret_cast<const float2*>(xb + (size_t)(2 * p)));
        acc = fmaf(sw0, xv.x, fmaf(sw1, xv.y, acc));
    }

    __shared__ float sred[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, (unsigned)off);
    if (lane == 0) sred[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += sred[w];
        v *= scale2;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[(size_t)b * (size_t)C + (size_t)c] = v;
    }
}

}  // namespace

extern "C" void dflash2_nvfp4_block_gemm_cuda_launch(
    int B, int N, int K, int group_size,
    const float* x, const uint8_t* w_q, const uint8_t* w_scale,
    float scale2, float* out, cudaStream_t stream)
{
    if (B <= 0 || N <= 0 || K <= 0 || group_size <= 0) return;
    if ((group_size & 1) || (K & 1)) return;  /* packed pairs / byte-aligned groups */
    const int ngroups = (K + group_size - 1) / group_size;
    if (B <= 16 && (K % group_size) == 0) {
        const dim3 grid((unsigned)((N + 7) / 8));
        switch (B) {
            case 1: nvfp4_gemm_fast_kernel<1><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 2: nvfp4_gemm_fast_kernel<2><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 3: nvfp4_gemm_fast_kernel<3><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 4: nvfp4_gemm_fast_kernel<4><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 5: nvfp4_gemm_fast_kernel<5><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 6: nvfp4_gemm_fast_kernel<6><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 7: nvfp4_gemm_fast_kernel<7><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 8: nvfp4_gemm_fast_kernel<8><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 9: nvfp4_gemm_fast_kernel<9><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 10: nvfp4_gemm_fast_kernel<10><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 11: nvfp4_gemm_fast_kernel<11><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 12: nvfp4_gemm_fast_kernel<12><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 13: nvfp4_gemm_fast_kernel<13><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 14: nvfp4_gemm_fast_kernel<14><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            case 15: nvfp4_gemm_fast_kernel<15><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
            default: nvfp4_gemm_fast_kernel<16><<<grid, 256, 0, stream>>>(N, K, group_size, ngroups, x, w_q, w_scale, scale2, out); break;
        }
    } else {
        nvfp4_gemm_fb_kernel<<<dim3((unsigned)N, (unsigned)((B + 3) / 4)), 256, 0, stream>>>(
            B, N, K, group_size, ngroups, x, w_q, w_scale, scale2, out);
    }
}

extern "C" void dflash2_grouped_dyn_conv_cuda_launch(
    int B, int H, int taps, int group_size,
    const float* x, const float* base_k, const float* dyn_w,
    const float* prev_x, float* out, cudaStream_t stream)
{
    if (B <= 0 || H <= 0 || taps <= 0 || group_size <= 0) return;
    if (H % group_size != 0) return;
    if (x == nullptr || base_k == nullptr || dyn_w == nullptr || out == nullptr) return;
    const int total = B * H;
    grouped_dyn_conv_kernel<<<dim3((unsigned)((total + 255) / 256)), 256, 0, stream>>>(
        B, H, taps, group_size, total, x, base_k, dyn_w, prev_x, out);
}

extern "C" void dflash2_sparse_nvfp4_head_cuda_launch(
    int B, int K_cand, int H, int group_size,
    const uint8_t* head_q, const uint8_t* head_scale, float scale2,
    const float* x, const int32_t* cand_ids, float softcap, float* logits,
    cudaStream_t stream)
{
    if (B <= 0 || K_cand <= 0 || H <= 0 || group_size <= 0) return;
    if ((group_size & 1) || (H & 1)) return;
    if (head_q == nullptr || head_scale == nullptr || x == nullptr || cand_ids == nullptr || logits == nullptr) return;
    const int nscale = (H + group_size - 1) / group_size;
    sparse_nvfp4_head_kernel<<<dim3((unsigned)K_cand, (unsigned)B), 256, 0, stream>>>(
        K_cand, H, group_size, nscale, head_q, head_scale, scale2, x, cand_ids, softcap, logits);
}
