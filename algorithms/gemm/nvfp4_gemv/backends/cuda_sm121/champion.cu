// SM121 NVFP4 GEMV Challenger (`nvfp4_gemv_lut256_ilp2`):
// 1. Pre-populates 256-entry uint32 E2M1x2->FP16x2 LUT in __shared__ (1 KiB) + x in __shared__ __half2 (8 KiB).
// 2. Replaces 32 float LUT + 16 f32->f16x2 conversions per 32-weight chunk with 1 SMEM read per byte.
// 3. Persistent 144-CTA grid (3 CTAs/SM x 8 warps/CTA = 1152 warps) with 2-row ILP prefetching.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint16_t nvfp4_e2m1_to_f16_bits(uint32_t nib) {
    const uint32_t s = (nib & 8u) << 12;
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m == 0u) ? 0u : ((m == 1u) ? 0x3800u : ((m << 9) + 0x3800u));
    return static_cast<uint16_t>(s | mag);
}

__device__ __forceinline__ __half2 nvfp4_lut_f16x2(const unsigned* __restrict__ s_lut, uint32_t byte_val) {
    const unsigned raw = s_lut[byte_val & 0xFFu];
    return *reinterpret_cast<const __half2*>(&raw);
}

__device__ __forceinline__ float nvfp4_e2m1_decode(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ float nvfp4_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float nvfp4_dot_row_lut(
    const unsigned* __restrict__ s_lut,
    const uint4 w4, float sc0, float sc1, const __half2* __restrict__ xh
) {
    __half2 p0 = __hmul2(nvfp4_lut_f16x2(s_lut, w4.x), xh[0]);
    p0 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.x >> 8), xh[1], p0);
    p0 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.x >> 16), xh[2], p0);
    p0 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.x >> 24), xh[3], p0);
    p0 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.y), xh[4], p0);
    p0 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.y >> 8), xh[5], p0);
    p0 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.y >> 16), xh[6], p0);
    p0 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.y >> 24), xh[7], p0);

    __half2 p1 = __hmul2(nvfp4_lut_f16x2(s_lut, w4.z), xh[8]);
    p1 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.z >> 8), xh[9], p1);
    p1 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.z >> 16), xh[10], p1);
    p1 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.z >> 24), xh[11], p1);
    p1 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.w), xh[12], p1);
    p1 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.w >> 8), xh[13], p1);
    p1 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.w >> 16), xh[14], p1);
    p1 = __hfma2(nvfp4_lut_f16x2(s_lut, w4.w >> 24), xh[15], p1);

    const float2 pf0 = __half22float2(p0);
    const float2 pf1 = __half22float2(p1);
    return (pf0.x + pf0.y) * sc0 + (pf1.x + pf1.y) * sc1;
}

__global__ void __launch_bounds__(256)
nvfp4_gemv_lut256_ilp2_kernel(
    int N, int K, int group_size,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    float* __restrict__ out
) {
    __shared__ __align__(16) __half2 sx[2048];
    __shared__ __align__(16) unsigned s_lut[256];
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int groups = K / group_size;
    const size_t half_cols = static_cast<size_t>(K >> 1);

    {
        const uint32_t lo = nvfp4_e2m1_to_f16_bits(static_cast<uint32_t>(tx & 0x0F));
        const uint32_t hi = nvfp4_e2m1_to_f16_bits(static_cast<uint32_t>((tx >> 4) & 0x0F));
        s_lut[tx] = lo | (hi << 16);
    }

    if (group_size == 16 && (K & 31) == 0 && K <= 4096 &&
        ((((uintptr_t)x | (uintptr_t)w_packed) & 15u) == 0u)) {
        const int vec4_k = K >> 2;
        for (int idx = tx; idx < vec4_k; idx += 256) {
            const float4 x4 = __ldg(reinterpret_cast<const float4*>(x) + idx);
            sx[idx * 2 + 0] = __floats2half2_rn(x4.x, x4.y);
            sx[idx * 2 + 1] = __floats2half2_rn(x4.z, x4.w);
        }
        __syncthreads();

        const bool scales_vec2 = ((groups & 1) == 0) && ((((uintptr_t)scales) & 7u) == 0u);
        const int iters = static_cast<int>(half_cols >> 9);

        if (iters == 4 && scales_vec2) {
            __half2 xh[4][16];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int col0 = (it * 512 + lane * 16) * 2;
                const uint4* xp = reinterpret_cast<const uint4*>(&sx[col0 >> 1]);
                const uint4 a = xp[0];
                const uint4 b = xp[1];
                const uint4 c = xp[2];
                const uint4 d = xp[3];
                const __half2* ha = reinterpret_cast<const __half2*>(&a);
                const __half2* hb = reinterpret_cast<const __half2*>(&b);
                const __half2* hc = reinterpret_cast<const __half2*>(&c);
                const __half2* hd = reinterpret_cast<const __half2*>(&d);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    xh[it][e + 0] = ha[e];
                    xh[it][e + 4] = hb[e];
                    xh[it][e + 8] = hc[e];
                    xh[it][e + 12] = hd[e];
                }
            }
            const int stride2 = total_warps * 2;
            int row = global_warp;
            for (; row + total_warps < N; row += stride2) {
                const int row1 = row + total_warps;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                const uint8_t* wrow0 = w_packed + static_cast<size_t>(row) * half_cols;
                const uint8_t* wrow1 = w_packed + static_cast<size_t>(row1) * half_cols;
                const float* srow0 = scales + static_cast<size_t>(row) * groups;
                const float* srow1 = scales + static_cast<size_t>(row1) * groups;
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int c_byte = it * 512 + lane * 16;
                    const int g0 = (c_byte * 2) >> 4;
                    const uint4 w4a = __ldcs(reinterpret_cast<const uint4*>(wrow0 + c_byte));
                    const float2 sc2a = __ldcs(reinterpret_cast<const float2*>(&srow0[g0]));
                    const uint4 w4b = __ldcs(reinterpret_cast<const uint4*>(wrow1 + c_byte));
                    const float2 sc2b = __ldcs(reinterpret_cast<const float2*>(&srow1[g0]));
                    acc0 += nvfp4_dot_row_lut(s_lut, w4a, sc2a.x, sc2a.y, xh[it]);
                    acc1 += nvfp4_dot_row_lut(s_lut, w4b, sc2b.x, sc2b.y, xh[it]);
                }
                const float p0 = nvfp4_warp_sum(acc0);
                const float p1 = nvfp4_warp_sum(acc1);
                if (lane == 0) {
                    out[row] = p0;
                    out[row1] = p1;
                }
            }
            if (row < N) {
                float acc0 = 0.0f;
                const uint8_t* wrow0 = w_packed + static_cast<size_t>(row) * half_cols;
                const float* srow0 = scales + static_cast<size_t>(row) * groups;
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int c_byte = it * 512 + lane * 16;
                    const int g0 = (c_byte * 2) >> 4;
                    const uint4 w4a = __ldcs(reinterpret_cast<const uint4*>(wrow0 + c_byte));
                    const float2 sc2a = __ldcs(reinterpret_cast<const float2*>(&srow0[g0]));
                    acc0 += nvfp4_dot_row_lut(s_lut, w4a, sc2a.x, sc2a.y, xh[it]);
                }
                const float p0 = nvfp4_warp_sum(acc0);
                if (lane == 0) out[row] = p0;
            }
            return;
        }

        for (int row = global_warp; row < N; row += total_warps) {
            float acc = 0.0f;
            const uint8_t* wrow = w_packed + static_cast<size_t>(row) * half_cols;
            const float* srow = scales + static_cast<size_t>(row) * groups;
            for (int c_byte = lane * 16; c_byte < static_cast<int>(half_cols); c_byte += 512) {
                const int col0 = c_byte * 2;
                const int g0 = col0 >> 4;
                const __half2* xhp = &sx[col0 >> 1];
                const uint4 w4 = __ldcs(reinterpret_cast<const uint4*>(wrow + c_byte));
                float sc0, sc1;
                if (scales_vec2) {
                    const float2 sc2 = __ldcs(reinterpret_cast<const float2*>(&srow[g0]));
                    sc0 = sc2.x;
                    sc1 = sc2.y;
                } else {
                    sc0 = __ldcs(&srow[g0]);
                    sc1 = __ldcs(&srow[g0 + 1]);
                }
                acc += nvfp4_dot_row_lut(s_lut, w4, sc0, sc1, xhp);
            }
            const float part = nvfp4_warp_sum(acc);
            if (lane == 0) out[row] = part;
        }
        return;
    }

    for (int row = global_warp; row < N; row += total_warps) {
        float acc = 0.0f;
        for (int g = lane; g < groups; g += 32) {
            const int k0 = g * group_size;
            const uint8_t* rp = w_packed + static_cast<size_t>(row) * half_cols + (k0 >> 1);
            float g_acc = 0.0f;
            for (int p = 0; p < (group_size >> 1); ++p) {
                const uint8_t byte = rp[p];
                g_acc += nvfp4_e2m1_decode(byte & 0x0Fu) * x[k0 + p * 2] +
                         nvfp4_e2m1_decode(byte >> 4) * x[k0 + p * 2 + 1];
            }
            acc = fmaf(g_acc, __ldcs(&scales[static_cast<size_t>(row) * groups + g]), acc);
        }
        const float part = nvfp4_warp_sum(acc);
        if (lane == 0) out[row] = part;
    }
}

}  // namespace

extern "C" void nvfp4_gemv_cuda_launch(
    int N, int K, int group_size,
    const float* x, const uint8_t* w_packed, const float* scales, float* out,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || group_size <= 0) return;
    int blocks = (N + 7) / 8;
    if (blocks > 96) blocks = 96;
    nvfp4_gemv_lut256_ilp2_kernel<<<blocks, 256, 0, stream>>>(
        N, K, group_size, x, w_packed, scales, out
    );
}
