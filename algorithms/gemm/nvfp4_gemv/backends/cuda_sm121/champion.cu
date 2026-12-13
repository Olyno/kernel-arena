// SamLookup SM121 Challenger for gemm/nvfp4_gemv:
// Coalesced uint4 packed weight loads + vectorized float4 __ldg activation loads +
// __ldg per-group scales + SM121a cvt.rn.f16x2.e2m1x2 hardware nibble decode + R=4 reuse.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float sam_e2m1_decode(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ __half2 sam_e2m1x2_to_f16x2(unsigned low8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM121_ALL)
    unsigned raw = 0u;
    asm("{ .reg .b8 s; cvt.u8.u32 s, %1; cvt.rn.f16x2.e2m1x2 %0, s; }"
        : "=r"(raw)
        : "r"(low8));
    return *reinterpret_cast<const __half2*>(&raw);
#else
    return __floats2half2_rn(sam_e2m1_decode(static_cast<uint8_t>(low8 & 0xFu)),
                             sam_e2m1_decode(static_cast<uint8_t>((low8 >> 4) & 0xFu)));
#endif
}

__device__ __forceinline__ float sam_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int R>
__global__ void __launch_bounds__(256)
sam_lookup_nvfp4_gemv_kernel(
    int N, int K, int group_size,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    float* __restrict__ out
) {
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row0 = static_cast<int>(blockIdx.x) * warps * R + warp * R;
    const int groups = K / group_size;
    const size_t half_cols = static_cast<size_t>(K >> 1);

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    if (group_size == 16 && (K & 31) == 0 && ((((uintptr_t)x | (uintptr_t)w_packed) & 15u) == 0u)) {
        for (int c_byte = lane * 16; c_byte < static_cast<int>(half_cols); c_byte += 512) {
            const int col0 = c_byte * 2;
            const int g0 = col0 >> 4;
            float xv[32];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float4 x4 = __ldg(reinterpret_cast<const float4*>(x + col0 + v * 4));
                xv[v * 4 + 0] = x4.x;
                xv[v * 4 + 1] = x4.y;
                xv[v * 4 + 2] = x4.z;
                xv[v * 4 + 3] = x4.w;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row >= N) continue;
                const uint4 w4 = *reinterpret_cast<const uint4*>(
                    w_packed + static_cast<size_t>(row) * half_cols + c_byte);
                const float* srow = scales + static_cast<size_t>(row) * groups;
                const float sc0 = __ldg(&srow[g0]);
                const float sc1 = __ldg(&srow[g0 + 1]);
                const unsigned words[4] = {w4.x, w4.y, w4.z, w4.w};
                float g_acc0 = 0.0f;
                float g_acc1 = 0.0f;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float2 wf0 = __half22float2(sam_e2m1x2_to_f16x2(words[0] >> (b * 8)));
                    const float2 wf1 = __half22float2(sam_e2m1x2_to_f16x2(words[1] >> (b * 8)));
                    const float2 wf2 = __half22float2(sam_e2m1x2_to_f16x2(words[2] >> (b * 8)));
                    const float2 wf3 = __half22float2(sam_e2m1x2_to_f16x2(words[3] >> (b * 8)));
                    g_acc0 = fmaf(wf0.x, xv[b * 2 + 0], g_acc0);
                    g_acc0 = fmaf(wf0.y, xv[b * 2 + 1], g_acc0);
                    g_acc0 = fmaf(wf1.x, xv[8 + b * 2 + 0], g_acc0);
                    g_acc0 = fmaf(wf1.y, xv[8 + b * 2 + 1], g_acc0);
                    g_acc1 = fmaf(wf2.x, xv[16 + b * 2 + 0], g_acc1);
                    g_acc1 = fmaf(wf2.y, xv[16 + b * 2 + 1], g_acc1);
                    g_acc1 = fmaf(wf3.x, xv[24 + b * 2 + 0], g_acc1);
                    g_acc1 = fmaf(wf3.y, xv[24 + b * 2 + 1], g_acc1);
                }
                acc[r] = fmaf(g_acc0, sc0, acc[r]);
                acc[r] = fmaf(g_acc1, sc1, acc[r]);
            }
        }
    } else {
        for (int g = lane; g < groups; g += 32) {
            const int k0 = g * group_size;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row >= N) continue;
                const uint8_t* rp = w_packed + static_cast<size_t>(row) * half_cols + (k0 >> 1);
                float g_acc = 0.0f;
                for (int p = 0; p < (group_size >> 1); ++p) {
                    const uint8_t byte = rp[p];
                    g_acc += sam_e2m1_decode(byte & 0x0Fu) * x[k0 + p * 2] +
                             sam_e2m1_decode(byte >> 4) * x[k0 + p * 2 + 1];
                }
                acc[r] = fmaf(g_acc, __ldg(&scales[static_cast<size_t>(row) * groups + g]), acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float part = sam_warp_sum(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < N) out[row] = part;
    }
}

}  // namespace

extern "C" void nvfp4_gemv_cuda_launch(
    int N, int K, int group_size,
    const float* x, const uint8_t* w_packed, const float* scales, float* out,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || group_size <= 0) return;
    constexpr int kWarpsPerBlk = 8;
    constexpr int kRowsPerWarp = 4;
    constexpr int kRowsPerBlk = kWarpsPerBlk * kRowsPerWarp;
    const int blocks = (N + kRowsPerBlk - 1) / kRowsPerBlk;
    sam_lookup_nvfp4_gemv_kernel<kRowsPerWarp><<<blocks, kWarpsPerBlk * 32, 0, stream>>>(
        N, K, group_size, x, w_packed, scales, out
    );
}
