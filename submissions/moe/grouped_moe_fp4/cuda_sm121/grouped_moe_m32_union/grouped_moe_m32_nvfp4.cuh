// NVFP4 (E2M1 nibbles + E4M3FN group-16 scales + tensor scale2) decode helpers,
// bank-free SMEM dot-product kernels, and streaming load primitives.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#endif

namespace gmoe_m32 {

static constexpr int kSlabCols = 512;
static constexpr int kSlabF4 = kSlabCols >> 2;      // 128 float4s per slab
static constexpr int kSlabPadF4 = (kSlabF4 >> 3) * 9; // 144 padded float4s (bank-free)

__device__ __forceinline__ uint4 ld_stream_u4(const uint4* ptr, bool evict_first) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 out;
    if (evict_first) {
        asm volatile("ld.global.nc.L1::evict_first.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                     : "l"(ptr));
    } else {
        asm volatile("ld.global.nc.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                     : "l"(ptr));
    }
    return out;
#else
    (void)evict_first;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float e2m1_lut(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ float2 e2m1x2_f2(unsigned low8) {
#if __has_include(<cuda_fp4.h>) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(low8),
        __NV_E2M1
    );
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
#else
    return make_float2(e2m1_lut(low8 & 0x0Fu), e2m1_lut((low8 >> 4) & 0x0Fu));
#endif
}

__device__ __forceinline__ float e4m3_to_float(uint8_t byte_val) {
    const unsigned exp = (static_cast<unsigned>(byte_val) >> 3) & 0x0Fu;
    const unsigned mant = static_cast<unsigned>(byte_val) & 0x07u;
    float val = __int_as_float(static_cast<int>(((exp + 120u) << 23) | (mant << 20)));
    if (exp == 0u) val = static_cast<float>(mant) * 0.001953125f;
    if (exp == 15u && mant == 7u) val = __int_as_float(0x7fc00000);
    return (byte_val & 0x80u) ? -val : val;
}

__device__ __forceinline__ float2 e4m3x2_f2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    unsigned h2 = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(
        e4m3_to_float(static_cast<uint8_t>(pair & 0xFFu)),
        e4m3_to_float(static_cast<uint8_t>(pair >> 8))
    );
#endif
}

// Decode 16 packed E2M1 nibbles ONCE and dot against n_tok bank-free SMEM rows.
template <int TM>
__device__ __forceinline__ void acc16_e2m1_smem(
    uint2 w2,
    const float4 (*s_buf)[kSlabPadF4],
    int s_idx,
    float sc,
    float* dst,
    int n_tok
) {
    const float2 q0 = e2m1x2_f2(w2.x & 0xFFu);
    const float2 q1 = e2m1x2_f2((w2.x >> 8) & 0xFFu);
    const float2 q2 = e2m1x2_f2((w2.x >> 16) & 0xFFu);
    const float2 q3 = e2m1x2_f2((w2.x >> 24) & 0xFFu);
    const float2 q4 = e2m1x2_f2(w2.y & 0xFFu);
    const float2 q5 = e2m1x2_f2((w2.y >> 8) & 0xFFu);
    const float2 q6 = e2m1x2_f2((w2.y >> 16) & 0xFFu);
    const float2 q7 = e2m1x2_f2((w2.y >> 24) & 0xFFu);
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < n_tok) {
            const float4 a0 = s_buf[t][s_idx + 0];
            const float4 a1 = s_buf[t][s_idx + 1];
            const float4 a2 = s_buf[t][s_idx + 2];
            const float4 a3 = s_buf[t][s_idx + 3];
            float d = q0.x * a0.x;
            d = fmaf(q0.y, a0.y, d);
            d = fmaf(q1.x, a0.z, d);
            d = fmaf(q1.y, a0.w, d);
            d = fmaf(q2.x, a1.x, d);
            d = fmaf(q2.y, a1.y, d);
            d = fmaf(q3.x, a1.z, d);
            d = fmaf(q3.y, a1.w, d);
            d = fmaf(q4.x, a2.x, d);
            d = fmaf(q4.y, a2.y, d);
            d = fmaf(q5.x, a2.z, d);
            d = fmaf(q5.y, a2.w, d);
            d = fmaf(q6.x, a3.x, d);
            d = fmaf(q6.y, a3.y, d);
            d = fmaf(q7.x, a3.z, d);
            d = fmaf(q7.y, a3.w, d);
            dst[t] = fmaf(d, sc, dst[t]);
        }
    }
}

__device__ __forceinline__ float silu_mul(float gate_v, float up_v) {
    return (gate_v / (1.0f + __expf(-gate_v))) * up_v;
}

}  // namespace gmoe_m32
