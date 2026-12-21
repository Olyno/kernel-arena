// SM121 NVFP4 (E2M1) decode helpers for moe/grouped_moe_fp4: shared by the fast
// float4-tiled kernels and the shared-memory fallback path.
#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float gmoe_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ float2 gmoe_e2m1x2_f2(unsigned low8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM121_ALL)
    unsigned raw = 0u;
    asm("{ .reg .b8 s; cvt.u8.u32 s, %1; cvt.rn.f16x2.e2m1x2 %0, s; }"
        : "=r"(raw)
        : "r"(low8));
    return __half22float2(*reinterpret_cast<const __half2*>(&raw));
#else
    return make_float2(gmoe_e2m1(low8 & 0xFu), gmoe_e2m1((low8 >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float gmoe_dot_u2_f4_hw(
    uint2 w2,
    float4 a0, float4 a1, float4 a2, float4 a3
) {
    const uint32_t lo = w2.x;
    const uint32_t hi = w2.y;
    const float2 w0 = gmoe_e2m1x2_f2(lo & 0xFFu);
    const float2 w1 = gmoe_e2m1x2_f2((lo >> 8) & 0xFFu);
    const float2 w2f = gmoe_e2m1x2_f2((lo >> 16) & 0xFFu);
    const float2 w3 = gmoe_e2m1x2_f2((lo >> 24) & 0xFFu);
    const float2 w4 = gmoe_e2m1x2_f2(hi & 0xFFu);
    const float2 w5 = gmoe_e2m1x2_f2((hi >> 8) & 0xFFu);
    const float2 w6 = gmoe_e2m1x2_f2((hi >> 16) & 0xFFu);
    const float2 w7 = gmoe_e2m1x2_f2((hi >> 24) & 0xFFu);
    float s = w0.x * a0.x;
    s = fmaf(w0.y, a0.y, s);
    s = fmaf(w1.x, a0.z, s);
    s = fmaf(w1.y, a0.w, s);
    s = fmaf(w2f.x, a1.x, s);
    s = fmaf(w2f.y, a1.y, s);
    s = fmaf(w3.x, a1.z, s);
    s = fmaf(w3.y, a1.w, s);
    s = fmaf(w4.x, a2.x, s);
    s = fmaf(w4.y, a2.y, s);
    s = fmaf(w5.x, a2.z, s);
    s = fmaf(w5.y, a2.w, s);
    s = fmaf(w6.x, a3.x, s);
    s = fmaf(w6.y, a3.y, s);
    s = fmaf(w7.x, a3.z, s);
    s = fmaf(w7.y, a3.w, s);
    return s;
}

}  // namespace
