// SM121 Challenger (`grouped_moe_hw_bankfree`) for moe/grouped_moe_fp4:
// Eliminates 32-way SMEM bank conflicts via +4-float bank padding per 32-float chunk +
// hardware SM121 cvt.rn.f16x2.e2m1x2 vector decode (replacing scalar 16-entry LUT lookups) +
// vectorized float4 SMEM loads and coalesced out stores, zero spills.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int kMaxGmoeActFloats = 256 * 1024;
__device__ float g_gmoe_act[kMaxGmoeActFloats];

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

__global__ void __launch_bounds__(256) gmoe_gate_up_u4_bf_kernel(
    int tokens, int hidden, int inter, int top_k,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ gate_w_fp4,
    const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4,
    const float* __restrict__ up_scales,
    float* __restrict__ act_out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j0 = static_cast<int>(blockIdx.x) * 32 + warp * 4;
    const int k = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(blockIdx.z);
    if (t >= tokens || k >= top_k) return;

    // Padded SMEM: 9 float4s per 32-float chunk avoids 32-way bank conflicts across lanes.
    extern __shared__ float4 smem_x4[];
    const float4* __restrict__ xt4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * hidden);
    const int hidden4 = hidden >> 2;
    for (int i = tid; i < hidden4; i += 256) {
        const int g2 = i >> 3;
        const int sub = i & 7;
        smem_x4[g2 * 9 + sub] = __ldg(xt4 + i);
    }
    __syncthreads();

    if (j0 >= inter) return;
    const int nr = (inter - j0 >= 4) ? 4 : (inter - j0);

    const int ex = __ldg(expert_ids + t * top_k + k);
    const int groups_h = hidden >> 4;
    const int groups_h2 = groups_h >> 1;
    const size_t gu_bytes_e = static_cast<size_t>(inter) * (hidden >> 1);
    const size_t gu_sc_e = static_cast<size_t>(inter) * groups_h;

    const uint4* __restrict__ gp = reinterpret_cast<const uint4*>(
        gate_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j0) * (hidden >> 1));
    const float2* __restrict__ gs = reinterpret_cast<const float2*>(
        gate_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j0) * groups_h);
    const uint4* __restrict__ up = reinterpret_cast<const uint4*>(
        up_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j0) * (hidden >> 1));
    const float2* __restrict__ us = reinterpret_cast<const float2*>(
        up_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j0) * groups_h);

    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;
    for (int g2 = lane; g2 < groups_h2; g2 += 32) {
        const float4 a0 = smem_x4[g2 * 9 + 0];
        const float4 a1 = smem_x4[g2 * 9 + 1];
        const float4 a2 = smem_x4[g2 * 9 + 2];
        const float4 a3 = smem_x4[g2 * 9 + 3];
        const float4 b0 = smem_x4[g2 * 9 + 4];
        const float4 b1 = smem_x4[g2 * 9 + 5];
        const float4 b2 = smem_x4[g2 * 9 + 6];
        const float4 b3 = smem_x4[g2 * 9 + 7];

        {
            const uint4 gw = __ldg(gp + g2);
            const float2 gsc = __ldg(gs + g2);
            const uint4 uw = __ldg(up + g2);
            const float2 usc = __ldg(us + g2);
            ga0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.x, gw.y), a0, a1, a2, a3), gsc.x, ga0);
            ga0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.z, gw.w), b0, b1, b2, b3), gsc.y, ga0);
            ua0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.x, uw.y), a0, a1, a2, a3), usc.x, ua0);
            ua0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.z, uw.w), b0, b1, b2, b3), usc.y, ua0);
        }
        if (nr > 1) {
            const uint4 gw = __ldg(gp + groups_h2 + g2);
            const float2 gsc = __ldg(gs + groups_h2 + g2);
            const uint4 uw = __ldg(up + groups_h2 + g2);
            const float2 usc = __ldg(us + groups_h2 + g2);
            ga1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.x, gw.y), a0, a1, a2, a3), gsc.x, ga1);
            ga1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.z, gw.w), b0, b1, b2, b3), gsc.y, ga1);
            ua1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.x, uw.y), a0, a1, a2, a3), usc.x, ua1);
            ua1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.z, uw.w), b0, b1, b2, b3), usc.y, ua1);
        }
        if (nr > 2) {
            const uint4 gw = __ldg(gp + 2 * groups_h2 + g2);
            const float2 gsc = __ldg(gs + 2 * groups_h2 + g2);
            const uint4 uw = __ldg(up + 2 * groups_h2 + g2);
            const float2 usc = __ldg(us + 2 * groups_h2 + g2);
            ga2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.x, gw.y), a0, a1, a2, a3), gsc.x, ga2);
            ga2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.z, gw.w), b0, b1, b2, b3), gsc.y, ga2);
            ua2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.x, uw.y), a0, a1, a2, a3), usc.x, ua2);
            ua2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.z, uw.w), b0, b1, b2, b3), usc.y, ua2);
        }
        if (nr > 3) {
            const uint4 gw = __ldg(gp + 3 * groups_h2 + g2);
            const float2 gsc = __ldg(gs + 3 * groups_h2 + g2);
            const uint4 uw = __ldg(up + 3 * groups_h2 + g2);
            const float2 usc = __ldg(us + 3 * groups_h2 + g2);
            ga3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.x, gw.y), a0, a1, a2, a3), gsc.x, ga3);
            ga3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(gw.z, gw.w), b0, b1, b2, b3), gsc.y, ga3);
            ua3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.x, uw.y), a0, a1, a2, a3), usc.x, ua3);
            ua3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(uw.z, uw.w), b0, b1, b2, b3), usc.y, ua3);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ga0 += __shfl_xor_sync(0xffffffffu, ga0, off);
        ua0 += __shfl_xor_sync(0xffffffffu, ua0, off);
        if (nr > 1) {
            ga1 += __shfl_xor_sync(0xffffffffu, ga1, off);
            ua1 += __shfl_xor_sync(0xffffffffu, ua1, off);
        }
        if (nr > 2) {
            ga2 += __shfl_xor_sync(0xffffffffu, ga2, off);
            ua2 += __shfl_xor_sync(0xffffffffu, ua2, off);
        }
        if (nr > 3) {
            ga3 += __shfl_xor_sync(0xffffffffu, ga3, off);
            ua3 += __shfl_xor_sync(0xffffffffu, ua3, off);
        }
    }

    if (lane == 0) {
        const size_t base = (static_cast<size_t>(t) * top_k + k) * inter + j0;
        if (nr == 4 && ((base & 3u) == 0u)) {
            *reinterpret_cast<float4*>(act_out + base) = make_float4(
                (ga0 / (1.0f + __expf(-ga0))) * ua0,
                (ga1 / (1.0f + __expf(-ga1))) * ua1,
                (ga2 / (1.0f + __expf(-ga2))) * ua2,
                (ga3 / (1.0f + __expf(-ga3))) * ua3);
        } else {
            act_out[base + 0] = (ga0 / (1.0f + __expf(-ga0))) * ua0;
            if (nr > 1) act_out[base + 1] = (ga1 / (1.0f + __expf(-ga1))) * ua1;
            if (nr > 2) act_out[base + 2] = (ga2 / (1.0f + __expf(-ga2))) * ua2;
            if (nr > 3) act_out[base + 3] = (ga3 / (1.0f + __expf(-ga3))) * ua3;
        }
    }
}

__global__ void __launch_bounds__(256) gmoe_down_u4_bf_kernel(
    int tokens, int hidden, int inter, int top_k,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ act_in,
    const uint8_t* __restrict__ down_w_fp4,
    const float* __restrict__ down_scales,
    float* __restrict__ out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c_base = static_cast<int>(blockIdx.x) * 32 + warp * 4;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= tokens) return;

    extern __shared__ float4 smem_a4[];
    const int tk_inter4 = (top_k * inter) >> 2;
    const float4* __restrict__ src_a4 = reinterpret_cast<const float4*>(
        act_in + static_cast<size_t>(t) * top_k * inter);
    for (int i = tid; i < tk_inter4; i += 256) {
        const int g2 = i >> 3;
        const int sub = i & 7;
        smem_a4[g2 * 9 + sub] = src_a4[i];
    }
    __syncthreads();

    if (c_base >= hidden) return;
    const int nc = (hidden - c_base >= 4) ? 4 : (hidden - c_base);

    const int groups_i = inter >> 4;
    const int groups_i2 = groups_i >> 1;
    const int padded_stride_k = groups_i2 * 9;
    const size_t dn_bytes_e = static_cast<size_t>(hidden) * (inter >> 1);
    const size_t dn_sc_e = static_cast<size_t>(hidden) * groups_i;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int ex = __ldg(expert_ids + t * top_k + k);
        const float wt = __ldg(expert_weights + t * top_k + k);
        const uint4* __restrict__ dp = reinterpret_cast<const uint4*>(
            down_w_fp4 + static_cast<size_t>(ex) * dn_bytes_e + static_cast<size_t>(c_base) * (inter >> 1));
        const float2* __restrict__ ds = reinterpret_cast<const float2*>(
            down_scales + static_cast<size_t>(ex) * dn_sc_e + static_cast<size_t>(c_base) * groups_i);
        const float4* __restrict__ ka4 = smem_a4 + static_cast<size_t>(k) * padded_stride_k;

        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        for (int g2 = lane; g2 < groups_i2; g2 += 32) {
            const float4 a0 = ka4[g2 * 9 + 0];
            const float4 a1 = ka4[g2 * 9 + 1];
            const float4 a2 = ka4[g2 * 9 + 2];
            const float4 a3 = ka4[g2 * 9 + 3];
            const float4 b0 = ka4[g2 * 9 + 4];
            const float4 b1 = ka4[g2 * 9 + 5];
            const float4 b2 = ka4[g2 * 9 + 6];
            const float4 b3 = ka4[g2 * 9 + 7];
            {
                const uint4 dw = __ldg(dp + g2);
                const float2 sc = __ldg(ds + g2);
                da0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.x, dw.y), a0, a1, a2, a3), sc.x, da0);
                da0 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.z, dw.w), b0, b1, b2, b3), sc.y, da0);
            }
            if (nc > 1) {
                const uint4 dw = __ldg(dp + groups_i2 + g2);
                const float2 sc = __ldg(ds + groups_i2 + g2);
                da1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.x, dw.y), a0, a1, a2, a3), sc.x, da1);
                da1 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.z, dw.w), b0, b1, b2, b3), sc.y, da1);
            }
            if (nc > 2) {
                const uint4 dw = __ldg(dp + 2 * groups_i2 + g2);
                const float2 sc = __ldg(ds + 2 * groups_i2 + g2);
                da2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.x, dw.y), a0, a1, a2, a3), sc.x, da2);
                da2 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.z, dw.w), b0, b1, b2, b3), sc.y, da2);
            }
            if (nc > 3) {
                const uint4 dw = __ldg(dp + 3 * groups_i2 + g2);
                const float2 sc = __ldg(ds + 3 * groups_i2 + g2);
                da3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.x, dw.y), a0, a1, a2, a3), sc.x, da3);
                da3 = fmaf(gmoe_dot_u2_f4_hw(make_uint2(dw.z, dw.w), b0, b1, b2, b3), sc.y, da3);
            }
        }
        tot0 = fmaf(wt, da0, tot0);
        if (nc > 1) tot1 = fmaf(wt, da1, tot1);
        if (nc > 2) tot2 = fmaf(wt, da2, tot2);
        if (nc > 3) tot3 = fmaf(wt, da3, tot3);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot0 += __shfl_xor_sync(0xffffffffu, tot0, off);
        if (nc > 1) tot1 += __shfl_xor_sync(0xffffffffu, tot1, off);
        if (nc > 2) tot2 += __shfl_xor_sync(0xffffffffu, tot2, off);
        if (nc > 3) tot3 += __shfl_xor_sync(0xffffffffu, tot3, off);
    }
    if (lane == 0) {
        float* yt = out + static_cast<size_t>(t) * hidden + c_base;
        if (nc == 4 && ((c_base & 3) == 0)) {
            *reinterpret_cast<float4*>(yt) = make_float4(tot0, tot1, tot2, tot3);
        } else {
            yt[0] = tot0;
            if (nc > 1) yt[1] = tot1;
            if (nc > 2) yt[2] = tot2;
            if (nc > 3) yt[3] = tot3;
        }
    }
}

__global__ void __launch_bounds__(256) gmoe_zero_out_kernel(int n, float* __restrict__ out) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) out[i] = 0.0f;
}

__global__ void __launch_bounds__(256) gmoe_generic_tk_kernel(
    int tokens, int hidden, int inter, int top_k, int group_size,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint8_t* __restrict__ gate_w_fp4,
    const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4,
    const float* __restrict__ up_scales,
    const uint8_t* __restrict__ down_w_fp4,
    const float* __restrict__ down_scales,
    float* __restrict__ out
) {
    extern __shared__ float smem[];
    float* smem_x = smem;
    float* smem_act = smem + hidden;

    const int t = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= tokens || k >= top_k) return;

    const float* xt = x + static_cast<size_t>(t) * hidden;
    for (int i = tid; i < hidden; i += 256) smem_x[i] = __ldg(xt + i);
    __syncthreads();

    const int ex = __ldg(expert_ids + t * top_k + k);
    const float wt = __ldg(expert_weights + t * top_k + k);

    const size_t gu_bytes_e = static_cast<size_t>(inter) * (hidden >> 1);
    const size_t gu_sc_e = static_cast<size_t>(inter) * (hidden / group_size);
    const size_t dn_bytes_e = static_cast<size_t>(hidden) * (inter >> 1);
    const size_t dn_sc_e = static_cast<size_t>(hidden) * (inter / group_size);

    const int groups_h = hidden / group_size;
    for (int j = tid; j < inter; j += 256) {
        const uint8_t* gp = gate_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1);
        const float* gs = gate_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;
        const uint8_t* up = up_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1);
        const float* us = up_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;
        float ga = 0.0f, ua = 0.0f;
        for (int g = 0; g < groups_h; ++g) {
            float sg = 0.0f, su = 0.0f;
            const int b0 = g * (group_size >> 1);
            const int x0 = g * group_size;
            for (int p = 0; p < (group_size >> 1); ++p) {
                const uint8_t gb = gp[b0 + p];
                const uint8_t ub = up[b0 + p];
                sg = fmaf(gmoe_e2m1(gb), smem_x[x0 + p * 2], fmaf(gmoe_e2m1(gb >> 4), smem_x[x0 + p * 2 + 1], sg));
                su = fmaf(gmoe_e2m1(ub), smem_x[x0 + p * 2], fmaf(gmoe_e2m1(ub >> 4), smem_x[x0 + p * 2 + 1], su));
            }
            ga = fmaf(sg, gs[g], ga);
            ua = fmaf(su, us[g], ua);
        }
        smem_act[j] = (ga / (1.0f + __expf(-ga))) * ua;
    }
    __syncthreads();

    float* yt = out + static_cast<size_t>(t) * hidden;
    const int groups_i = inter / group_size;
    for (int c = tid; c < hidden; c += 256) {
        const uint8_t* dp = down_w_fp4 + static_cast<size_t>(ex) * dn_bytes_e + static_cast<size_t>(c) * (inter >> 1);
        const float* ds = down_scales + static_cast<size_t>(ex) * dn_sc_e + static_cast<size_t>(c) * groups_i;
        float da = 0.0f;
        for (int g = 0; g < groups_i; ++g) {
            float sd = 0.0f;
            const int b0 = g * (group_size >> 1);
            const int a0 = g * group_size;
            for (int p = 0; p < (group_size >> 1); ++p) {
                const uint8_t db = dp[b0 + p];
                sd = fmaf(gmoe_e2m1(db), smem_act[a0 + p * 2], fmaf(gmoe_e2m1(db >> 4), smem_act[a0 + p * 2 + 1], sd));
            }
            da = fmaf(sd, ds[g], da);
        }
        atomicAdd(&yt[c], wt * da);
    }
}

}  // namespace

extern "C" void grouped_moe_fp4_cuda_launch(
    int tokens, int hidden, int inter, int n_experts, int top_k, int group_size,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* gate_w_fp4, const float* gate_scales,
    const uint8_t* up_w_fp4, const float* up_scales,
    const uint8_t* down_w_fp4, const float* down_scales,
    float* out, cudaStream_t stream
) {
    (void)n_experts;
    const size_t act_elems = static_cast<size_t>(tokens) * top_k * inter;
    const size_t smem_gu = static_cast<size_t>(hidden >> 5) * 9u * sizeof(float4);
    const size_t smem_dn = static_cast<size_t>((top_k * inter) >> 5) * 9u * sizeof(float4);
    if (group_size == 16 && (hidden & 31) == 0 && (inter & 31) == 0 &&
        act_elems <= static_cast<size_t>(kMaxGmoeActFloats) &&
        smem_gu <= 49152u && smem_dn <= 49152u) {
        float* act_ptr = nullptr;
        cudaGetSymbolAddress(reinterpret_cast<void**>(&act_ptr), g_gmoe_act);
        gmoe_gate_up_u4_bf_kernel<<<dim3((inter + 31) / 32, top_k, tokens), 256, smem_gu, stream>>>(
            tokens, hidden, inter, top_k, x, expert_ids,
            gate_w_fp4, gate_scales, up_w_fp4, up_scales, act_ptr
        );
        gmoe_down_u4_bf_kernel<<<dim3((hidden + 31) / 32, tokens), 256, smem_dn, stream>>>(
            tokens, hidden, inter, top_k, expert_ids, expert_weights, act_ptr,
            down_w_fp4, down_scales, out
        );
    } else {
        const int n_out = tokens * hidden;
        gmoe_zero_out_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(n_out, out);
        const size_t smem = static_cast<size_t>(hidden + inter) * sizeof(float);
        gmoe_generic_tk_kernel<<<dim3(tokens, top_k), 256, smem, stream>>>(
            tokens, hidden, inter, top_k, group_size, x, expert_ids, expert_weights,
            gate_w_fp4, gate_scales, up_w_fp4, up_scales, down_w_fp4, down_scales, out
        );
    }
}
