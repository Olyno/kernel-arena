#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Vectorized 128-bit Scale-Hoisted MXFP4 / EAQ Routed MoE SwiGLU Challenger:
// - Maps each uint4 load (16 bytes = 32 E2M1 nibbles) 1:1 to a 32-element UE8M0 scale block.
// - Hoists scale multiplication outside the 32-element inner reduction (`fmaf(sc, blk_acc, acc)`).
// - Uses constant-table LUT decode and float4 vector activation loads with zero PTX spills.

namespace {

__device__ __forceinline__ float e2m1_decode_fast(uint32_t nibble) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nibble & 15u];
}

__device__ __forceinline__ float ue8m0_decode(uint8_t u) {
    if (u == 0u) return 5.87747175e-39f;
    if (u == 255u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

static constexpr int kMaxStageSlots = 64;
static constexpr int kMaxStageInter = 4096;
__device__ float g_mxfp4_v128_inter[kMaxStageSlots * kMaxStageInter];

__device__ __forceinline__ void accum_u32_e2m1(
    uint32_t w, const float4 xa, const float4 xb, float& acc
) {
    acc = fmaf(e2m1_decode_fast(w), xa.x, acc);
    acc = fmaf(e2m1_decode_fast(w >> 4), xa.y, acc);
    acc = fmaf(e2m1_decode_fast(w >> 8), xa.z, acc);
    acc = fmaf(e2m1_decode_fast(w >> 12), xa.w, acc);
    acc = fmaf(e2m1_decode_fast(w >> 16), xb.x, acc);
    acc = fmaf(e2m1_decode_fast(w >> 20), xb.y, acc);
    acc = fmaf(e2m1_decode_fast(w >> 24), xb.z, acc);
    acc = fmaf(e2m1_decode_fast(w >> 28), xb.w, acc);
}

__global__ void __launch_bounds__(256) mxfp4_gate_up_swiglu_v128_kernel(
    int hidden,
    int inter,
    int top_k,
    float swiglu_limit,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w13_nibble,
    const uint8_t* __restrict__ w13_scale,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    float* __restrict__ stage_inter
) {
    const int r_blk = static_cast<int>(blockIdx.x);
    const int pair_idx = static_cast<int>(blockIdx.y);
    const int tok = pair_idx / top_k;
    const int slot = pair_idx % top_k;
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = r_blk * 8 + wid;
    if (r >= inter) return;

    const int eid = expert_ids[static_cast<size_t>(tok) * top_k + slot];
    const float wt = expert_wts[static_cast<size_t>(tok) * top_k + slot];

    const size_t h_half = static_cast<size_t>(hidden >> 1);
    const size_t h_blk = static_cast<size_t>(hidden >> 5);
    const uint8_t* w1_nib = w13_nibble + static_cast<size_t>(eid) * 2u * inter * h_half;
    const uint8_t* w1_scl = w13_scale + static_cast<size_t>(eid) * 2u * inter * h_blk;
    const uint8_t* w3_nib = w1_nib + static_cast<size_t>(inter) * h_half;
    const uint8_t* w3_scl = w1_scl + static_cast<size_t>(inter) * h_blk;

    const float* x_row = x + static_cast<size_t>(tok) * hidden;
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_nib + static_cast<size_t>(r) * h_half);
    const uint4* w3_u4 = reinterpret_cast<const uint4*>(w3_nib + static_cast<size_t>(r) * h_half);
    const uint8_t* s1_r = w1_scl + static_cast<size_t>(r) * h_blk;
    const uint8_t* s3_r = w3_scl + static_cast<size_t>(r) * h_blk;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    const int n_blk = hidden >> 5;  // 32 nibbles = 1 uint4 = 1 scale block
    for (int blk = lane; blk < n_blk; blk += 32) {
        const float sc1 = ue8m0_decode(__ldg(&s1_r[blk]));
        const float sc3 = ue8m0_decode(__ldg(&s3_r[blk]));
        const uint4 q1 = __ldcs(&w1_u4[blk]);
        const uint4 q3 = __ldcs(&w3_u4[blk]);
        const float4* xp = reinterpret_cast<const float4*>(x_row + blk * 32);
        const float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
        const float4 x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        const float4 x4 = __ldg(&xp[4]), x5 = __ldg(&xp[5]);
        const float4 x6 = __ldg(&xp[6]), x7 = __ldg(&xp[7]);

        float bg = 0.0f;
        accum_u32_e2m1(q1.x, x0, x1, bg);
        accum_u32_e2m1(q1.y, x2, x3, bg);
        accum_u32_e2m1(q1.z, x4, x5, bg);
        accum_u32_e2m1(q1.w, x6, x7, bg);
        g_acc = fmaf(sc1, bg, g_acc);

        float bu = 0.0f;
        accum_u32_e2m1(q3.x, x0, x1, bu);
        accum_u32_e2m1(q3.y, x2, x3, bu);
        accum_u32_e2m1(q3.z, x4, x5, bu);
        accum_u32_e2m1(q3.w, x6, x7, bu);
        u_acc = fmaf(sc3, bu, u_acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
        u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
    }
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            u_acc = fminf(fmaxf(u_acc, -swiglu_limit), swiglu_limit);
            g_acc = fminf(g_acc, swiglu_limit);
        }
        const float silu_g = g_acc / (1.0f + __expf(-g_acc));
        stage_inter[static_cast<size_t>(pair_idx) * inter + r] = silu_g * u_acc * wt;
    }
}

__global__ void __launch_bounds__(256) mxfp4_down_reduce_v128_kernel(
    int hidden,
    int inter,
    int top_k,
    const uint8_t* __restrict__ w2_nibble,
    const uint8_t* __restrict__ w2_scale,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ stage_inter,
    float* __restrict__ out
) {
    const int r_blk = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = r_blk * 8 + wid;
    if (r >= hidden) return;

    const size_t i_half = static_cast<size_t>(inter >> 1);
    const size_t i_blk = static_cast<size_t>(inter >> 5);
    const int n_blk = inter >> 5;

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int pair_idx = tok * top_k + slot;
        const int eid = expert_ids[pair_idx];
        const float* h_vec = stage_inter + static_cast<size_t>(pair_idx) * inter;
        const uint4* w2_u4 = reinterpret_cast<const uint4*>(
            w2_nibble + (static_cast<size_t>(eid) * hidden + r) * i_half);
        const uint8_t* s2_r = w2_scale + (static_cast<size_t>(eid) * hidden + r) * i_blk;

        float acc = 0.0f;
        for (int blk = lane; blk < n_blk; blk += 32) {
            const float sc2 = ue8m0_decode(__ldg(&s2_r[blk]));
            const uint4 q2 = __ldcs(&w2_u4[blk]);
            const float4* hp = reinterpret_cast<const float4*>(h_vec + blk * 32);
            const float4 h0 = __ldg(&hp[0]), h1 = __ldg(&hp[1]);
            const float4 h2 = __ldg(&hp[2]), h3 = __ldg(&hp[3]);
            const float4 h4 = __ldg(&hp[4]), h5 = __ldg(&hp[5]);
            const float4 h6 = __ldg(&hp[6]), h7 = __ldg(&hp[7]);

            float b2 = 0.0f;
            accum_u32_e2m1(q2.x, h0, h1, b2);
            accum_u32_e2m1(q2.y, h2, h3, b2);
            accum_u32_e2m1(q2.z, h4, h5, b2);
            accum_u32_e2m1(q2.w, h6, h7, b2);
            acc = fmaf(sc2, b2, acc);
        }
        total += acc;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
    if (lane == 0) {
        out[static_cast<size_t>(tok) * hidden + r] = total;
    }
}

}  // namespace

extern "C" void mxfp4_eaq_moe_gemv_cuda_launch(
    int num_tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    float swiglu_limit,
    const float* x,
    const uint8_t* w13_nibble,
    const uint8_t* w13_scale,
    const uint8_t* w2_nibble,
    const uint8_t* w2_scale,
    const int32_t* expert_ids,
    const float* expert_wts,
    float* out,
    cudaStream_t stream
) {
    (void)n_experts;
    const int pairs = num_tokens * top_k;
    if (num_tokens <= 0 || hidden <= 0 || inter <= 0 || top_k <= 0) return;
    if (pairs > kMaxStageSlots || inter > kMaxStageInter) return;

    float* d_stage = nullptr;
    cudaGetSymbolAddress(reinterpret_cast<void**>(&d_stage), g_mxfp4_v128_inter);

    dim3 g1(static_cast<unsigned>((inter + 7) / 8), static_cast<unsigned>(pairs));
    mxfp4_gate_up_swiglu_v128_kernel<<<g1, 256, 0, stream>>>(
        hidden, inter, top_k, swiglu_limit, x, w13_nibble, w13_scale, expert_ids, expert_wts, d_stage
    );
    dim3 g2(static_cast<unsigned>((hidden + 7) / 8), static_cast<unsigned>(num_tokens));
    mxfp4_down_reduce_v128_kernel<<<g2, 256, 0, stream>>>(
        hidden, inter, top_k, w2_nibble, w2_scale, expert_ids, d_stage, out
    );
}
