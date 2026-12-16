#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Vectorized Native MXFP4 / EAQ Routed MoE SwiGLU Kernel (`mxfp4_eaq_moe_gemv`):
// Splits rows across CTAs (ROW_TILE=8 rows/block, 1 warp/row, 32 active lanes) and vectorizes
// E2M1 weights as uint32_t (8 weights/u32) across 2-stage decoupled Gate+Up->SwiGLU and Down GEMV.

namespace {

__device__ __forceinline__ float e2m1_decode(uint32_t nibble) {
    const uint32_t sign = (nibble >> 3) & 1u;
    const uint32_t mag = nibble & 7u;
    float v = 0.0f;
    switch (mag) {
        case 0u: v = 0.0f; break;
        case 1u: v = 0.5f; break;
        case 2u: v = 1.0f; break;
        case 3u: v = 1.5f; break;
        case 4u: v = 2.0f; break;
        case 5u: v = 3.0f; break;
        case 6u: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return sign ? -v : v;
}

__device__ __forceinline__ float ue8m0_decode(uint8_t u) {
    if (u == 0u) return 5.87747175e-39f;
    if (u == 255u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

static constexpr int kMaxStageSlots = 64;
static constexpr int kMaxStageInter = 4096;
__device__ float g_mxfp4_inter[kMaxStageSlots * kMaxStageInter];

__global__ void __launch_bounds__(256) mxfp4_gate_up_swiglu_kernel(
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
    const uint32_t* w1_u32 = reinterpret_cast<const uint32_t*>(w1_nib + static_cast<size_t>(r) * h_half);
    const uint32_t* w3_u32 = reinterpret_cast<const uint32_t*>(w3_nib + static_cast<size_t>(r) * h_half);
    const uint8_t* s1_r = w1_scl + static_cast<size_t>(r) * h_blk;
    const uint8_t* s3_r = w3_scl + static_cast<size_t>(r) * h_blk;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    const int n_u32 = hidden >> 3;  // 8 elements per u32 -> 4 u32s per 32-element block
    for (int idx = lane; idx < n_u32; idx += 32) {
        const int b = idx >> 2;
        const float sc1 = ue8m0_decode(s1_r[b]);
        const float sc3 = ue8m0_decode(s3_r[b]);
        const uint32_t p1 = __ldcs(&w1_u32[idx]);
        const uint32_t p3 = __ldcs(&w3_u32[idx]);
        const float4 xa = __ldg(reinterpret_cast<const float4*>(x_row + idx * 8));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(x_row + idx * 8 + 4));

        g_acc = fmaf(e2m1_decode(p1 & 0xFu) * sc1, xa.x, g_acc);
        g_acc = fmaf(e2m1_decode((p1 >> 4) & 0xFu) * sc1, xa.y, g_acc);
        g_acc = fmaf(e2m1_decode((p1 >> 8) & 0xFu) * sc1, xa.z, g_acc);
        g_acc = fmaf(e2m1_decode((p1 >> 12) & 0xFu) * sc1, xa.w, g_acc);
        g_acc = fmaf(e2m1_decode((p1 >> 16) & 0xFu) * sc1, xb.x, g_acc);
        g_acc = fmaf(e2m1_decode((p1 >> 20) & 0xFu) * sc1, xb.y, g_acc);
        g_acc = fmaf(e2m1_decode((p1 >> 24) & 0xFu) * sc1, xb.z, g_acc);
        g_acc = fmaf(e2m1_decode((p1 >> 28) & 0xFu) * sc1, xb.w, g_acc);

        u_acc = fmaf(e2m1_decode(p3 & 0xFu) * sc3, xa.x, u_acc);
        u_acc = fmaf(e2m1_decode((p3 >> 4) & 0xFu) * sc3, xa.y, u_acc);
        u_acc = fmaf(e2m1_decode((p3 >> 8) & 0xFu) * sc3, xa.z, u_acc);
        u_acc = fmaf(e2m1_decode((p3 >> 12) & 0xFu) * sc3, xa.w, u_acc);
        u_acc = fmaf(e2m1_decode((p3 >> 16) & 0xFu) * sc3, xb.x, u_acc);
        u_acc = fmaf(e2m1_decode((p3 >> 20) & 0xFu) * sc3, xb.y, u_acc);
        u_acc = fmaf(e2m1_decode((p3 >> 24) & 0xFu) * sc3, xb.z, u_acc);
        u_acc = fmaf(e2m1_decode((p3 >> 28) & 0xFu) * sc3, xb.w, u_acc);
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

__global__ void __launch_bounds__(256) mxfp4_down_reduce_kernel(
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
    const int n_u32 = inter >> 3;

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int pair_idx = tok * top_k + slot;
        const int eid = expert_ids[pair_idx];
        const float* h_vec = stage_inter + static_cast<size_t>(pair_idx) * inter;
        const uint32_t* w2_u32 = reinterpret_cast<const uint32_t*>(
            w2_nibble + (static_cast<size_t>(eid) * hidden + r) * i_half);
        const uint8_t* s2_r = w2_scale + (static_cast<size_t>(eid) * hidden + r) * i_blk;

        float acc = 0.0f;
        for (int idx = lane; idx < n_u32; idx += 32) {
            const int b = idx >> 2;
            const float sc2 = ue8m0_decode(s2_r[b]);
            const uint32_t p2 = __ldcs(&w2_u32[idx]);
            const float4 ha = __ldg(reinterpret_cast<const float4*>(h_vec + idx * 8));
            const float4 hb = __ldg(reinterpret_cast<const float4*>(h_vec + idx * 8 + 4));
            acc = fmaf(e2m1_decode(p2 & 0xFu) * sc2, ha.x, acc);
            acc = fmaf(e2m1_decode((p2 >> 4) & 0xFu) * sc2, ha.y, acc);
            acc = fmaf(e2m1_decode((p2 >> 8) & 0xFu) * sc2, ha.z, acc);
            acc = fmaf(e2m1_decode((p2 >> 12) & 0xFu) * sc2, ha.w, acc);
            acc = fmaf(e2m1_decode((p2 >> 16) & 0xFu) * sc2, hb.x, acc);
            acc = fmaf(e2m1_decode((p2 >> 20) & 0xFu) * sc2, hb.y, acc);
            acc = fmaf(e2m1_decode((p2 >> 24) & 0xFu) * sc2, hb.z, acc);
            acc = fmaf(e2m1_decode((p2 >> 28) & 0xFu) * sc2, hb.w, acc);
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
    cudaGetSymbolAddress(reinterpret_cast<void**>(&d_stage), g_mxfp4_inter);

    dim3 g1(static_cast<unsigned>((inter + 7) / 8), static_cast<unsigned>(pairs));
    mxfp4_gate_up_swiglu_kernel<<<g1, 256, 0, stream>>>(
        hidden, inter, top_k, swiglu_limit, x, w13_nibble, w13_scale, expert_ids, expert_wts, d_stage
    );
    dim3 g2(static_cast<unsigned>((hidden + 7) / 8), static_cast<unsigned>(num_tokens));
    mxfp4_down_reduce_kernel<<<g2, 256, 0, stream>>>(
        hidden, inter, top_k, w2_nibble, w2_scale, expert_ids, d_stage, out
    );
}
