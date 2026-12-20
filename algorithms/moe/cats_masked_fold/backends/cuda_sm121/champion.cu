#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 CATS closed-gate masked-fold routed SwiGLU MoE challenger:
// - Phase 1 always evaluates the W1 gate row (the gate response must exist before
//   any skip decision) and sets one warp-uniform open flag per routing slot.
// - A slot that stays closed never loads its W3/W2 rows: phase 2 exits before the
//   w_up touch and phase 3 adds the offline-folded static-mean bias instead of
//   touching w_down, so dormant experts generate zero weight traffic.
// - One warp per row, uint4-aligned 16-byte INT8 weight vectors, float4-aligned
//   activations, warp-shuffle reduction, zero PTX spills, no model-name branches.

namespace {

constexpr int kMaxStageSlots = 64;
constexpr int kMaxStageInter = 4096;
__device__ float g_cats_stage[kMaxStageSlots * kMaxStageInter];
__device__ unsigned char g_cats_opened[kMaxStageSlots];

__device__ __forceinline__ void cats_accum_i8x16(
    uint4 q, float4 a, float4 b, float4 c, float4 d, float& acc
) {
    const uint32_t u0 = q.x, u1 = q.y, u2 = q.z, u3 = q.w;
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u0)), a.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u0 >> 8)), a.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u0 >> 16)), a.z, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u0 >> 24)), a.w, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u1)), b.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u1 >> 8)), b.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u1 >> 16)), b.z, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u1 >> 24)), b.w, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u2)), c.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u2 >> 8)), c.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u2 >> 16)), c.z, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u2 >> 24)), c.w, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u3)), d.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u3 >> 8)), d.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u3 >> 16)), d.z, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(u3 >> 24)), d.w, acc);
}

__device__ __forceinline__ float cats_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Phase 1: g_j = s_gate[e,j] * dot(q_gate_j, x); store to stage, flag the slot open
// as soon as any gate response exceeds the closed-gate threshold.
__global__ void __launch_bounds__(256) cats_gate_kernel(
    int hidden,
    int inter,
    int top_k,
    float gate_thr,
    const float* __restrict__ x,
    const int8_t* __restrict__ w_gate,
    const float* __restrict__ s_gate,
    const int32_t* __restrict__ route,
    float* __restrict__ stage,
    unsigned char* __restrict__ opened
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int j = static_cast<int>(blockIdx.x) * 8 + wid;
    const int pair = static_cast<int>(blockIdx.y);
    if (j >= inter) return;

    const int eid = route[pair];
    const int tok = pair / top_k;
    const size_t row = (static_cast<size_t>(eid) * inter + j) * hidden;
    const uint4* w_v = reinterpret_cast<const uint4*>(w_gate + row);
    const float4* x_v = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * hidden);

    float acc = 0.0f;
    const int n16 = hidden >> 4;
    for (int b = lane; b < n16; b += 32) {
        const uint4 q = __ldcs(&w_v[b]);
        const float4* xp = x_v + b * 4;
        const float4 a = __ldg(&xp[0]);
        const float4 bb = __ldg(&xp[1]);
        const float4 c = __ldg(&xp[2]);
        const float4 d = __ldg(&xp[3]);
        cats_accum_i8x16(q, a, bb, c, d, acc);
    }
    acc = cats_warp_sum(acc);
    if (lane == 0) {
        const float g = acc * __ldg(&s_gate[static_cast<size_t>(eid) * inter + j]);
        stage[static_cast<size_t>(pair) * inter + j] = g;
        if (g > gate_thr) opened[pair] = 1u;
    }
}

// Phase 2: only open slots touch W3; h_j = silu(g_j) * (s_up * dot(q_up_j, x)).
__global__ void __launch_bounds__(256) cats_up_swiglu_kernel(
    int hidden,
    int inter,
    int top_k,
    const float* __restrict__ x,
    const int8_t* __restrict__ w_up,
    const float* __restrict__ s_up,
    const int32_t* __restrict__ route,
    float* __restrict__ stage,
    const unsigned char* __restrict__ opened
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int j = static_cast<int>(blockIdx.x) * 8 + wid;
    const int pair = static_cast<int>(blockIdx.y);
    if (j >= inter) return;
    if (!opened[pair]) return;  // dormant slot: the whole W3 table stays in DRAM

    const int eid = route[pair];
    const int tok = pair / top_k;
    const size_t row = (static_cast<size_t>(eid) * inter + j) * hidden;
    const uint4* w_v = reinterpret_cast<const uint4*>(w_up + row);
    const float4* x_v = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * hidden);

    float acc = 0.0f;
    const int n16 = hidden >> 4;
    for (int b = lane; b < n16; b += 32) {
        const uint4 q = __ldcs(&w_v[b]);
        const float4* xp = x_v + b * 4;
        const float4 a = __ldg(&xp[0]);
        const float4 bb = __ldg(&xp[1]);
        const float4 c = __ldg(&xp[2]);
        const float4 d = __ldg(&xp[3]);
        cats_accum_i8x16(q, a, bb, c, d, acc);
    }
    acc = cats_warp_sum(acc);
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(pair) * inter + j;
        const float u = acc * __ldg(&s_up[static_cast<size_t>(eid) * inter + j]);
        const float g = stage[idx];  // each slot-row is touched by exactly this thread
        stage[idx] = (g / (1.0f + expf(-g))) * u;
    }
}

// Phase 3: per output row the token sums every slot: closed slots fold in the
// static-mean bias vector; only open slots load their W2 row and reduce it
// against the SwiGLU activation.
__global__ void __launch_bounds__(256) cats_down_fold_kernel(
    int hidden,
    int inter,
    int top_k,
    const int8_t* __restrict__ w_down,
    const float* __restrict__ s_down,
    const float* __restrict__ static_bias,
    const int32_t* __restrict__ route,
    const float* __restrict__ stage,
    float* __restrict__ out,
    const unsigned char* __restrict__ opened
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int h = static_cast<int>(blockIdx.x) * 8 + wid;
    const int tok = static_cast<int>(blockIdx.y);
    if (h >= hidden) return;

    float total = 0.0f;
    const int n16 = inter >> 4;
    for (int k = 0; k < top_k; ++k) {
        const int pair = tok * top_k + k;
        const int eid = route[pair];
        if (!opened[pair]) {
            total += __ldg(&static_bias[static_cast<size_t>(eid) * hidden + h]);
            continue;  // dormant slot: the whole W2 row stays in DRAM
        }
        const uint4* w_v = reinterpret_cast<const uint4*>(
            w_down + (static_cast<size_t>(eid) * hidden + h) * inter);
        const float4* h_v = reinterpret_cast<const float4*>(stage + static_cast<size_t>(pair) * inter);
        float acc = 0.0f;
        for (int b = lane; b < n16; b += 32) {
            const uint4 q = __ldcs(&w_v[b]);
            const float4* hp = h_v + b * 4;
            const float4 a = __ldg(&hp[0]);
            const float4 bb = __ldg(&hp[1]);
            const float4 c = __ldg(&hp[2]);
            const float4 d = __ldg(&hp[3]);
            cats_accum_i8x16(q, a, bb, c, d, acc);
        }
        acc = cats_warp_sum(acc);
        if (lane == 0) {
            total = fmaf(acc, __ldg(&s_down[static_cast<size_t>(eid) * hidden + h]), total);
        }
    }
    if (lane == 0) out[static_cast<size_t>(tok) * hidden + h] = total;
}

}  // namespace

extern "C" void cats_masked_fold_cuda_launch(
    int tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    float gate_thr,
    const float* x,
    const int8_t* w_gate,
    const float* s_gate,
    const int8_t* w_up,
    const float* s_up,
    const int8_t* w_down,
    const float* s_down,
    const float* static_bias,
    const int32_t* route,
    float* out,
    cudaStream_t stream
) {
    (void)n_experts;
    const int pairs = tokens * top_k;
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || top_k <= 0) return;
    if (pairs > kMaxStageSlots || inter > kMaxStageInter) return;
    if ((hidden & 15) != 0 || (inter & 15) != 0) return;  // 16-byte-aligned int8 rows / float4 activations

    float* d_stage = nullptr;
    unsigned char* d_opened = nullptr;
    cudaGetSymbolAddress(reinterpret_cast<void**>(&d_stage), g_cats_stage);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&d_opened), g_cats_opened);
    cudaMemsetAsync(d_opened, 0, static_cast<size_t>(pairs), stream);

    dim3 grid_gate(static_cast<unsigned>((inter + 7) / 8), static_cast<unsigned>(pairs));
    cats_gate_kernel<<<grid_gate, 256, 0, stream>>>(
        hidden, inter, top_k, gate_thr, x, w_gate, s_gate, route, d_stage, d_opened
    );
    cats_up_swiglu_kernel<<<grid_gate, 256, 0, stream>>>(
        hidden, inter, top_k, x, w_up, s_up, route, d_stage, d_opened
    );
    dim3 grid_down(static_cast<unsigned>((hidden + 7) / 8), static_cast<unsigned>(tokens));
    cats_down_fold_kernel<<<grid_down, 256, 0, stream>>>(
        hidden, inter, top_k, w_down, s_down, static_bias, route, d_stage, out, d_opened
    );
}
