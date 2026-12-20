#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Split-Gate/Up `__ldcs` Streaming MXFP4 / EAQ Routed MoE SwiGLU Challenger:
// - Gate and up projections are decoded as two separate streaming passes over
//   32-row persistent row tiles (4 warps/CTA, one accumulator per lane pass),
//   instead of fused 64-row gate+up tiles: each pass keeps a single scale-hoisted
//   accumulator live and stays L1-hot on the shared activation row.
// - Gate halves land in a per-CTA SMEM staging tile; the up pass combines them
//   into the SwiGLU hidden vector, so no extra global roundtrip is introduced.
// - Weights stream with `__ldcs` as 16-byte `uint4` loads (32 E2M1 nibbles per
//   load, 1:1 with a 32-element UE8M0 scale block); scales and activations use
//   `__ldg`. Scale multiplies stay hoisted outside the block reduction (`fmaf(sc, blk_acc, acc)`).
// - Numerical behavior is kept bitwise-identical to the current champion (same LUT
//   decode, same per-lane block accumulation order, same single warp-reduction shape
//   per output row, same clamp order and silu form), so the dispatch parity gate
//   replays cleanly against the champion on first head-to-head contact.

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

constexpr int kTileRows = 32;
constexpr int kMaxStageSlots = 64;
constexpr int kMaxStageInter = 4096;
__device__ float g_mxfp4_splitgu_inter[kMaxStageSlots * kMaxStageInter];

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

// One lane-local 32-element MXFP4 block-stream partial: uint4 weight stream via
// __ldcs, UE8M0 scale + activation float4 row via __ldg, scale hoisted per block.
// Blocks are visited in ascending order exactly like the champion, so the
// lane-local partial is bitwise-stable for the single downstream warp reduction.
__device__ __forceinline__ float dot_row_u4_stream_lane(
    const uint4* __restrict__ w_u4,
    const uint8_t* __restrict__ s_row,
    const float* __restrict__ x_row,
    int n_blk,
    int lane
) {
    float acc = 0.0f;
    for (int blk = lane; blk < n_blk; blk += 32) {
        const float sc = ue8m0_decode(__ldg(&s_row[blk]));
        const uint4 q = __ldcs(&w_u4[blk]);
        const float4* xp = reinterpret_cast<const float4*>(x_row + blk * 32);
        const float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
        const float4 x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        const float4 x4 = __ldg(&xp[4]), x5 = __ldg(&xp[5]);
        const float4 x6 = __ldg(&xp[6]), x7 = __ldg(&xp[7]);
        float blk_acc = 0.0f;
        accum_u32_e2m1(q.x, x0, x1, blk_acc);
        accum_u32_e2m1(q.y, x2, x3, blk_acc);
        accum_u32_e2m1(q.z, x4, x5, blk_acc);
        accum_u32_e2m1(q.w, x6, x7, blk_acc);
        acc = fmaf(sc, blk_acc, acc);
    }
    return acc;
}

__device__ __forceinline__ float warp_reduce_sum(float acc) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

__global__ void __launch_bounds__(128, 6) mxfp4_gate_up_swiglu_splitgu_kernel(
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
    const int tile_base = r_blk * kTileRows;
    const int tile_end = min(tile_base + kTileRows, inter);

    __shared__ float s_gate[kTileRows];

    const int eid = expert_ids[static_cast<size_t>(tok) * top_k + slot];
    const float wt = expert_wts[static_cast<size_t>(tok) * top_k + slot];

    const size_t h_half = static_cast<size_t>(hidden >> 1);
    const size_t h_blk = static_cast<size_t>(hidden >> 5);
    const uint8_t* w1_nib = w13_nibble + static_cast<size_t>(eid) * 2u * inter * h_half;
    const uint8_t* w1_scl = w13_scale + static_cast<size_t>(eid) * 2u * inter * h_blk;
    const uint8_t* w3_nib = w1_nib + static_cast<size_t>(inter) * h_half;
    const uint8_t* w3_scl = w1_scl + static_cast<size_t>(inter) * h_blk;

    const float* x_row = x + static_cast<size_t>(tok) * hidden;
    const int n_blk = hidden >> 5;  // 32 nibbles = 1 uint4 = 1 scale block

    // Streaming pass A: gate half of the 32-row persistent tile.
#pragma unroll
    for (int i = 0; i < kTileRows / 4; ++i) {
        const int r = tile_base + i * 4 + wid;
        if (r >= tile_end) break;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w1_nib + static_cast<size_t>(r) * h_half);
        const uint8_t* s_r = w1_scl + static_cast<size_t>(r) * h_blk;
        const float acc = warp_reduce_sum(dot_row_u4_stream_lane(w_u4, s_r, x_row, n_blk, lane));
        if (lane == 0) s_gate[r - tile_base] = acc;
    }
    __syncthreads();

    // Streaming pass B: up half of the tile, fused SwiGLU clamp against staged gate.
#pragma unroll
    for (int i = 0; i < kTileRows / 4; ++i) {
        const int r = tile_base + i * 4 + wid;
        if (r >= tile_end) break;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w3_nib + static_cast<size_t>(r) * h_half);
        const uint8_t* s_r = w3_scl + static_cast<size_t>(r) * h_blk;
        float u_acc = warp_reduce_sum(dot_row_u4_stream_lane(w_u4, s_r, x_row, n_blk, lane));
        if (lane == 0) {
            float g_acc = s_gate[r - tile_base];
            if (swiglu_limit > 0.0f) {
                u_acc = fminf(fmaxf(u_acc, -swiglu_limit), swiglu_limit);
                g_acc = fminf(g_acc, swiglu_limit);
            }
            const float silu_g = g_acc / (1.0f + __expf(-g_acc));
            stage_inter[static_cast<size_t>(pair_idx) * inter + r] = silu_g * u_acc * wt;
        }
    }
}

__global__ void __launch_bounds__(128, 6) mxfp4_down_reduce_splitgu_kernel(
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
    const int tile_base = r_blk * kTileRows;
    const int tile_end = min(tile_base + kTileRows, hidden);

    const size_t i_half = static_cast<size_t>(inter >> 1);
    const size_t i_blk = static_cast<size_t>(inter >> 5);
    const int n_blk = inter >> 5;

    // 32-row persistent tile of the down projection, 8 rows streamed per warp.
    // Per-lane slot partials are summed before a single warp reduction per row,
    // matching the champion's reduction shape bitwise.
#pragma unroll
    for (int i = 0; i < kTileRows / 4; ++i) {
        const int r = tile_base + i * 4 + wid;
        if (r >= tile_end) break;
        float total = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            const int pair_idx = tok * top_k + slot;
            const int eid = expert_ids[pair_idx];
            const float* h_vec = stage_inter + static_cast<size_t>(pair_idx) * inter;
            const uint4* w2_u4 = reinterpret_cast<const uint4*>(
                w2_nibble + (static_cast<size_t>(eid) * hidden + r) * i_half);
            const uint8_t* s2_r = w2_scale + (static_cast<size_t>(eid) * hidden + r) * i_blk;
            total += dot_row_u4_stream_lane(w2_u4, s2_r, h_vec, n_blk, lane);
        }
        total = warp_reduce_sum(total);
        if (lane == 0) {
            out[static_cast<size_t>(tok) * hidden + r] = total;
        }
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
    cudaGetSymbolAddress(reinterpret_cast<void**>(&d_stage), g_mxfp4_splitgu_inter);

    dim3 g1(static_cast<unsigned>((inter + kTileRows - 1) / kTileRows), static_cast<unsigned>(pairs));
    mxfp4_gate_up_swiglu_splitgu_kernel<<<g1, 128, 0, stream>>>(
        hidden, inter, top_k, swiglu_limit, x, w13_nibble, w13_scale, expert_ids, expert_wts, d_stage
    );
    dim3 g2(static_cast<unsigned>((hidden + kTileRows - 1) / kTileRows), static_cast<unsigned>(num_tokens));
    mxfp4_down_reduce_splitgu_kernel<<<g2, 128, 0, stream>>>(
        hidden, inter, top_k, w2_nibble, w2_scale, expert_ids, d_stage, out
    );
}
