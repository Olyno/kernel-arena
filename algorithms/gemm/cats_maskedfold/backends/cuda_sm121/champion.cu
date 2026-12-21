#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121a CATS+MaskedFold gated SwiGLU MLP challenger with TEAL gate-first thresholding:
// - Phase 1 always streams every W_gate row; one warp per neuron row, uint4-aligned
//   16-byte INT8 weights, float4-aligned activations, warp-shuffle reduction. The per
//   (token, fold-tile) max gate magnitude is kept with atomicMax over non-negative
//   bit patterns: max is order-independent, so replays stay bitwise deterministic.
// - Phase 2 loads a W_up row only when its tile is open (max |g_j| > gate_thr); the
//   closed tile's whole W_up row chunk never leaves DRAM.
// - Phase 3 walks each output row in fold-tile chunks: a closed chunk adds the single
//   folded static-mean bias float and skips its INT8 weight bytes; an open chunk runs
//   the per-neuron scaled dot against the staged SwiGLU activation. Output totals are
//   accumulated in fixed tile order and written by lane 0 -- no atomics on outputs.
// Geometry (hidden, inter, fold_tile) and the threshold parameterize everything; the
// skip logic never inspects weight bits, so NVFP4 / sub-4-bit trellis payloads stack
// behind the same (row, scale) reads. Zero PTX spills, no model-name branches.

namespace {

constexpr int kMaxStageTokens = 16;
constexpr int kMaxStageInter = 16384;
constexpr int kMaxTilesPerToken = 2048;
__device__ float g_cmf_stage[kMaxStageTokens * kMaxStageInter];
__device__ float g_cmf_tile_absmax[kMaxStageTokens * kMaxTilesPerToken];

__device__ __forceinline__ void cmf_accum_i8x16(
    uint4 q, float4 a, float4 b, float4 c, float4 d, float& acc
) {
    const uint32_t u0 = q.x, u1 = q.y, u2 = q.z, u3 = q.w;
    acc += static_cast<float>(static_cast<int8_t>(u0)) * a.x;
    acc += static_cast<float>(static_cast<int8_t>(u0 >> 8)) * a.y;
    acc += static_cast<float>(static_cast<int8_t>(u0 >> 16)) * a.z;
    acc += static_cast<float>(static_cast<int8_t>(u0 >> 24)) * a.w;
    acc += static_cast<float>(static_cast<int8_t>(u1)) * b.x;
    acc += static_cast<float>(static_cast<int8_t>(u1 >> 8)) * b.y;
    acc += static_cast<float>(static_cast<int8_t>(u1 >> 16)) * b.z;
    acc += static_cast<float>(static_cast<int8_t>(u1 >> 24)) * b.w;
    acc += static_cast<float>(static_cast<int8_t>(u2)) * c.x;
    acc += static_cast<float>(static_cast<int8_t>(u2 >> 8)) * c.y;
    acc += static_cast<float>(static_cast<int8_t>(u2 >> 16)) * c.z;
    acc += static_cast<float>(static_cast<int8_t>(u2 >> 24)) * c.w;
    acc += static_cast<float>(static_cast<int8_t>(u3)) * d.x;
    acc += static_cast<float>(static_cast<int8_t>(u3 >> 8)) * d.y;
    acc += static_cast<float>(static_cast<int8_t>(u3 >> 16)) * d.z;
    acc += static_cast<float>(static_cast<int8_t>(u3 >> 24)) * d.w;
}

__device__ __forceinline__ float cmf_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ int cmf_tile_span(int inter, int fold_tile, int tile) {
    const int rest = inter - tile * fold_tile;
    return rest < fold_tile ? rest : fold_tile;
}

// Phase 1: g_j = s_gate[j] * dot(q_gate_j, x); stage it and grow the tile gate magnitude.
__global__ void __launch_bounds__(256) cmf_gate_kernel(
    int hidden,
    int inter,
    int fold_tile,
    int n_tiles,
    const float* __restrict__ x,
    const int8_t* __restrict__ w_gate,
    const float* __restrict__ s_gate,
    float* __restrict__ stage,
    float* __restrict__ tile_absmax
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int j = static_cast<int>(blockIdx.x) * 8 + wid;
    const int tok = static_cast<int>(blockIdx.y);
    if (j >= inter) return;

    const size_t row = static_cast<size_t>(j) * hidden;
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
        cmf_accum_i8x16(q, a, bb, c, d, acc);
    }
    acc = cmf_warp_sum(acc);
    if (lane == 0) {
        const float g = acc * __ldg(&s_gate[j]);
        stage[static_cast<size_t>(tok) * inter + j] = g;
        const size_t tile_idx = static_cast<size_t>(tok) * n_tiles + j / fold_tile;
        atomicMax(reinterpret_cast<unsigned*>(tile_absmax + tile_idx),
                  __float_as_uint(fabsf(g)));
    }
}

// Phase 2: open tiles only -- h_j = silu(g_j) * (dot(q_up_j, x) * s_up[j]).
__global__ void __launch_bounds__(256) cmf_up_swiglu_kernel(
    int hidden,
    int inter,
    int fold_tile,
    int n_tiles,
    float gate_thr,
    const float* __restrict__ x,
    const int8_t* __restrict__ w_up,
    const float* __restrict__ s_up,
    float* __restrict__ stage,
    const float* __restrict__ tile_absmax
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int j = static_cast<int>(blockIdx.x) * 8 + wid;
    const int tok = static_cast<int>(blockIdx.y);
    if (j >= inter) return;
    const size_t tile_idx = static_cast<size_t>(tok) * n_tiles + j / fold_tile;
    if (tile_absmax[tile_idx] <= gate_thr) return;  // closed tile: its W_up rows stay in DRAM

    const size_t row = static_cast<size_t>(j) * hidden;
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
        cmf_accum_i8x16(q, a, bb, c, d, acc);
    }
    acc = cmf_warp_sum(acc);
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(tok) * inter + j;  // touched by this thread only
        const float g = stage[idx];
        const float u = acc * __ldg(&s_up[j]);
        stage[idx] = (g / (1.0f + expf(-g))) * u;
    }
}

// Phase 3: out[t][h] = sum over tiles: closed -> folded static-mean bias float;
// open -> scaled dot of the W_down chunk against the staged SwiGLU activations.
__global__ void __launch_bounds__(256) cmf_down_fold_kernel(
    int hidden,
    int inter,
    int fold_tile,
    int n_tiles,
    float gate_thr,
    const int8_t* __restrict__ w_down,
    const float* __restrict__ s_down,
    const float* __restrict__ static_bias,
    const float* __restrict__ stage,
    float* __restrict__ out,
    const float* __restrict__ tile_absmax
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int h = static_cast<int>(blockIdx.x) * 8 + wid;
    const int tok = static_cast<int>(blockIdx.y);
    if (h >= hidden) return;

    const int8_t* w_row = w_down + static_cast<size_t>(h) * inter;
    const float* h_row = stage + static_cast<size_t>(tok) * inter;
    float total = 0.0f;
    for (int T = 0; T < n_tiles; ++T) {
        const size_t tile_idx = static_cast<size_t>(tok) * n_tiles + T;
        if (tile_absmax[tile_idx] <= gate_thr) {
            total += __ldg(&static_bias[static_cast<size_t>(T) * hidden + h]);
            continue;  // closed chunk: its INT8 bytes stay in DRAM
        }
        const int base = T * fold_tile;
        const int len = cmf_tile_span(inter, fold_tile, T);
        float acc = 0.0f;
        for (int i = lane; i < len; i += 32) {
            const int j = base + i;
            acc += (__ldg(&s_down[j]) * static_cast<float>(w_row[j])) * __ldg(&h_row[j]);
        }
        total += cmf_warp_sum(acc);
    }
    if (lane == 0) out[static_cast<size_t>(tok) * hidden + h] = total;
}

}  // namespace

extern "C" void cats_maskedfold_cuda_launch(
    int tokens,
    int hidden,
    int inter,
    int fold_tile,
    float gate_thr,
    const float* x,
    const int8_t* w_gate,
    const float* s_gate,
    const int8_t* w_up,
    const float* s_up,
    const int8_t* w_down,
    const float* s_down,
    const float* static_bias,
    float* out,
    cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || fold_tile <= 0) return;
    if (tokens > kMaxStageTokens || inter > kMaxStageInter) return;
    const int n_tiles = (inter + fold_tile - 1) / fold_tile;
    if (n_tiles > kMaxTilesPerToken) return;
    if ((hidden & 15) != 0) return;  // uint4 int8 rows and float4-aligned activations

    float* d_stage = nullptr;
    float* d_absmax = nullptr;
    cudaGetSymbolAddress(reinterpret_cast<void**>(&d_stage), g_cmf_stage);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&d_absmax), g_cmf_tile_absmax);
    cudaMemsetAsync(d_absmax, 0, static_cast<size_t>(tokens) * n_tiles * sizeof(float), stream);

    dim3 grid_rows(static_cast<unsigned>((inter + 7) / 8), static_cast<unsigned>(tokens));
    cmf_gate_kernel<<<grid_rows, 256, 0, stream>>>(
        hidden, inter, fold_tile, n_tiles, x, w_gate, s_gate, d_stage, d_absmax
    );
    cmf_up_swiglu_kernel<<<grid_rows, 256, 0, stream>>>(
        hidden, inter, fold_tile, n_tiles, gate_thr, x, w_up, s_up, d_stage, d_absmax
    );
    dim3 grid_down(static_cast<unsigned>((hidden + 7) / 8), static_cast<unsigned>(tokens));
    cmf_down_fold_kernel<<<grid_down, 256, 0, stream>>>(
        hidden, inter, fold_tile, n_tiles, gate_thr, w_down, s_down, static_bias,
        d_stage, out, d_absmax
    );
}
