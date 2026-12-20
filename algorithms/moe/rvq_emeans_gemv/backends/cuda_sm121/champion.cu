#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 8D Two-Stage Residual-VQ Decode GEMV Champion:
// - Both codebooks (stage-1 256x8 + stage-2 residual 32x8, fixed-point 1/127,
//   2304 bytes total) are staged into SMEM once per CTA/SM.
// - The 13-bit packed stage-1/stage-2 index stream (1.625 bpw) is unpacked with
//   coalesced 128-byte warp-word reads plus two warp shuffles per field: a lane
//   reading its 13-bit field combines the two covering 32-bit words fetched by
//   neighbouring lanes of the same 128B transaction.
// - Dequantized weights are never materialized: each lane folds the two SMEM
//   codebook rows straight into FMAs against __ldg'd float4 activations.
// - One CTA (4 warps) streams one output row, keeps per-token accumulators in
//   registers, and reduces once per token through a SMEM partial tile.

namespace {

constexpr int kGroup = 8;
constexpr int kMaxTokens = 8;
constexpr float kInvFixedPoint = 1.0f / 127.0f;

__device__ __forceinline__ float warp_reduce_sum(float acc) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

__global__ void __launch_bounds__(128, 8) rvq_emeans_gemv_kernel(
    int num_tokens,
    int num_rows,
    int hidden,
    const float* __restrict__ x,
    const int8_t* __restrict__ codebook1,
    const int8_t* __restrict__ codebook2,
    const float* __restrict__ row_scale,
    const uint8_t* __restrict__ packed_idx,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= num_rows) return;

    __shared__ int8_t s_cb1[256 * kGroup];
    __shared__ int8_t s_cb2[32 * kGroup];
    __shared__ float s_part[4][kMaxTokens];

    const int tid = static_cast<int>(threadIdx.x);
    {
        const uint32_t* w1 = reinterpret_cast<const uint32_t*>(codebook1);
        uint32_t* sw1 = reinterpret_cast<uint32_t*>(s_cb1);
        for (int i = tid; i < (256 * kGroup) / 4; i += 128) sw1[i] = __ldg(&w1[i]);
        if (tid < (32 * kGroup) / 4) {
            reinterpret_cast<uint32_t*>(s_cb2)[tid] =
                __ldg(&reinterpret_cast<const uint32_t*>(codebook2)[tid]);
        }
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groups = hidden / kGroup;
    const size_t row_bit0 = static_cast<size_t>(r) * static_cast<size_t>(groups) * 13u;
    const uint32_t words_n =
        (static_cast<uint32_t>(num_rows) * static_cast<uint32_t>(hidden) * 13u / 64u) >> 2u;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(packed_idx);

    float acc[kMaxTokens];
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) acc[t] = 0.0f;

    for (int chunk = wid; chunk * 32 < groups; chunk += 4) {
        const int j0 = chunk * 32;
        const size_t chunk_bit = row_bit0 + static_cast<size_t>(j0) * 13u;
        const uint32_t word_base = static_cast<uint32_t>(chunk_bit >> 5u);
        const uint32_t sh = static_cast<uint32_t>(chunk_bit & 31u);

        const uint32_t word_idx = word_base + static_cast<uint32_t>(lane);
        const uint32_t w0 = (word_idx < words_n) ? __ldg(&words[word_idx]) : 0u;

        const uint32_t kb = sh + 13u * static_cast<uint32_t>(lane);
        const int k = static_cast<int>(kb >> 5u);
        const uint32_t sft = kb & 31u;
        const uint32_t wa = __shfl_sync(0xFFFFFFFFu, w0, k);
        const uint32_t wb = __shfl_sync(0xFFFFFFFFu, w0, k + 1);
        const uint32_t f =
            static_cast<uint32_t>((((uint64_t)wb << 32) | (uint64_t)wa) >> sft) & 0x1FFFu;

        const int j = j0 + lane;
        if (j < groups) {
            const int i1 = (f >> 5) & 0xFF;
            const int i2 = f & 0x1F;
            const int8_t* g1 = &s_cb1[i1 * kGroup];
            const int8_t* g2 = &s_cb2[i2 * kGroup];
            const size_t koff = static_cast<size_t>(j) * kGroup;
#pragma unroll
            for (int t = 0; t < kMaxTokens; ++t) {
                if (t >= num_tokens) break;
                const float* xg = x + static_cast<size_t>(t) * hidden + koff;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xg));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xg) + 1);
                float a = acc[t];
                a = fmaf(((float)g1[0] + (float)g2[0]) * kInvFixedPoint, x0.x, a);
                a = fmaf(((float)g1[1] + (float)g2[1]) * kInvFixedPoint, x0.y, a);
                a = fmaf(((float)g1[2] + (float)g2[2]) * kInvFixedPoint, x0.z, a);
                a = fmaf(((float)g1[3] + (float)g2[3]) * kInvFixedPoint, x0.w, a);
                a = fmaf(((float)g1[4] + (float)g2[4]) * kInvFixedPoint, x1.x, a);
                a = fmaf(((float)g1[5] + (float)g2[5]) * kInvFixedPoint, x1.y, a);
                a = fmaf(((float)g1[6] + (float)g2[6]) * kInvFixedPoint, x1.z, a);
                a = fmaf(((float)g1[7] + (float)g2[7]) * kInvFixedPoint, x1.w, a);
                acc[t] = a;
            }
        }
    }

    for (int t = 0; t < num_tokens; ++t) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0) {
        for (int t = 0; t < num_tokens; ++t) s_part[wid][t] = acc[t];
    }
    __syncthreads();
    if (tid < num_tokens) {
        const float total = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
        out[static_cast<size_t>(tid) * num_rows + r] = row_scale[r] * total;
    }
}

}  // namespace

extern "C" void rvq_emeans_gemv_cuda_launch(
    int num_tokens,
    int num_rows,
    int hidden,
    const float* x,
    const int8_t* codebook1,
    const int8_t* codebook2,
    const float* row_scale,
    const uint8_t* packed_idx,
    float* out,
    cudaStream_t stream
) {
    if (num_tokens <= 0 || num_rows <= 0 || hidden <= 0) return;
    if (num_tokens > kMaxTokens) return;
    if ((hidden % 8) != 0) return;  // spec geometry: 8-weight RVQ groups
    // Word-aligned packed stream (spec shapes satisfy this by construction).
    if (((static_cast<long long>(num_rows) * hidden * 13 / 64) % 4) != 0) return;

    rvq_emeans_gemv_kernel<<<static_cast<unsigned>(num_rows), 128, 0, stream>>>(
        num_tokens, num_rows, hidden, x, codebook1, codebook2, row_scale, packed_idx, out
    );
}
