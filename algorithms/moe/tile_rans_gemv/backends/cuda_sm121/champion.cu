/*
 * Tile-rANS MoE GEMV — SM121 (sm_121a) warp-parallel champion.
 *
 * One block per weight row (128 threads = 4 warps); the row's K/128 tiles are
 * dealt round-robin to the warps. Inside a tile each lane decodes its own rANS
 * substream (state in registers, 4 symbols, columns base+{0,32,64,96}+lane so
 * every decode step reads 32 consecutive x values), the four columns of one
 * renorm plane are read as 64 B of consecutive uint16, and the initial uint32
 * states are one 128B coalesced warp read. Tile blocks are 128B-aligned,
 * 384 B (96 words): 32 uint32 states then three uint16 renorm planes plus one
 * reserved plane. tile_offsets[tile] is reduced modulo the stream capacity so
 * any caller-provided offset decodes in bounds; valid encoders store aligned
 * in-range offsets and the reduction is the identity for them.
 *
 * Symbol lookup is a bounded linear scan over the shared CDF, bitwise-identical
 * to the CPU oracle for any table, so no slot-indexed LUT is needed. Row
 * reduction is a fixed butterfly + shared-memory tree (no global atomics), so
 * every replay is bitwise deterministic and passes the dispatch parity gate.
 */
#include <cuda_runtime.h>
#include <stdint.h>

#define TILE_WORDS 96u
#define RANS_PRECISION_BITS 12u
#define RANS_SCALE (1u << RANS_PRECISION_BITS)
#define RANS_RENORM_BITS 16u
#define RANS_RENORM_LO (1u << RANS_RENORM_BITS)
#define WARPS_PER_BLOCK 4
#define LANES 32

__global__ void __launch_bounds__(WARPS_PER_BLOCK * LANES)
tile_rans_gemv_kernel(
    int N,
    int K,
    const float *__restrict__ x,
    const uint32_t *__restrict__ stream_words,
    const uint32_t *__restrict__ tile_offsets,
    const uint32_t *__restrict__ cdf,
    const float *__restrict__ lut,
    const float *__restrict__ row_scale,
    float *__restrict__ out
)
{
    __shared__ uint16_t scdf[17];
    __shared__ float warp_sums[WARPS_PER_BLOCK];

    if (threadIdx.x < 17) {
        scdf[threadIdx.x] = (uint16_t)cdf[threadIdx.x];
    }
    __syncthreads();

    const int row = blockIdx.x;
    if (row >= N) {
        return;
    }
    const uint32_t tpr = (uint32_t)K >> 7;
    const uint32_t ntiles = (uint32_t)N * tpr;
    const uint32_t offset_wrap = (ntiles - 1u) * TILE_WORDS + 1u;

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);

    float acc = 0.0f; /* lane 0 keeps the running row sum */
    for (uint32_t t = (uint32_t)warp; t < tpr; t += WARPS_PER_BLOCK) {
        const uint32_t tile = (uint32_t)row * tpr + t;
        const uint32_t base = tile_offsets[tile] % offset_wrap;
        uint32_t state = stream_words[base + lane];
        const uint16_t *renorm = (const uint16_t *)(stream_words + base + 32u);
        const uint32_t col0 = t << 7;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned slot = state & (RANS_SCALE - 1u);
            int s = 0;
            while (s < 15 && slot >= (unsigned)scdf[s + 1]) {
                ++s;
            }
            const uint32_t freq = (uint32_t)((int)scdf[s + 1] - (int)scdf[s]);
            uint32_t next = freq * (state >> RANS_PRECISION_BITS) + (uint32_t)((int)slot - (int)scdf[s]);
            if (j < 3 && next < RANS_RENORM_LO) {
                next = (next << RANS_RENORM_BITS) | (unsigned)renorm[((uint32_t)j << 5) + lane];
            }
            state = next;
            dot += lut[s] * x[col0 + ((uint32_t)j << 5) + lane];
        }
#pragma unroll
        for (int off = LANES >> 1; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (lane == 0) {
            acc += dot;
        }
    }

    if (lane == 0) {
        warp_sums[warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = warp_sums[0];
#pragma unroll
        for (int w = 1; w < WARPS_PER_BLOCK; ++w) {
            total += warp_sums[w];
        }
        out[row] = total * row_scale[row];
    }
}

extern "C" void tile_rans_gemv_cuda_launch(
    int N,
    int K,
    const float *x,
    const uint32_t *stream_words,
    const uint32_t *tile_offsets,
    const uint32_t *cdf,
    const float *lut,
    const float *row_scale,
    float *out,
    cudaStream_t stream
)
{
    if (N <= 0 || K < 128 || (K & 127) != 0) {
        return;
    }
    tile_rans_gemv_kernel<<<N, WARPS_PER_BLOCK * LANES, 0, stream>>>(
        N, K, x, stream_words, tile_offsets, cdf, lut, row_scale, out
    );
}
