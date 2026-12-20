#include <cuda_runtime.h>
#include <stdint.h>

// SM121 CPTC trellis / BW16 lattice codebook GEMV (`cptc_bw16_gemv`):
// - One block per (row chunk, token); each block stages its payload row windows into
//   dynamic shared memory once with fully coalesced byte loads, then decodes every
//   16-weight tile straight from shared memory.
// - CPTC paths (modes 0/1): 16-state trellis seeded per (row, tile) by geometry; two
//   integer multiplies per weight derive the codebook index `u ^ v`, one L1-cached
//   `__ldg` reads the 64-byte companded int8 codebook (the table spans two 32B sectors,
//   so divergent gathers replay at most twice), and the next state folds `u`, `v` with
//   pure XOR/shift. Per-tile seeds remove all cross-tile serial dependencies.
// - BW16 path (mode 2): RM(1,4) parity bit generated with an XOR/parity fold only --
//   zero codebook loads anywhere in the loop.
// - Accumulators stay in registers across the tile grid-stride loop; the four warp
//   partials exchange through a small shared-memory reduction array. No atomics, so
//   every replay produces bit-identical output. `__launch_bounds__(128)` plus a tight
//   register footprint keeps the kernel spill-free.

namespace {

constexpr int kBlockThreads = 128;
constexpr int kRowsPerBlock = 8;
constexpr int kWarpPartials = 4;

/* 64-entry symmetric companded (gamma = 1.5) int8 codebook: 64 bytes exactly. */
__device__ const int8_t kCptcLut64[64] = {
    -124, -118, -112, -107, -101,  -96,  -90,  -85,
     -80,  -75,  -70,  -65,  -60,  -56,  -51,  -47,
     -43,  -39,  -35,  -31,  -27,  -24,  -21,  -17,
     -14,  -12,   -9,   -7,   -5,   -3,   -1,    0,
       0,    1,    3,    5,    7,    9,   12,   14,
      17,   21,   24,   27,   31,   35,   39,   43,
      47,   51,   56,   60,   65,   70,   75,   80,
      85,   90,   96,  101,  107,  112,  118,  124
};

__device__ __forceinline__ float cptc_ue8m0(uint8_t u) {
    if (u == 0u) return 0x1.0p-127f;
    if (u >= 255u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ uint32_t cptc_load32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
        | (static_cast<uint32_t>(p[1]) << 8)
        | (static_cast<uint32_t>(p[2]) << 16)
        | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint32_t cptc_load24(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
        | (static_cast<uint32_t>(p[1]) << 8)
        | (static_cast<uint32_t>(p[2]) << 16);
}

__device__ __forceinline__ uint32_t cptc_parity4(uint32_t v) {
    v ^= v >> 2;
    v ^= v >> 1;
    return v & 1u;
}

__global__ void __launch_bounds__(kBlockThreads) cptc_bw16_gemv_kernel(
    int hidden,
    int rows,
    int mode,
    const float* __restrict__ x,
    const uint8_t* __restrict__ payload,
    const uint8_t* __restrict__ scales,
    float* __restrict__ out
) {
    const int tok = static_cast<int>(blockIdx.y);
    const int base = static_cast<int>(blockIdx.x) * kRowsPerBlock;
    const int tiles = hidden >> 4;
    const uint32_t s5 = static_cast<uint32_t>(hidden) * 5u / 16u;  /* widest (BW16) row stride */
    const bool wide = (mode == 0);
    const bool bw = (mode == 2);
    const uint32_t trellis_stride = wide ? 4u : 3u;
    /* Payload rows are packed at the mode's own stride, matching the CPU ABI:
       hidden/4 (CPTC 2.0 bpw), hidden*3/16 (CPTC 1.5 bpw), hidden*5/16 (BW16). */
    const uint32_t row_bytes = bw ? s5
        : (wide ? static_cast<uint32_t>(hidden) / 4u
                : static_cast<uint32_t>(hidden) * 3u / 16u);
    int nwin = rows - base;
    if (nwin > kRowsPerBlock) nwin = kRowsPerBlock;

    extern __shared__ uint8_t smem[];
    uint8_t* win = smem;
    const uint32_t part_off = (static_cast<uint32_t>(kRowsPerBlock) * s5 + 3u) & ~3u;
    float* part = reinterpret_cast<float*>(smem + part_off);

    const uint8_t* chunk = payload + static_cast<size_t>(base) * row_bytes;
    const size_t copy_bytes = static_cast<size_t>(nwin) * row_bytes;
    for (size_t i = threadIdx.x; i < copy_bytes; i += kBlockThreads) {
        win[i] = __ldg(&chunk[i]);
    }
    __syncthreads();

    const float* xrow = x + static_cast<size_t>(tok) * static_cast<size_t>(hidden);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    float acc[kRowsPerBlock];
#pragma unroll
    for (int li = 0; li < kRowsPerBlock; ++li) acc[li] = 0.0f;

    for (int tile = static_cast<int>(threadIdx.x); tile < tiles; tile += kBlockThreads) {
        const float* xv = xrow + static_cast<uint32_t>(tile) * 16u;
        float xr[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) xr[j] = __ldg(&xv[j]);

        for (int li = 0; li < nwin; ++li) {
            const int r = base + li;
            const uint8_t* wp = win + static_cast<uint32_t>(li) * row_bytes
                + static_cast<uint32_t>(tile) * (bw ? 5u : trellis_stride);
            if (bw) {
                const uint32_t word = cptc_load32(wp);
                const uint32_t m = wp[4] & 31u;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t q = (word >> (2u * static_cast<uint32_t>(j))) & 3u;
                    const uint32_t t = cptc_parity4(m & static_cast<uint32_t>(j)) ^ ((m >> 4) & 1u);
                    const float n = static_cast<float>((q << 1) | t) - 3.5f;
                    dot = __fmaf_rn(n, xr[j], dot);
                }
                const float sc = cptc_ue8m0(__ldg(&scales[static_cast<uint32_t>(r) * static_cast<uint32_t>(tiles) + static_cast<uint32_t>(tile)])) * 0.25f;
                acc[li] = __fmaf_rn(sc, dot, acc[li]);
            } else {
                const uint32_t word = wide ? cptc_load32(wp) : cptc_load24(wp);
                uint32_t s = (static_cast<uint32_t>(r) * 13u + static_cast<uint32_t>(tile) * 7u + 3u) & 15u;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int pair = j >> 1;
                    uint32_t b;
                    if (wide || (j & 1) == 0) {
                        const uint32_t off = wide ? static_cast<uint32_t>(j) * 2u : static_cast<uint32_t>(pair) * 3u;
                        b = (word >> off) & 3u;
                    } else {
                        b = (word >> (static_cast<uint32_t>(pair) * 3u + 2u)) & 1u;
                    }
                    const uint32_t u = (s * 45u) & 63u;   /* IMUL 1: state permutation */
                    const uint32_t v = (b * 53u) & 63u;  /* IMUL 2: branch spread     */
                    acc[li] = __fmaf_rn(static_cast<float>(__ldg(&kCptcLut64[(u ^ v) & 63u])), xr[j], acc[li]);
                    s = ((u >> 2) ^ (v << 1)) & 15u;
                }
            }
        }
    }

    float* warp_part = part + warp * kRowsPerBlock;
#pragma unroll
    for (int li = 0; li < kRowsPerBlock; ++li) {
        float v = acc[li];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) warp_part[li] = v;
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < nwin) {
        const int li = static_cast<int>(threadIdx.x);
        const int r = base + li;
        float total = part[li] + part[kRowsPerBlock + li]
            + part[2 * kRowsPerBlock + li] + part[3 * kRowsPerBlock + li];
        if (!bw) {
            total *= cptc_ue8m0(__ldg(&scales[r])) * (1.0f / 128.0f);
        }
        out[static_cast<size_t>(tok) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = total;
    }
}

}  // namespace

extern "C" void cptc_bw16_gemv_cuda_launch(
    int num_tokens,
    int hidden,
    int rows,
    int mode,
    const float* x,
    const uint8_t* payload,
    const uint8_t* scales,
    float* out,
    cudaStream_t stream
) {
    if (num_tokens <= 0 || rows <= 0 || hidden <= 0 || (hidden % 16) != 0) return;
    if (mode < 0 || mode > 2) return;

    const uint32_t s5 = static_cast<uint32_t>(hidden) * 5u / 16u;
    const unsigned smem = ((static_cast<uint32_t>(kRowsPerBlock) * s5 + 3u) & ~3u)
        + static_cast<unsigned>(kWarpPartials) * static_cast<unsigned>(kRowsPerBlock) * 4u;

    const dim3 grid(static_cast<unsigned>((rows + kRowsPerBlock - 1) / kRowsPerBlock), static_cast<unsigned>(num_tokens));
    cptc_bw16_gemv_kernel<<<grid, kBlockThreads, smem, stream>>>(
        hidden, rows, mode, x, payload, scales, out
    );
}
