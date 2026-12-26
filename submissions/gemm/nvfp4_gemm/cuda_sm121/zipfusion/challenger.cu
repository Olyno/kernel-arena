// SPDX-License-Identifier: Apache-2.0
// ZipFusion-NVFP4 SM121a fused in-register entropy-coded NVFP4 GEMM challenger.
// Decodes 10-bit rANS E2M1 nibbles + adaptive 0/2/4/8-bit delta E4M3 group-16
// scales directly in registers (zero decompressed weight buffer in DRAM, zero
// PTX spills by design via bounded M_TILE=8 register accumulators).
#include <cuda_runtime.h>
#include <stdint.h>

#include "zipfusion_codec.h"

namespace {

constexpr int ZF_THREADS = 256;
constexpr int ZF_M_TILE = 8;

__device__ __forceinline__ float zf_dev_e2m1(uint32_t nib) {
    uint32_t code = nib & 0x07u;
    uint32_t mag = (code <= 1u)
        ? (code * 0x3F000000u)
        : ((((code >> 1) + 126u) << 23) | ((code & 1u) << 22));
    return __uint_as_float((nib & 0x08u) ? (mag | 0x80000000u) : mag);
}

__device__ __forceinline__ float zf_dev_e4m3(uint8_t byte) {
    uint32_t exp = (static_cast<uint32_t>(byte) >> 3) & 0x0Fu;
    uint32_t man = static_cast<uint32_t>(byte) & 0x07u;
    uint32_t sgn = (static_cast<uint32_t>(byte) & 0x80u) << 24;
    if (exp == 15u && man == 7u) return 0.0f;
    if (exp == 0u) {
        float sub = static_cast<float>(man) * 0x1p-9f;
        return sgn ? -sub : sub;
    }
    return __uint_as_float(((exp + 120u) << 23) | (man << 20) | sgn);
}

__device__ __forceinline__ uint32_t zf_dev_read_u32_be(const uint8_t *p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16)
        | (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

// Branch-free 10-bit rANS decode step with at most 2 bounded byte refills.
__device__ __forceinline__ uint8_t zf_dev_rans_step(
    uint32_t &state,
    uint32_t &pos,
    const uint32_t len,
    const uint8_t *__restrict__ src,
    const uint8_t *__restrict__ s_lut,
    const uint16_t *__restrict__ s_freq,
    const uint16_t *__restrict__ s_cum
) {
    const uint32_t slot = state & ZF_RANS_MASK;
    const uint8_t sym = s_lut[slot];
    state = static_cast<uint32_t>(s_freq[sym]) * (state >> ZF_RANS_BITS)
        + (slot - static_cast<uint32_t>(s_cum[sym]));

    const uint32_t b0 = (pos < len) ? static_cast<uint32_t>(src[pos]) : 0u;
    const uint32_t n0 = (state < ZF_RANS_L) ? 1u : 0u;
    state = n0 ? ((state << 8) | b0) : state;
    pos += n0;

    const uint32_t b1 = (pos < len) ? static_cast<uint32_t>(src[pos]) : 0u;
    const uint32_t n1 = (state < ZF_RANS_L) ? 1u : 0u;
    state = n1 ? ((state << 8) | b1) : state;
    pos += n1;
    return sym;
}

__device__ __forceinline__ uint8_t zf_dev_next_scale(
    const int g,
    const uint8_t base_sc,
    const uint8_t sc_mode,
    const uint8_t *__restrict__ sc_ptr,
    uint32_t &sc_tail
) {
    if (sc_mode == ZF_SC_CONST) return base_sc;
    if (sc_mode == ZF_SC_RAW) return __ldg(sc_ptr + g);
    if (sc_mode == ZF_SC_DELTA2) {
        const uint8_t code = static_cast<uint8_t>((__ldg(sc_ptr + (g >> 2)) >> ((g & 3) * 2)) & 3u);
        if (code == 3u) return __ldg(sc_ptr + sc_tail++);
        return static_cast<uint8_t>(static_cast<int>(base_sc) + static_cast<int>(code) - 1);
    }
    const uint8_t code = static_cast<uint8_t>((__ldg(sc_ptr + (g >> 1)) >> ((g & 1) * 4)) & 15u);
    if (code == 15u) return __ldg(sc_ptr + sc_tail++);
    return static_cast<uint8_t>(static_cast<int>(base_sc) + static_cast<int>(code) - 7);
}

// One thread decodes one independent (row, k_chunk) stream entirely in registers.
// When chunks_per_row is a power of two <= 32, lanes reduce with __shfl_down_sync
// and perform zero global atomics.
__global__ void __launch_bounds__(ZF_THREADS, 2) zipfusion_nvfp4_gemm_k(
    const int M,
    const int N,
    const int K,
    const int group_size,
    const int chunk_k,
    const int cpr,
    const int pow2_warp_reduce,
    const float scale2,
    const uint16_t *__restrict__ g_freq,
    const uint16_t *__restrict__ g_cum,
    const ZipFusionChunkDesc *__restrict__ descs,
    const uint8_t *__restrict__ payload,
    const float *__restrict__ a,
    float *__restrict__ out
) {
    __shared__ uint8_t s_lut[ZF_RANS_M];
    __shared__ uint16_t s_freq[16];
    __shared__ uint16_t s_cum[16];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) {
        s_freq[tid] = g_freq[tid];
        s_cum[tid] = g_cum[tid];
    }
    __syncthreads();

    if (tid < 16) {
        uint32_t pos = static_cast<uint32_t>(s_cum[tid]);
        const uint32_t cnt = static_cast<uint32_t>(s_freq[tid]);
        for (uint32_t i = 0u; i < cnt && pos < ZF_RANS_M; ++i) {
            s_lut[pos++] = static_cast<uint8_t>(tid);
        }
    }
    __syncthreads();

    const int total_chunks = N * cpr;
    const int cid = static_cast<int>(blockIdx.x) * ZF_THREADS + tid;
    const int m_base = static_cast<int>(blockIdx.y) * ZF_M_TILE;
    const int m_cnt = ((M - m_base) < ZF_M_TILE) ? (M - m_base) : ZF_M_TILE;
    if (m_cnt <= 0) return;

    const bool active = cid < total_chunks;
    const int row = active ? (cid / cpr) : 0;
    const int c_idx = active ? (cid - row * cpr) : 0;
    float acc[ZF_M_TILE];
#pragma unroll
    for (int r = 0; r < ZF_M_TILE; ++r) acc[r] = 0.0f;

    if (active) {
        const int k0 = c_idx * chunk_k;
        const int ng = chunk_k / group_size;
        const ZipFusionChunkDesc cd = descs[cid];
        const uint8_t *nib_ptr = payload + cd.off;
        const uint8_t *sc_ptr = nib_ptr + cd.nib_bytes;
        const uint8_t sc_mode = static_cast<uint8_t>(cd.flags & 3u);
        const uint8_t bypass = static_cast<uint8_t>((cd.flags >> 2) & 1u);
        const uint32_t nib_len = static_cast<uint32_t>(cd.nib_bytes);

        uint32_t state = bypass ? 0u : zf_dev_read_u32_be(nib_ptr);
        uint32_t pos = 4u;
        uint32_t sc_tail = (sc_mode == ZF_SC_DELTA2)
            ? static_cast<uint32_t>((ng + 3) / 4)
            : static_cast<uint32_t>((ng + 1) / 2);

        int k = k0;
        for (int g = 0; g < ng; ++g) {
            const float sc = zf_dev_e4m3(zf_dev_next_scale(g, cd.base_scale, sc_mode, sc_ptr, sc_tail)) * scale2;
            float gsum[ZF_M_TILE];
#pragma unroll
            for (int r = 0; r < ZF_M_TILE; ++r) gsum[r] = 0.0f;

            for (int i = 0; i < group_size; ++i, ++k) {
                uint8_t sym = 0u;
                if (bypass) {
                    const uint8_t pb = __ldg(nib_ptr + ((g * group_size + i) >> 1));
                    sym = static_cast<uint8_t>((i & 1) ? ((pb >> 4) & 0x0Fu) : (pb & 0x0Fu));
                } else {
                    sym = zf_dev_rans_step(state, pos, nib_len, nib_ptr, s_lut, s_freq, s_cum);
                }
                const float w = zf_dev_e2m1(sym);
#pragma unroll
                for (int r = 0; r < ZF_M_TILE; ++r) {
                    if (r < m_cnt) {
                        gsum[r] = fmaf(w, __ldg(a + static_cast<size_t>(m_base + r) * K + k), gsum[r]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ZF_M_TILE; ++r) {
                if (r < m_cnt) acc[r] = fmaf(sc, gsum[r], acc[r]);
            }
        }
    }

    if (pow2_warp_reduce) {
        for (int off = cpr >> 1; off > 0; off >>= 1) {
#pragma unroll
            for (int r = 0; r < ZF_M_TILE; ++r) {
                acc[r] += __shfl_down_sync(0xFFFFFFFFu, acc[r], off);
            }
        }
        if (active && c_idx == 0) {
#pragma unroll
            for (int r = 0; r < ZF_M_TILE; ++r) {
                if (r < m_cnt) out[static_cast<size_t>(m_base + r) * N + row] = acc[r];
            }
        }
        return;
    }

    if (active) {
#pragma unroll
        for (int r = 0; r < ZF_M_TILE; ++r) {
            if (r < m_cnt) atomicAdd(&out[static_cast<size_t>(m_base + r) * N + row], acc[r]);
        }
    }
}

}  // namespace

extern "C" int zipfusion_nvfp4_gemm_launch(
    int M,
    int N,
    int K,
    const float *d_a,
    const uint8_t *d_zf_buf,
    const ZipFusionHeader *h_hdr,
    float *d_out,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || !d_a || !d_zf_buf || !h_hdr || !d_out) return -1;
    if (h_hdr->magic != ZF_MAGIC || h_hdr->version != ZF_VERSION) return -1;
    if (h_hdr->rows_n != N || h_hdr->cols_k != K || h_hdr->chunks_per_row <= 0) return -1;

    const int cpr = h_hdr->chunks_per_row;
    const bool pow2_warp = (cpr <= 32) && ((cpr & (cpr - 1)) == 0) && ((ZF_THREADS % cpr) == 0);
    if (!pow2_warp) {
        if (cudaMemsetAsync(d_out, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float), stream) != cudaSuccess) {
            return -2;
        }
    }

    const ZipFusionHeader *d_hdr = reinterpret_cast<const ZipFusionHeader *>(d_zf_buf);
    const ZipFusionChunkDesc *d_descs = reinterpret_cast<const ZipFusionChunkDesc *>(d_zf_buf + sizeof(ZipFusionHeader));
    const uint8_t *d_payload = d_zf_buf + sizeof(ZipFusionHeader) + h_hdr->table_bytes;
    const dim3 grid(
        static_cast<unsigned>((h_hdr->total_chunks + ZF_THREADS - 1) / ZF_THREADS),
        static_cast<unsigned>((M + ZF_M_TILE - 1) / ZF_M_TILE)
    );
    zipfusion_nvfp4_gemm_k<<<grid, ZF_THREADS, 0, stream>>>(
        M,
        N,
        K,
        h_hdr->group_size,
        h_hdr->chunk_k,
        cpr,
        pow2_warp ? 1 : 0,
        h_hdr->scale2,
        d_hdr->nib_freq,
        d_hdr->nib_cum,
        d_descs,
        d_payload,
        d_a,
        d_out
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
