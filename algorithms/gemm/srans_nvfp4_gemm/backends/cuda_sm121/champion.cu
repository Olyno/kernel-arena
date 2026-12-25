// SPDX-License-Identifier: Apache-2.0
// Adapted from the TMA4 super-block rANS NVFP4 block-scale design by Layr Labs.
// SM121a champion: 1D TMA (cp.async.bulk) double-buffered super-block 10-bit rANS
// scale decode + small-M (M=1..32) NVFP4 E2M1 GEMM. Zero PTX spills, zero odd-UR descriptors.
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include "srans_tma_helpers.cuh"

namespace {

struct SrGemmSmem {
    __align__(16) uint8_t sb_buf[2][kSrSbCapBytes];
    __align__(16) uint32_t lut[kSrRansM];
    __align__(16) uint8_t scales[kSrSbStages * kSrStageSyms];
    __align__(16) float palette[64];
    __align__(16) float x_tile[32][kSrTileK];
    __align__(8) uint64_t mbar[2];
};

struct SrDecodeSmem {
    __align__(16) uint8_t sb_buf[2][kSrSbCapBytes];
    __align__(16) uint32_t lut[kSrRansM];
    __align__(16) uint8_t scales[kSrSbStages * kSrStageSyms];
    __align__(8) uint64_t mbar[2];
};

__host__ inline bool sr_check_header_host(int N, int K, const uint8_t* blob) {
    if (!blob || N <= 0 || K <= 0 || (N % kSrTileN) != 0 || (K % kSrTileK) != 0) return false;
    uint32_t hdr[8];
    if (cudaMemcpy(hdr, blob, sizeof(hdr), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    const uint32_t n_tiles = static_cast<uint32_t>(N / kSrTileN);
    const uint32_t k_tiles = static_cast<uint32_t>(K / kSrTileK);
    const uint32_t n_sbs_row = (k_tiles + kSrSbStages - 1u) / kSrSbStages;
    const uint32_t total_sbs = n_tiles * n_sbs_row;
    return hdr[0] == kSrMagic && hdr[1] == kSrVersion
        && hdr[2] == static_cast<uint32_t>(N)
        && hdr[3] == static_cast<uint32_t>(K)
        && hdr[7] == total_sbs;
}

__global__ void __launch_bounds__(128) sr_decode_scales_tma_kernel(
    int N,
    int K,
    const uint8_t* __restrict__ blob,
    uint8_t* __restrict__ scale_idx_out
) {
    extern __shared__ __align__(16) unsigned char raw[];
    SrDecodeSmem& sm = *reinterpret_cast<SrDecodeSmem*>(raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockIdx.x);
    const int k_tiles = K / kSrTileK;
    const int n_sbs_row = (k_tiles + kSrSbStages - 1) / kSrSbStages;
    const int groups_per_row = K / kSrGroup;
    const size_t total_sbs = static_cast<size_t>(N / kSrTileN) * static_cast<size_t>(n_sbs_row);
    const size_t meta_end = sr_align16(kSrOffTableOff + (total_sbs + 1u) * 4u);
    const uint8_t* sb_base = blob + meta_end;

    for (int i = tid; i < static_cast<int>(kSrRansM); i += 128) {
        sm.lut[i] = sr_load_u32(blob + kSrLutOff + static_cast<size_t>(i) * 4u);
    }
    if (tid == 0) {
        sr_mbar_init(&sm.mbar[0], 1u);
        sr_mbar_init(&sm.mbar[1], 1u);
    }
    __syncthreads();

    uint32_t p0 = 0u, p1 = 0u;
    const size_t row_sb_base = static_cast<size_t>(nt) * static_cast<size_t>(n_sbs_row);
    if (tid == 0 && n_sbs_row > 0) {
        const uint32_t s0 = sr_load_u32(blob + kSrOffTableOff + row_sb_base * 4u);
        const uint32_t e0 = sr_load_u32(blob + kSrOffTableOff + (row_sb_base + 1u) * 4u);
        const uint32_t bytes0 = e0 - s0;
        sr_mbar_expect_tx(&sm.mbar[0], bytes0);
        sr_tma_load_1d(sm.sb_buf[0], sb_base + s0, bytes0, &sm.mbar[0]);
    }

    for (int sb = 0; sb < n_sbs_row; ++sb) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;
        if (tid == 0 && sb + 1 < n_sbs_row) {
            const size_t nidx = row_sb_base + static_cast<size_t>(sb + 1);
            const uint32_t sn = sr_load_u32(blob + kSrOffTableOff + nidx * 4u);
            const uint32_t en = sr_load_u32(blob + kSrOffTableOff + (nidx + 1u) * 4u);
            const uint32_t bytes_n = en - sn;
            sr_mbar_expect_tx(&sm.mbar[nxt], bytes_n);
            sr_tma_load_1d(sm.sb_buf[nxt], sb_base + sn, bytes_n, &sm.mbar[nxt]);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (tid == 0) {
            sr_mbar_wait_parity(&sm.mbar[cur], cur ? p1 : p0);
            if (cur) p1 ^= 1u; else p0 ^= 1u;
        }
#else
        (void)p0; (void)p1;
#endif
        __syncthreads();

        const int kt0 = sb * kSrSbStages;
        const int stages = (k_tiles - kt0 < kSrSbStages) ? (k_tiles - kt0) : kSrSbStages;
        if (tid < kSrLanes) {
            sr_decode_sb_warp(sm.lut, sm.sb_buf[cur], stages, sm.scales, tid);
        }
        __syncthreads();

        for (int st = 0; st < stages; ++st) {
            const int row = nt * kSrTileN + tid;
            const int grp0 = (kt0 + st) * kSrGroupsPerTile;
            uint8_t* dst = scale_idx_out + static_cast<size_t>(row) * groups_per_row + grp0;
            const uint8_t* src = sm.scales + st * kSrStageSyms + tid * kSrGroupsPerTile;
#pragma unroll
            for (int g = 0; g < kSrGroupsPerTile; ++g) {
                dst[g] = src[g];
            }
        }
        __syncthreads();
    }
}

template <int M_TILE>
__global__ void __launch_bounds__(128) sr_nvfp4_gemm_tma_kernel(
    int M,
    int N,
    int K,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ blob,
    const float* __restrict__ palette,
    float* __restrict__ out
) {
    extern __shared__ __align__(16) unsigned char raw[];
    SrGemmSmem& sm = *reinterpret_cast<SrGemmSmem*>(raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockIdx.x);
    const int row = nt * kSrTileN + tid;
    const int half_k = K >> 1;
    const int k_tiles = K / kSrTileK;
    const int n_sbs_row = (k_tiles + kSrSbStages - 1) / kSrSbStages;
    const size_t total_sbs = static_cast<size_t>(N / kSrTileN) * static_cast<size_t>(n_sbs_row);
    const size_t meta_end = sr_align16(kSrOffTableOff + (total_sbs + 1u) * 4u);
    const uint8_t* sb_base = blob + meta_end;
    const uint8_t* w_row = w_packed + static_cast<size_t>(row) * half_k;

    for (int i = tid; i < static_cast<int>(kSrRansM); i += 128) {
        sm.lut[i] = sr_load_u32(blob + kSrLutOff + static_cast<size_t>(i) * 4u);
    }
    if (tid < 64) {
        sm.palette[tid] = palette[tid];
    }
    if (tid == 0) {
        sr_mbar_init(&sm.mbar[0], 1u);
        sr_mbar_init(&sm.mbar[1], 1u);
    }
    __syncthreads();

    float acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        acc[m] = 0.0f;
    }

    uint32_t p0 = 0u, p1 = 0u;
    const size_t row_sb_base = static_cast<size_t>(nt) * static_cast<size_t>(n_sbs_row);
    if (tid == 0 && n_sbs_row > 0) {
        const uint32_t s0 = sr_load_u32(blob + kSrOffTableOff + row_sb_base * 4u);
        const uint32_t e0 = sr_load_u32(blob + kSrOffTableOff + (row_sb_base + 1u) * 4u);
        const uint32_t bytes0 = e0 - s0;
        sr_mbar_expect_tx(&sm.mbar[0], bytes0);
        sr_tma_load_1d(sm.sb_buf[0], sb_base + s0, bytes0, &sm.mbar[0]);
    }

    for (int sb = 0; sb < n_sbs_row; ++sb) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;
        if (tid == 0 && sb + 1 < n_sbs_row) {
            const size_t nidx = row_sb_base + static_cast<size_t>(sb + 1);
            const uint32_t sn = sr_load_u32(blob + kSrOffTableOff + nidx * 4u);
            const uint32_t en = sr_load_u32(blob + kSrOffTableOff + (nidx + 1u) * 4u);
            const uint32_t bytes_n = en - sn;
            sr_mbar_expect_tx(&sm.mbar[nxt], bytes_n);
            sr_tma_load_1d(sm.sb_buf[nxt], sb_base + sn, bytes_n, &sm.mbar[nxt]);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (tid == 0) {
            sr_mbar_wait_parity(&sm.mbar[cur], cur ? p1 : p0);
            if (cur) p1 ^= 1u; else p0 ^= 1u;
        }
#else
        (void)p0; (void)p1;
#endif
        __syncthreads();

        const int kt0 = sb * kSrSbStages;
        const int stages = (k_tiles - kt0 < kSrSbStages) ? (k_tiles - kt0) : kSrSbStages;
        if (tid < kSrLanes) {
            sr_decode_sb_warp(sm.lut, sm.sb_buf[cur], stages, sm.scales, tid);
        }
        __syncthreads();

        for (int st = 0; st < stages; ++st) {
            const int k_tile_base = (kt0 + st) * kSrTileK;
            for (int idx = tid; idx < M * (kSrTileK / 4); idx += 128) {
                const int m = idx / (kSrTileK / 4);
                const int c4 = (idx % (kSrTileK / 4)) << 2;
                *reinterpret_cast<float4*>(&sm.x_tile[m][c4]) = __ldg(
                    reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + k_tile_base + c4)
                );
            }
            __syncthreads();

            const uint8_t* s_row = sm.scales + st * kSrStageSyms + tid * kSrGroupsPerTile;
            for (int g = 0; g < kSrGroupsPerTile; ++g) {
                const float sc = sm.palette[s_row[g] & 63u];
                const int gk = g * kSrGroup;
                const uint8_t* wg = w_row + ((k_tile_base + gk) >> 1);
                float w_dec[kSrGroup];
#pragma unroll
                for (int p = 0; p < kSrGroup / 2; ++p) {
                    const uint8_t b = wg[p];
                    w_dec[p * 2] = kSrE2m1Lut[b & 0x0Fu];
                    w_dec[p * 2 + 1] = kSrE2m1Lut[(b >> 4) & 0x0Fu];
                }
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M) {
                        const float* xm = &sm.x_tile[m][gk];
                        float g_acc = 0.0f;
#pragma unroll
                        for (int k = 0; k < kSrGroup; ++k) {
                            g_acc = fmaf(w_dec[k], xm[k], g_acc);
                        }
                        acc[m] = fmaf(g_acc, sc, acc[m]);
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (m < M) {
            out[static_cast<size_t>(m) * N + row] = acc[m];
        }
    }
}

}  // namespace

extern "C" int srans_nvfp4_decode_scales_cuda_launch(
    int N,
    int K,
    const uint8_t* srans_blob,
    uint8_t* scale_idx_out,
    cudaStream_t stream
) {
    if (!sr_check_header_host(N, K, srans_blob) || !scale_idx_out) return -1;
    const size_t smem_bytes = sizeof(SrDecodeSmem);
    if (cudaFuncSetAttribute(sr_decode_scales_tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem_bytes)) != cudaSuccess) return -2;
    sr_decode_scales_tma_kernel<<<static_cast<unsigned>(N / kSrTileN), 128, smem_bytes, stream>>>(
        N, K, srans_blob, scale_idx_out
    );
    return 0;
}

extern "C" void srans_nvfp4_gemm_cuda_launch(
    int M,
    int N,
    int K,
    int group_size,
    const float* x,
    const uint8_t* w_packed,
    const uint8_t* srans_blob,
    const float* palette,
    float* out,
    cudaStream_t stream
) {
    if (M <= 0 || M > 32 || N <= 0 || K <= 0 || group_size != kSrGroup) return;
    if (!x || !w_packed || !srans_blob || !palette || !out) return;

    if (!sr_check_header_host(N, K, srans_blob)) {
        const unsigned grid = static_cast<unsigned>((N + 127) / 128);
        sr_raw_fallback_kernel<<<grid, 128, 0, stream>>>(M, N, K, x, w_packed, srans_blob, palette, out);
        return;
    }

    const size_t smem_bytes = sizeof(SrGemmSmem);
    const unsigned grid = static_cast<unsigned>(N / kSrTileN);
    if (M <= 8) {
        if (cudaFuncSetAttribute(sr_nvfp4_gemm_tma_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes)) != cudaSuccess) return;
        sr_nvfp4_gemm_tma_kernel<8><<<grid, 128, smem_bytes, stream>>>(M, N, K, x, w_packed, srans_blob, palette, out);
    } else if (M <= 16) {
        if (cudaFuncSetAttribute(sr_nvfp4_gemm_tma_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes)) != cudaSuccess) return;
        sr_nvfp4_gemm_tma_kernel<16><<<grid, 128, smem_bytes, stream>>>(M, N, K, x, w_packed, srans_blob, palette, out);
    } else {
        if (cudaFuncSetAttribute(sr_nvfp4_gemm_tma_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes)) != cudaSuccess) return;
        sr_nvfp4_gemm_tma_kernel<32><<<grid, 128, smem_bytes, stream>>>(M, N, K, x, w_packed, srans_blob, palette, out);
    }
}
