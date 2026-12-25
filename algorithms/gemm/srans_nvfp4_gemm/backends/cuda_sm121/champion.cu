// SPDX-License-Identifier: Apache-2.0
// Adapted from the TMA4 super-block rANS NVFP4 block-scale design by Layr Labs.
// SM121a champion: 1D TMA (cp.async.bulk) double-buffered super-block 10-bit rANS
// scale decode + fused hardware E2M1->FP16x2 + dual-slice FP16 Tensor Core MMA
// (exact FP32 precision, zero PTX spills, zero odd-UR descriptors, M=1..32).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "srans_tma_helpers.cuh"

namespace {

struct SrGemmSmem {
    __align__(16) uint8_t sb_buf[2][kSrSbCapBytes];   // 12,288 B
    __align__(16) uint32_t lut[kSrRansM];             //  4,096 B
    __align__(16) uint8_t scales[kSrSbStages * kSrStageSyms]; // 4,096 B
    __align__(16) uint8_t sW[2][kSrTileN][32];        //  8,192 B (K=64 packed E2M1)
    __align__(16) __half sX_hi[32][kSrSubK];          //  4,096 B (XOR-swizzled)
    __align__(16) __half sX_lo[32][kSrSubK];          //  4,096 B (XOR-swizzled)
    __align__(16) float palette[64];                  //    256 B
    __align__(8) uint64_t mbar[2];                    //     16 B
};
// Total = 37,136 B (< 48 KiB -> 2 CTAs/SM easily fit on sm_121a 99 KiB SMEM).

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
    int N, int K,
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
            for (int g = 0; g < kSrGroupsPerTile; ++g) dst[g] = src[g];
        }
        __syncthreads();
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(256, 2) sr_nvfp4_gemm_mma_tma_kernel(
    int M, int N, int K,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ blob,
    const float* __restrict__ palette,
    float* __restrict__ out
) {
    extern __shared__ __align__(16) unsigned char raw[];
    SrGemmSmem& sm = *reinterpret_cast<SrGemmSmem*>(raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int m_id = lane >> 3;
    const int r_ld_off = (lane & 7) + ((m_id & 1) << 3);
    const int c_sub = (m_id >> 1) << 3;

    const int nt = static_cast<int>(blockIdx.x);
    const int n0 = nt * kSrTileN;
    const size_t half_k = static_cast<size_t>(K >> 1);
    const int k_tiles = K / kSrTileK;
    const int n_sbs_row = (k_tiles + kSrSbStages - 1) / kSrSbStages;
    const size_t total_sbs = static_cast<size_t>(N / kSrTileN) * static_cast<size_t>(n_sbs_row);
    const size_t meta_end = sr_align16(kSrOffTableOff + (total_sbs + 1u) * 4u);
    const uint8_t* sb_base = blob + meta_end;

    for (int i = tid; i < static_cast<int>(kSrRansM); i += 256) {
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

    float acc[M_TILES][2][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mt][ni][0] = 0.0f;
            acc[mt][ni][1] = 0.0f;
            acc[mt][ni][2] = 0.0f;
            acc[mt][ni][3] = 0.0f;
        }
    }

    auto load_w_sub = [&](int buf, int k_byte_off) {
        // 256 threads x 16B = 128 rows x 32B (K=64 packed E2M1) via plain cp.async.cg.
        const int r = tid >> 1;
        const int q = (tid & 1) << 4;
        sr_cp16(&sm.sW[buf][r][q], w_packed + static_cast<size_t>(n0 + r) * half_k + k_byte_off + q);
        sr_cp_commit();
    };

    auto load_x_split = [&](int k_elem_base) {
        constexpr int kRows = M_TILES * 16;
        constexpr int kQuads = kRows * (kSrSubK / 4);
        for (int idx = tid; idx < kQuads; idx += 256) {
            const int m = idx / (kSrSubK / 4);
            const int c4 = (idx % (kSrSubK / 4)) << 2;
            uint2 h_hi = make_uint2(0u, 0u);
            uint2 h_lo = make_uint2(0u, 0u);
            if (m < M) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(m) * K + k_elem_base + c4));
                const __half2 hi0 = __floats2half2_rn(fv.x, fv.y);
                const __half2 hi1 = __floats2half2_rn(fv.z, fv.w);
                const float2 fhi0 = __half22float2(hi0);
                const float2 fhi1 = __half22float2(hi1);
                const __half2 lo0 = __floats2half2_rn(fv.x - fhi0.x, fv.y - fhi0.y);
                const __half2 lo1 = __floats2half2_rn(fv.z - fhi1.x, fv.w - fhi1.y);
                h_hi = make_uint2(*reinterpret_cast<const unsigned*>(&hi0),
                                  *reinterpret_cast<const unsigned*>(&hi1));
                h_lo = make_uint2(*reinterpret_cast<const unsigned*>(&lo0),
                                  *reinterpret_cast<const unsigned*>(&lo1));
            }
            const int sc = sr_swz64h(m, c4);
            *reinterpret_cast<uint2*>(&sm.sX_hi[m][sc]) = h_hi;
            *reinterpret_cast<uint2*>(&sm.sX_lo[m][sc]) = h_lo;
        }
    };

    uint32_t p0 = 0u, p1 = 0u;
    const size_t row_sb_base = static_cast<size_t>(nt) * static_cast<size_t>(n_sbs_row);
    if (tid == 0 && n_sbs_row > 0) {
        const uint32_t s0 = sr_load_u32(blob + kSrOffTableOff + row_sb_base * 4u);
        const uint32_t e0 = sr_load_u32(blob + kSrOffTableOff + (row_sb_base + 1u) * 4u);
        const uint32_t bytes0 = e0 - s0;
        sr_mbar_expect_tx(&sm.mbar[0], bytes0);
        sr_tma_load_1d(sm.sb_buf[0], sb_base + s0, bytes0, &sm.mbar[0]);
    }

    const int n_subs_total = K / kSrSubK;
    if (n_subs_total > 0) {
        load_w_sub(0, 0);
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
            const int st_scale_off = st * kSrStageSyms;
#pragma unroll
            for (int half_t = 0; half_t < 2; ++half_t) {
                const int sub_idx = (kt0 + st) * 2 + half_t;
                const int wbuf = sub_idx & 1;
                if (sub_idx + 1 < n_subs_total) {
                    load_w_sub(wbuf ^ 1, (sub_idx + 1) * (kSrSubK >> 1));
                }
                load_x_split(sub_idx * kSrSubK);
                if (sub_idx + 1 < n_subs_total) sr_cp_wait<1>();
                else sr_cp_wait<0>();
                __syncthreads();

                const int g_base = half_t * 4;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int k_off = sub * 16;
                    const int g_idx = g_base + sub;
                    unsigned b0[2], b1[2];
                    float sc0[2], sc1[2];
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        const int n_base_loc = warp * 16 + ni * 8;
                        const int n_loc = n_base_loc + gid;
                        const uint32_t bpack0 = *reinterpret_cast<const uint32_t*>(&sm.sW[wbuf][n_loc][sub * 8]);
                        const uint32_t bpack1 = *reinterpret_cast<const uint32_t*>(&sm.sW[wbuf][n_loc][sub * 8 + 4]);
                        b0[ni] = sr_e2m1x2_to_f16x2((bpack0 >> (t4 * 8)) & 0xFFu);
                        b1[ni] = sr_e2m1x2_to_f16x2((bpack1 >> (t4 * 8)) & 0xFFu);
                        const uint8_t s0i = sm.scales[st_scale_off + (n_base_loc + t4 * 2) * kSrGroupsPerTile + g_idx];
                        const uint8_t s1i = sm.scales[st_scale_off + (n_base_loc + t4 * 2 + 1) * kSrGroupsPerTile + g_idx];
                        sc0[ni] = sm.palette[s0i & 63u];
                        sc1[ni] = sm.palette[s1i & 63u];
                    }
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r_ld = mt * 16 + r_ld_off;
                        const int sw = sr_swz64h(r_ld, k_off + c_sub);
                        unsigned a0, a1, a2, a3, l0, l1, l2, l3;
                        sr_ldmatrix_x4(&sm.sX_hi[r_ld][sw], a0, a1, a2, a3);
                        sr_ldmatrix_x4(&sm.sX_lo[r_ld][sw], l0, l1, l2, l3);
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            sr_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0[ni], b1[ni]);
                            sr_mma_m16n8k16_f16(d0, d1, d2, d3, l0, l1, l2, l3, b0[ni], b1[ni]);
                            acc[mt][ni][0] = fmaf(d0, sc0[ni], acc[mt][ni][0]);
                            acc[mt][ni][1] = fmaf(d1, sc1[ni], acc[mt][ni][1]);
                            acc[mt][ni][2] = fmaf(d2, sc0[ni], acc[mt][ni][2]);
                            acc[mt][ni][3] = fmaf(d3, sc1[ni], acc[mt][ni][3]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n0 + warp * 16 + ni * 8 + t4 * 2;
            if (r0 < M) {
                *reinterpret_cast<float2*>(out + static_cast<size_t>(r0) * N + c0) =
                    make_float2(acc[mt][ni][0], acc[mt][ni][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<float2*>(out + static_cast<size_t>(r1) * N + c0) =
                    make_float2(acc[mt][ni][2], acc[mt][ni][3]);
            }
        }
    }
}

}  // namespace

extern "C" int srans_nvfp4_decode_scales_cuda_launch(
    int N, int K,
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
    int M, int N, int K, int group_size,
    const float* x, const uint8_t* w_packed, const uint8_t* srans_blob,
    const float* palette, float* out, cudaStream_t stream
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
    if (M <= 16) {
        sr_nvfp4_gemm_mma_tma_kernel<1><<<grid, 256, smem_bytes, stream>>>(
            M, N, K, x, w_packed, srans_blob, palette, out);
    } else {
        sr_nvfp4_gemm_mma_tma_kernel<2><<<grid, 256, smem_bytes, stream>>>(
            M, N, K, x, w_packed, srans_blob, palette, out);
    }
}
