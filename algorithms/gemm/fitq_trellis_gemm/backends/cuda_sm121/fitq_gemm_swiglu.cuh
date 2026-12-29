#pragma once

// Fused SM121a dual-output Tensor-Core GEMM + SwiGLU epilogue (silu(gate) * up).
// Shares sA, ldmatrix_x4 fragments, StepMeta, and sum_x across both weight streams
// to eliminate redundant activation prep, SwiGLU launches, and intermediate DRAM traffic.
// Precondition (rotated callers): DUAL_X=false requires gate and up to share identical
// rotation parameters (x_h_g == x_h_u, sum_x_g == sum_x_u) with zero extra SMEM/regs.
// DUAL_X=true reads separate (x_h_g, sum_x_g) and (x_h_u, sum_x_u) in one fused pass.

#include "fitq_cache_hints.cuh"
#include "fitq_decode.cuh"

namespace fitq2 {

__device__ __forceinline__ float fitq_silu(const float val) {
    return val / (1.0f + expf(-val));
}

template <int MODE, int BM_TILES, int BN_TILES, int STAGES, bool DUAL_X, typename OutT, int CACHE_HINT = 0>
__global__ void __launch_bounds__(BN_TILES * 32, (BN_TILES <= 2) ? 4 : 3)
fitq_gemm_tc_swiglu_kernel(
    const int M,
    const int N,
    const int K,
    const float unit_g,
    const float unit_u,
    const uint32_t* __restrict__ streams_g,
    const uint32_t* __restrict__ streams_u,
    const float* __restrict__ s_row_g,
    const float* __restrict__ s_row_u,
    const __half* __restrict__ x_h_g,
    const __half* __restrict__ x_h_u,
    const float* __restrict__ sum_x_g,
    const float* __restrict__ sum_x_u,
    OutT* __restrict__ out
) {
    using Cfg = ModeCfg<MODE>;
    constexpr int kThreads = BN_TILES * 32;
    constexpr int kBm = BM_TILES * 16;
    constexpr int kSlab = 64;
    constexpr int kSlabTiles = 4;
    constexpr int kTileWords = Cfg::kWords;
    constexpr int kSmemWords = (kTileWords + 3) & ~3;
    constexpr int kVecPerTile = kTileWords / 4;
    constexpr int kAChunks = (kBm * kSlab) / 8;
    constexpr int kBVectors = kSlabTiles * BN_TILES * kVecPerTile;
    constexpr int kAuStages = DUAL_X ? STAGES : 1;
    constexpr int kAuBm = DUAL_X ? kBm : 1;
    constexpr int kAuSlab = DUAL_X ? kSlab : 1;

    __shared__ __align__(16) __half sAg[STAGES][kBm][kSlab];
    __shared__ __align__(16) __half sAu[kAuStages][kAuBm][kAuSlab];
    __shared__ __align__(16) uint32_t sBg[STAGES][kSlabTiles][BN_TILES][kSmemWords];
    __shared__ __align__(16) uint32_t sBu[STAGES][kSlabTiles][BN_TILES][kSmemWords];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int wf = tx >> 5;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int n_tiles = N >> 4;
    const int n_tile_base = static_cast<int>(blockIdx.x) * BN_TILES;
    const int m_base = static_cast<int>(blockIdx.y) * kBm;
    const int nst = K >> 6;
    if (nst <= 0) return;

    const StepMeta meta0 = make_step_meta<MODE>((gid << 2) | tid);
    const StepMeta meta1 = make_step_meta<MODE>(((8 + gid) << 2) | tid);
    const size_t stride_k = static_cast<size_t>(n_tiles) * kTileWords;
    const uint64_t l2_pol = (CACHE_HINT == CACHE_HINT_EVICT_FIRST || CACHE_HINT == CACHE_HINT_EVICT_128B)
        ? fitq_evict_first_pol()
        : 0ull;

    auto load_b_slab = [&](
        uint32_t (*dst_b)[BN_TILES][kSmemWords],
        const uint32_t* streams_ptr,
        const int kt_base
    ) {
        #pragma unroll
        for (int idx = tx; idx < kBVectors; idx += kThreads) {
            const int vec_in_tile = idx % kVecPerTile;
            const int t_idx = idx / kVecPerTile;
            const int kt_loc = t_idx / BN_TILES;
            const int nt_loc = t_idx % BN_TILES;
            const int nt_glb = n_tile_base + nt_loc;
            if (nt_glb < n_tiles) {
                const uint32_t* src = streams_ptr
                    + static_cast<size_t>(kt_base + kt_loc) * stride_k
                    + static_cast<size_t>(nt_glb) * kTileWords
                    + vec_in_tile * 4;
                cp_async16_cg_hint<CACHE_HINT>(&dst_b[kt_loc][nt_loc][vec_in_tile * 4], src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&dst_b[kt_loc][nt_loc][vec_in_tile * 4]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto load_stage = [&](const int st) {
        const int buf = st % STAGES;
        const int k_elem = st * kSlab;

        #pragma unroll
        for (int idx = tx; idx < kAChunks; idx += kThreads) {
            const int ar = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int tok = m_base + ar;
            const bool valid = tok < M;
            const size_t x_off = static_cast<size_t>(valid ? tok : 0) * K + k_elem + c8;
            cp_async16_ca_z(&sAg[buf][ar][c8], x_h_g + x_off, valid);
            if constexpr (DUAL_X) {
                cp_async16_ca_z(&sAu[buf][ar][c8], x_h_u + x_off, valid);
            }
        }

        const int kt_base = st * kSlabTiles;
        load_b_slab(sBg[buf], streams_g, kt_base);
        load_b_slab(sBu[buf], streams_u, kt_base);
        cp_commit();
    };

    const int preload = (nst < (STAGES - 1)) ? nst : (STAGES - 1);
    for (int i = 0; i < preload; ++i) {
        load_stage(i);
    }

    float acc_g[BM_TILES][2][4] = {};
    float acc_u[BM_TILES][2][4] = {};
    const int m_id = lane >> 3;
    const int r_ld_off = (lane & 7) + ((m_id & 1) << 3);
    const int c_sub = (m_id >> 1) << 3;
    int a_row[BM_TILES];
    int a_swz[BM_TILES];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        a_row[mt] = mt * 16 + r_ld_off;
        a_swz[mt] = (a_row[mt] & 7) << 3;
    }
    const bool has_word = lane < kTileWords;
    int cur_buf = 0;

    for (int lst = 0; lst < nst; ++lst) {
        if (lst + (STAGES - 1) < nst) {
            load_stage(lst + (STAGES - 1));
            cp_wait<STAGES - 1>();
        } else {
            const int rem = nst - 1 - lst;
            if constexpr (STAGES >= 3) {
                if (rem == 1) cp_wait<1>();
                else cp_wait<0>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const int cur = cur_buf;
        cur_buf = (cur_buf + 1 == STAGES) ? 0 : (cur_buf + 1);

        if constexpr (kTileWords > 20) {
            const int pf_st = lst + STAGES;
            if (pf_st < nst && tx < kSlabTiles * BN_TILES * 2) {
                const int t_idx = tx >> 1;
                const int tail = tx & 1;
                const int kt_loc = t_idx / BN_TILES;
                const int nt_loc = t_idx % BN_TILES;
                const int kt_glb = pf_st * kSlabTiles + kt_loc;
                const int nt_glb = n_tile_base + nt_loc;
                if (kt_glb < (K >> 4) && nt_glb < n_tiles) {
                    const uint32_t* tile_g = streams_g
                        + static_cast<size_t>(kt_glb) * stride_k
                        + static_cast<size_t>(nt_glb) * kTileWords;
                    const uint32_t* tile_u = streams_u
                        + static_cast<size_t>(kt_glb) * stride_k
                        + static_cast<size_t>(nt_glb) * kTileWords;
                    fitq_prefetch_l2(tail ? (tile_g + kTileWords - 4) : tile_g);
                    fitq_prefetch_l2(tail ? (tile_u + kTileWords - 4) : tile_u);
                }
            }
        }

        uint32_t wg_cur = has_word ? sBg[cur][0][wf][lane] : 0u;
        uint32_t wu_cur = has_word ? sBu[cur][0][wf][lane] : 0u;
        #pragma unroll
        for (int sub = 0; sub < kSlabTiles; ++sub) {
            const int k_off = sub * 16;
            unsigned a0[BM_TILES], a1[BM_TILES], a2[BM_TILES], a3[BM_TILES];
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                ldmatrix_x4(&sAg[cur][a_row[mt]][(k_off + c_sub) ^ a_swz[mt]],
                            a0[mt], a1[mt], a2[mt], a3[mt]);
            }

            uint32_t wg_next = 0u, wu_next = 0u;
            if (sub + 1 < kSlabTiles && has_word) {
                wg_next = sBg[cur][sub + 1][wf][lane];
                wu_next = sBu[cur][sub + 1][wf][lane];
            }

            // Gate projection decode and MMA.
            unsigned b00, b01, b10, b11;
            {
                const uint32_t p0 = decode_step_meta<MODE>(wg_cur, meta0);
                const uint32_t p1 = decode_step_meta<MODE>(wg_cur, meta1);
                unsigned u00, u01, u10, u11;
                u8x4_to_f16x2_biased(p0, u00, u01);
                u8x4_to_f16x2_biased(p1, u10, u11);
                pack_mma_b_frag(u00, u01, gid, tid, b00, b01);
                pack_mma_b_frag(u10, u11, gid, tid, b10, b11);
            }

            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                mma_m16n8k16_f16(
                    acc_g[mt][0][0], acc_g[mt][0][1], acc_g[mt][0][2], acc_g[mt][0][3],
                    a0[mt], a1[mt], a2[mt], a3[mt], b00, b01
                );
                mma_m16n8k16_f16(
                    acc_g[mt][1][0], acc_g[mt][1][1], acc_g[mt][1][2], acc_g[mt][1][3],
                    a0[mt], a1[mt], a2[mt], a3[mt], b10, b11
                );
            }

            // When DUAL_X is true, overwrite A fragment regs with the up-rotated slice.
            if constexpr (DUAL_X) {
                #pragma unroll
                for (int mt = 0; mt < BM_TILES; ++mt) {
                    ldmatrix_x4(&sAu[cur][a_row[mt]][(k_off + c_sub) ^ a_swz[mt]],
                                a0[mt], a1[mt], a2[mt], a3[mt]);
                }
            }

            // Up projection decode and MMA reusing A fragment and B regs.
            {
                const uint32_t p0 = decode_step_meta<MODE>(wu_cur, meta0);
                const uint32_t p1 = decode_step_meta<MODE>(wu_cur, meta1);
                unsigned u00, u01, u10, u11;
                u8x4_to_f16x2_biased(p0, u00, u01);
                u8x4_to_f16x2_biased(p1, u10, u11);
                pack_mma_b_frag(u00, u01, gid, tid, b00, b01);
                pack_mma_b_frag(u10, u11, gid, tid, b10, b11);
            }

            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                mma_m16n8k16_f16(
                    acc_u[mt][0][0], acc_u[mt][0][1], acc_u[mt][0][2], acc_u[mt][0][3],
                    a0[mt], a1[mt], a2[mt], a3[mt], b00, b01
                );
                mma_m16n8k16_f16(
                    acc_u[mt][1][0], acc_u[mt][1][1], acc_u[mt][1][2], acc_u[mt][1][3],
                    a0[mt], a1[mt], a2[mt], a3[mt], b10, b11
                );
            }
            wg_cur = wg_next;
            wu_cur = wu_next;
        }
        __syncthreads();
    }

    const int col_base = n_tile_base * 16 + wf * 16 + tid * 2;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col0 = col_base + ni * 8;
        const int col1 = col0 + 1;
        const float scg0 = (col0 < N) ? (unit_g * __ldg(s_row_g + col0)) : 0.0f;
        const float scg1 = (col1 < N) ? (unit_g * __ldg(s_row_g + col1)) : 0.0f;
        const float scu0 = (col0 < N) ? (unit_u * __ldg(s_row_u + col0)) : 0.0f;
        const float scu1 = (col1 < N) ? (unit_u * __ldg(s_row_u + col1)) : 0.0f;

        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = m_base + mt * 16 + gid;
            const int r1 = r0 + 8;
            if (r0 < M) {
                const size_t base = static_cast<size_t>(r0) * N;
                const float sxg = (1024.0f + Cfg::kCentre) * __ldg(sum_x_g + r0);
                const float sxu = DUAL_X ? ((1024.0f + Cfg::kCentre) * __ldg(sum_x_u + r0)) : sxg;
                if (col0 < N) {
                    const float gv = (acc_g[mt][ni][0] - sxg) * scg0;
                    const float uv = (acc_u[mt][ni][0] - sxu) * scu0;
                    store_out(out, base + col0, fitq_silu(gv) * uv);
                }
                if (col1 < N) {
                    const float gv = (acc_g[mt][ni][1] - sxg) * scg1;
                    const float uv = (acc_u[mt][ni][1] - sxu) * scu1;
                    store_out(out, base + col1, fitq_silu(gv) * uv);
                }
            }

            if (r1 < M) {
                const size_t base = static_cast<size_t>(r1) * N;
                const float sxg = (1024.0f + Cfg::kCentre) * __ldg(sum_x_g + r1);
                const float sxu = DUAL_X ? ((1024.0f + Cfg::kCentre) * __ldg(sum_x_u + r1)) : sxg;
                if (col0 < N) {
                    const float gv = (acc_g[mt][ni][2] - sxg) * scg0;
                    const float uv = (acc_u[mt][ni][2] - sxu) * scu0;
                    store_out(out, base + col0, fitq_silu(gv) * uv);
                }
                if (col1 < N) {
                    const float gv = (acc_g[mt][ni][3] - sxg) * scg1;
                    const float uv = (acc_u[mt][ni][3] - sxu) * scu1;
                    store_out(out, base + col1, fitq_silu(gv) * uv);
                }
            }
        }
    }
}

// Elementwise SwiGLU combiner used by M=1 and unaligned-K fallback paths.
template <typename OutT>
__global__ void __launch_bounds__(256)
fitq_swiglu_pair_kernel(
    const int M,
    const int N,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    OutT* __restrict__ out
) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (col >= N || row >= M) return;

    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col);
    store_out(out, idx, fitq_silu(gate[idx]) * up[idx]);
}

}  // namespace fitq2
