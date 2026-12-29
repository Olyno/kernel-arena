#pragma once

// Pipelined SM121a m16n8k16 Tensor-Core GEMM with hoisted StepMeta warp decode.
// BN = BN_TILES * 16 (1 warp per 16x16 N-tile), BM = BM_TILES * 16, K_SLAB = 64.

#include "fitq_cache_hints.cuh"
#include "fitq_decode.cuh"

namespace fitq2 {

template <int MODE, int BM_TILES, int BN_TILES, int STAGES, int SPLIT_K, typename OutT, int CACHE_HINT = 0>
__global__ void __launch_bounds__(BN_TILES * 32, (BM_TILES <= 2) ? ((BN_TILES <= 2) ? 6 : 4) : 2)
fitq_gemm_tc_kernel(
    const int M,
    const int N,
    const int K,
    const float unit,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const __half* __restrict__ x_h,
    const float* __restrict__ sum_x,
    float* __restrict__ partial_out,
    OutT* __restrict__ out
) {
    using Cfg = ModeCfg<MODE>;
    constexpr int kThreads = BN_TILES * 32;
    constexpr int kBm = BM_TILES * 16;
    constexpr int kSlab = 64;
    constexpr int kSlabTiles = 4;
    constexpr int kTileWords = Cfg::kWords;
    constexpr int kSmemWords = (kTileWords + 3) & ~3;

    __shared__ __align__(16) __half sA[STAGES][kBm][kSlab];
    __shared__ __align__(16) uint32_t sB[STAGES][kSlabTiles][BN_TILES][kSmemWords];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int wf = tx >> 5;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int n_tiles = N >> 4;
    const int n_tile_base = static_cast<int>(blockIdx.x) * BN_TILES;
    const int m_base = static_cast<int>(blockIdx.y) * kBm;
    const int kz = (SPLIT_K > 1) ? static_cast<int>(blockIdx.z) : 0;

    const int total_st = K >> 6;
    const int st_beg = (SPLIT_K > 1) ? ((kz * total_st) / SPLIT_K) : 0;
    const int st_end = (SPLIT_K > 1) ? (((kz + 1) * total_st) / SPLIT_K) : total_st;
    const int nst = st_end - st_beg;
    if (nst <= 0) return;

    const StepMeta meta0 = make_step_meta<MODE>((gid << 2) | tid);
    const StepMeta meta1 = make_step_meta<MODE>(((8 + gid) << 2) | tid);
    const uint64_t l2_pol = (CACHE_HINT == CACHE_HINT_EVICT_FIRST || CACHE_HINT == CACHE_HINT_EVICT_128B)
        ? fitq_evict_first_pol()
        : 0ull;

    const size_t stride_k = static_cast<size_t>(n_tiles) * kTileWords;
    constexpr int kAChunks = (kBm * kSlab) / 8;
    constexpr int kBVectors = (kSlabTiles * BN_TILES * kTileWords) / 4;

    auto load_stage = [&](const int local_st, const int global_st) {
        const int buf = local_st % STAGES;
        const int k_elem = global_st * kSlab;

        #pragma unroll
        for (int idx = tx; idx < kAChunks; idx += kThreads) {
            const int ar = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int tok = m_base + ar;
            const bool valid = tok < M;
            cp_async16_ca_z(
                &sA[buf][ar][c8],
                x_h + static_cast<size_t>(valid ? tok : 0) * K + k_elem + c8,
                valid
            );
        }

        const int kt_base = global_st * kSlabTiles;
        constexpr int kVecPerTile = kTileWords / 4;
        #pragma unroll
        for (int idx = tx; idx < kBVectors; idx += kThreads) {
            const int vec_in_tile = idx % kVecPerTile;
            const int t_idx = idx / kVecPerTile;
            const int kt_loc = t_idx / BN_TILES;
            const int nt_loc = t_idx % BN_TILES;
            const int nt_glb = n_tile_base + nt_loc;
            if (nt_glb < n_tiles) {
                const uint32_t* src = streams
                    + static_cast<size_t>(kt_base + kt_loc) * stride_k
                    + static_cast<size_t>(nt_glb) * kTileWords
                    + vec_in_tile * 4;
                cp_async16_cg_hint<CACHE_HINT>(&sB[buf][kt_loc][nt_loc][vec_in_tile * 4], src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&sB[buf][kt_loc][nt_loc][vec_in_tile * 4]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }

        cp_commit();
    };

    const int preload = (nst < (STAGES - 1)) ? nst : (STAGES - 1);
    for (int i = 0; i < preload; ++i) {
        load_stage(i, st_beg + i);
    }

    float acc[BM_TILES][2][4] = {};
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
            load_stage(lst + (STAGES - 1), st_beg + lst + (STAGES - 1));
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
                const int kt_glb = (st_beg + pf_st) * kSlabTiles + kt_loc;
                const int nt_glb = n_tile_base + nt_loc;
                if (kt_glb < (K >> 4) && nt_glb < n_tiles) {
                    const uint32_t* tile = streams
                        + static_cast<size_t>(kt_glb) * stride_k
                        + static_cast<size_t>(nt_glb) * kTileWords;
                    fitq_prefetch_l2(tail ? (tile + kTileWords - 4) : tile);
                }
            }
        }

        uint32_t w_cur = has_word ? sB[cur][0][wf][lane] : 0u;
        #pragma unroll
        for (int sub = 0; sub < kSlabTiles; ++sub) {
            const int k_off = sub * 16;
            unsigned a0[BM_TILES], a1[BM_TILES], a2[BM_TILES], a3[BM_TILES];
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                ldmatrix_x4(&sA[cur][a_row[mt]][(k_off + c_sub) ^ a_swz[mt]],
                            a0[mt], a1[mt], a2[mt], a3[mt]);
            }

            uint32_t w_next = 0u;
            if (sub + 1 < kSlabTiles && has_word) {
                w_next = sB[cur][sub + 1][wf][lane];
            }
            const uint32_t p0 = decode_step_meta<MODE>(w_cur, meta0);
            const uint32_t p1 = decode_step_meta<MODE>(w_cur, meta1);
            unsigned u00, u01, b00, b01, u10, u11, b10, b11;
            u8x4_to_f16x2_biased(p0, u00, u01);
            u8x4_to_f16x2_biased(p1, u10, u11);
            pack_mma_b_frag(u00, u01, gid, tid, b00, b01);
            pack_mma_b_frag(u10, u11, gid, tid, b10, b11);

            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                mma_m16n8k16_f16(
                    acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                    a0[mt], a1[mt], a2[mt], a3[mt], b00, b01
                );
                mma_m16n8k16_f16(
                    acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                    a0[mt], a1[mt], a2[mt], a3[mt], b10, b11
                );
            }
            w_cur = w_next;
        }
        __syncthreads();
    }

    const int col_base = n_tile_base * 16 + wf * 16 + tid * 2;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col0 = col_base + ni * 8;
        const int col1 = col0 + 1;
        float sc0 = 0.0f;
        float sc1 = 0.0f;
        if constexpr (SPLIT_K == 1) {
            sc0 = (col0 < N) ? (unit * __ldg(s_row + col0)) : 0.0f;
            sc1 = (col1 < N) ? (unit * __ldg(s_row + col1)) : 0.0f;
        }

        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = m_base + mt * 16 + gid;
            const int r1 = r0 + 8;
            if (r0 < M) {
                const size_t base = static_cast<size_t>(r0) * N;
                if constexpr (SPLIT_K > 1) {
                    const size_t off = static_cast<size_t>(kz) * M * N + base;
                    if (col0 < N) partial_out[off + col0] = acc[mt][ni][0];
                    if (col1 < N) partial_out[off + col1] = acc[mt][ni][1];
                } else {
                    const float sx = (1024.0f + Cfg::kCentre) * __ldg(sum_x + r0);
                    if (col0 < N) store_out(out, base + col0, (acc[mt][ni][0] - sx) * sc0);
                    if (col1 < N) store_out(out, base + col1, (acc[mt][ni][1] - sx) * sc1);
                }
            }
            if (r1 < M) {
                const size_t base = static_cast<size_t>(r1) * N;
                if constexpr (SPLIT_K > 1) {
                    const size_t off = static_cast<size_t>(kz) * M * N + base;
                    if (col0 < N) partial_out[off + col0] = acc[mt][ni][2];
                    if (col1 < N) partial_out[off + col1] = acc[mt][ni][3];
                } else {
                    const float sx = (1024.0f + Cfg::kCentre) * __ldg(sum_x + r1);
                    if (col0 < N) store_out(out, base + col0, (acc[mt][ni][2] - sx) * sc0);
                    if (col1 < N) store_out(out, base + col1, (acc[mt][ni][3] - sx) * sc1);
                }
            }
        }
    }
}

// Deterministic SPLIT_K reduction and factored-centre row-scale epilogue (no atomics).
template <int MODE, int SPLIT_K, typename OutT>
__global__ void __launch_bounds__(256)
fitq_splitk_reduce_kernel(
    const int M,
    const int N,
    const float unit,
    const float* __restrict__ s_row,
    const float* __restrict__ sum_x,
    const float* __restrict__ partial_out,
    OutT* __restrict__ out
) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (col >= N || row >= M) return;

    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col);
    float acc = partial_out[idx];

    #pragma unroll
    for (int kz = 1; kz < SPLIT_K; ++kz) {
        acc += partial_out[static_cast<size_t>(kz) * total + idx];
    }

    const float sx = (1024.0f + ModeCfg<MODE>::kCentre) * __ldg(sum_x + row);
    const float sc = unit * __ldg(s_row + col);
    store_out(out, idx, (acc - sx) * sc);
}

}  // namespace fitq2
