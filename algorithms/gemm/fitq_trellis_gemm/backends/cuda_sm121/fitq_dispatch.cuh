#pragma once

// Geometry-only wave-balancing dispatch helpers for SM121a FITQ 2.0 TC GEMM.
// Selects (bn_tiles, split_k) strictly from (M, N, K, mode, sm_count) without
// referencing any model names or hardcoded layer dimensions.

#include <atomic>

#include "fitq_decode.cuh"
#include "fitq_gemm_swiglu.cuh"
#include "fitq_gemm_tc.cuh"
#include "fitq_gemv_gemm.cuh"
#include "fitq_rot_tiled.cuh"

namespace fitq2 {

struct FitqTcCfg {
    int bn_tiles;
    int split_k;
};

static inline int fitq_mode_words(const int mode) {
    return 16 + 4 * mode;
}

static inline int fitq_sm_count() {
    constexpr int kMaxDevices = 64;
    static std::atomic<int> cached_sms[kMaxDevices] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) return 48;

    const int cached = cached_sms[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;

    int sms = 0;
    if (
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess
        && sms > 0
    ) {
        cached_sms[dev].store(sms, std::memory_order_relaxed);
        return sms;
    }
    return 48;
}

static inline size_t fitq_align4_elems(const size_t count) {
    return (count + 3u) & ~static_cast<size_t>(3u);
}

static inline int fitq_prep_k_chunks(const int K) {
    return (K + PREP_ROT_CHUNK_ELEMS - 1) / PREP_ROT_CHUNK_ELEMS;
}

static inline float fitq_score_tc_cfg(
    const int n_tiles,
    const int total_st,
    const int m_rows,
    const int m_blocks,
    const int k_words,
    const int sm_count,
    const int bn_tiles,
    const int split_k
) {
    if (total_st < split_k || sm_count <= 0) return -1.0f;

    const int n_blocks = (n_tiles + bn_tiles - 1) / bn_tiles;
    const int ctas = n_blocks * m_blocks * split_k;
    const int waves = (ctas + sm_count - 1) / sm_count;
    const float wave_eff = static_cast<float>(ctas) / static_cast<float>(waves * sm_count);

    const double weight_bytes = static_cast<double>(n_tiles) * total_st * 4.0 * k_words * 4.0;
    double overhead = 0.0;
    double launch_pen = 0.0;
    if (split_k > 1) {
        const double partial_bytes = 2.0 * split_k * m_rows * (static_cast<double>(n_tiles) * 16.0) * 4.0;
        overhead = partial_bytes / (weight_bytes > 1.0 ? weight_bytes : 1.0);
        if (partial_bytes <= 2.0 * 1024.0 * 1024.0) overhead *= 0.35;
        launch_pen = (weight_bytes < 8.0e6) ? 0.04 : 0.015;
    }

    const double bn_pen = (bn_tiles == 2) ? 0.02 : 0.0;
    return static_cast<float>(wave_eff / (1.0 + overhead + launch_pen + bn_pen));
}

static inline FitqTcCfg fitq_select_tc_cfg(
    const int M,
    const int N,
    const int K,
    const int mode,
    const int sm_count
) {
    if (M > 32) return {4, 1};

    const int n_tiles = N >> 4;
    const int total_st = K >> 6;
    if (M <= 16) {
        // Empirical SM121a M<=16 wave rule: BN_TILES=4 preserves exact 3x128 B cache-line reads.
        const int n_blocks = (n_tiles + 3) / 4;
        if (n_blocks < sm_count && total_st >= 4) return {4, 4};
        if (total_st >= 2 && (n_blocks * 2) >= sm_count) return {4, 2};
        return {4, 1};
    }

    const int k_words = fitq_mode_words(mode);
    const int m_blocks = (M + 31) / 32;

    FitqTcCfg best = {4, 1};
    float best_score = fitq_score_tc_cfg(n_tiles, total_st, M, m_blocks, k_words, sm_count, 4, 1);

    constexpr int kBnCands[2] = {4, 2};
    constexpr int kSkCands[3] = {1, 2, 4};
    for (int bi = 0; bi < 2; ++bi) {
        for (int si = 0; si < 3; ++si) {
            const int bn = kBnCands[bi];
            const int sk = kSkCands[si];
            if (bn == 4 && sk == 1) continue;

            const float score = fitq_score_tc_cfg(n_tiles, total_st, M, m_blocks, k_words, sm_count, bn, sk);
            if (score > best_score) {
                best_score = score;
                best = {bn, sk};
            }
        }
    }
    return best;
}

static inline int fitq_select_swiglu_bn(const int M, const int N, const int sm_count) {
    if (sm_count <= 0) return 4;

    const int n_tiles = N >> 4;
    const int m_blocks = (M + 31) / 32;
    const int ctas4 = ((n_tiles + 3) / 4) * m_blocks;
    const int ctas2 = ((n_tiles + 1) / 2) * m_blocks;
    const int waves4 = (ctas4 + sm_count - 1) / sm_count;
    const int waves2 = (ctas2 + sm_count - 1) / sm_count;
    const float eff4 = static_cast<float>(ctas4) / static_cast<float>(waves4 * sm_count);
    const float eff2 = static_cast<float>(ctas2) / static_cast<float>(waves2 * sm_count);
    return (eff2 > eff4 + 0.05f) ? 2 : 4;
}

static inline cudaError_t fitq_launch_prep_x_rot(
    const int M, const int K, const int eff_block,
    const float* in_scale, const float* signs, const float* x,
    __half* x_h, float* sum_x, float* partial_sum_x,
    const bool force_tiled, cudaStream_t stream
) {
    const int k_chunks = fitq_prep_k_chunks(K);
    if ((force_tiled || k_chunks > 1) && k_chunks > 0 && k_chunks <= 65535 && partial_sum_x != nullptr) {
        const dim3 grid_prep(static_cast<unsigned>(M), static_cast<unsigned>(k_chunks));
        fitq_prep_x_rot_tiled_kernel<<<grid_prep, PREP_ROT_THREADS, 0, stream>>>(
            M, K, k_chunks, eff_block, in_scale, signs, x, x_h, partial_sum_x
        );
        const cudaError_t prep_err = cudaGetLastError();
        if (prep_err != cudaSuccess) return prep_err;

        const unsigned red_blocks = static_cast<unsigned>((M + PREP_ROT_WARPS - 1) / PREP_ROT_WARPS);
        fitq_reduce_sum_x_kernel<<<red_blocks, PREP_ROT_THREADS, 0, stream>>>(
            M, k_chunks, partial_sum_x, sum_x
        );
        return cudaGetLastError();
    }

    fitq_prep_x_rot_kernel<<<M, 256, 0, stream>>>(
        M, K, eff_block, in_scale, signs, x, x_h, sum_x
    );
    return cudaGetLastError();
}

template <int MODE, int BM_TILES, int BN_TILES, int STAGES, int SPLIT_K, typename OutT, int CACHE_HINT = 0>
static inline cudaError_t fitq_launch_tc_cfg(
    const int M, const int N, const int K, const float unit,
    const uint32_t* streams, const float* s_row, const __half* x_h,
    const float* sum_x, float* partial_out, OutT* out, cudaStream_t stream
) {
    const int n_blocks = ((N >> 4) + BN_TILES - 1) / BN_TILES;
    const int m_blocks = (M + BM_TILES * 16 - 1) / (BM_TILES * 16);
    const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks), static_cast<unsigned>(SPLIT_K));
    fitq_gemm_tc_kernel<MODE, BM_TILES, BN_TILES, STAGES, SPLIT_K, OutT, CACHE_HINT><<<grid, BN_TILES * 32, 0, stream>>>(
        M, N, K, unit, streams, s_row, x_h, sum_x, (SPLIT_K > 1) ? partial_out : nullptr, out
    );
    const cudaError_t gemm_err = cudaGetLastError();
    if (gemm_err != cudaSuccess) return gemm_err;

    if constexpr (SPLIT_K > 1) {
        const dim3 grid_red(static_cast<unsigned>((N + 255) / 256), static_cast<unsigned>(M));
        fitq_splitk_reduce_kernel<MODE, SPLIT_K, OutT><<<grid_red, 256, 0, stream>>>(
            M, N, unit, s_row, sum_x, partial_out, out
        );
        return cudaGetLastError();
    }
    return cudaSuccess;
}

template <int MODE, typename OutT>
static inline cudaError_t fitq_launch_tc_selected(
    const int M, const int N, const int K, const float unit,
    const int bn_tiles, const int split_k,
    const uint32_t* streams, const float* s_row, const __half* x_h,
    const float* sum_x, float* partial_out, OutT* out, cudaStream_t stream
) {
    if (M > 32) {
        return fitq_launch_tc_cfg<MODE, 4, 4, 2, 1, OutT>(
            M, N, K, unit, streams, s_row, x_h, sum_x, nullptr, out, stream
        );
    }

    if (M <= 16 && bn_tiles == 4) {
        if (split_k == 4) {
            return fitq_launch_tc_cfg<MODE, 1, 4, 3, 4, OutT, CACHE_HINT_EVICT_128B>(
                M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out, stream
            );
        } else if (split_k == 2) {
            return fitq_launch_tc_cfg<MODE, 1, 4, 3, 2, OutT, CACHE_HINT_EVICT_128B>(
                M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out, stream
            );
        }
        return fitq_launch_tc_cfg<MODE, 1, 4, 3, 1, OutT, CACHE_HINT_EVICT_128B>(
            M, N, K, unit, streams, s_row, x_h, sum_x, nullptr, out, stream
        );
    }

    if (bn_tiles == 2 && split_k == 4) {
        return fitq_launch_tc_cfg<MODE, 2, 2, 3, 4, OutT>(M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out, stream);
    } else if (bn_tiles == 2 && split_k == 2) {
        return fitq_launch_tc_cfg<MODE, 2, 2, 3, 2, OutT>(M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out, stream);
    } else if (bn_tiles == 2) {
        return fitq_launch_tc_cfg<MODE, 2, 2, 3, 1, OutT>(M, N, K, unit, streams, s_row, x_h, sum_x, nullptr, out, stream);
    } else if (split_k == 4) {
        return fitq_launch_tc_cfg<MODE, 2, 4, 3, 4, OutT>(M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out, stream);
    } else if (split_k == 2) {
        return fitq_launch_tc_cfg<MODE, 2, 4, 3, 2, OutT>(M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out, stream);
    }
    return fitq_launch_tc_cfg<MODE, 2, 4, 3, 1, OutT>(M, N, K, unit, streams, s_row, x_h, sum_x, nullptr, out, stream);
}

template <int MODE, typename OutT>
static inline cudaError_t fitq_launch_gemv_or_generic(
    const int M, const int N, const int K, const float unit,
    const bool is_rot, const int eff_block, const bool aligned_fast,
    const uint32_t* streams, const float* s_row,
    const float* in_scale, const float* signs, const float* x,
    OutT* out, cudaStream_t stream
) {
    const int n_tiles = N >> 4;
    if (M == 1 && (K & 63) == 0 && aligned_fast) {
        constexpr int kGemvWarps = 4;
        const dim3 grid(static_cast<unsigned>((n_tiles + kGemvWarps - 1) / kGemvWarps));
        if (is_rot) {
            fitq_gemv_m1_pipe_rot_kernel<MODE, kGemvWarps, 4, 3, OutT><<<grid, kGemvWarps * 32, 0, stream>>>(
                N, K, unit, eff_block, streams, s_row, in_scale, signs, x, out
            );
        } else {
            fitq_gemv_m1_pipe_kernel<MODE, kGemvWarps, 4, 3, OutT><<<grid, kGemvWarps * 32, 0, stream>>>(
                N, K, unit, streams, s_row, x, out
            );
        }
        return cudaGetLastError();
    }

    const dim3 grid(static_cast<unsigned>((n_tiles + 3) / 4), static_cast<unsigned>(M));
    if (is_rot) {
        fitq_gemm_generic_rot_kernel<MODE, OutT><<<grid, 128, 0, stream>>>(
            M, N, K, unit, eff_block, streams, s_row, in_scale, signs, x, out
        );
    } else {
        fitq_gemm_generic_kernel<MODE, OutT><<<grid, 128, 0, stream>>>(
            M, N, K, unit, streams, s_row, x, out
        );
    }
    return cudaGetLastError();
}

template <int MODE, bool DUAL_X, typename OutT>
static inline cudaError_t fitq_launch_swiglu_tc(
    const int M, const int N, const int K, const float unit_g, const float unit_u,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u,
    OutT* out, cudaStream_t stream
) {
    if (M <= 16) {
        constexpr int kM16Hint = DUAL_X ? CACHE_HINT_EVICT_128B : CACHE_HINT_EVICT_FIRST;
        const int n_blocks4 = ((N >> 4) + 3) / 4;
        const dim3 grid(static_cast<unsigned>(n_blocks4), 1u);
        fitq_gemm_tc_swiglu_kernel<MODE, 1, 4, 4, DUAL_X, OutT, kM16Hint><<<grid, 128, 0, stream>>>(
            M, N, K, unit_g, unit_u, streams_g, streams_u, s_row_g, s_row_u,
            x_h_g, x_h_u, sum_x_g, sum_x_u, out
        );
        return cudaGetLastError();
    }

    const int bn_tiles = fitq_select_swiglu_bn(M, N, fitq_sm_count());
    const int n_blocks = ((N >> 4) + bn_tiles - 1) / bn_tiles;

    constexpr int kDualStages = DUAL_X ? 2 : 3;
    const int m_blocks = (M + 31) / 32;
    const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks));
    if (bn_tiles == 2) {
        fitq_gemm_tc_swiglu_kernel<MODE, 2, 2, kDualStages, DUAL_X, OutT><<<grid, 64, 0, stream>>>(
            M, N, K, unit_g, unit_u, streams_g, streams_u, s_row_g, s_row_u,
            x_h_g, x_h_u, sum_x_g, sum_x_u, out
        );
    } else {
        fitq_gemm_tc_swiglu_kernel<MODE, 2, 4, kDualStages, DUAL_X, OutT><<<grid, 128, 0, stream>>>(
            M, N, K, unit_g, unit_u, streams_g, streams_u, s_row_g, s_row_u,
            x_h_g, x_h_u, sum_x_g, sum_x_u, out
        );
    }
    return cudaGetLastError();
}

}  // namespace fitq2
