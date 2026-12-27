// Host C ABI and rotating-buffer benchmark driver for SM121a M=32 FITQ 2.0 (fq3).

#include "fitq2_m32_bw.h"

#include "../../../../../algorithms/gemm/fitq_trellis_gemm/backends/cuda_sm121/fitq_gemm_swiglu.cuh"
#include "../../../../../algorithms/gemm/fitq_trellis_gemm/backends/cuda_sm121/fitq_gemm_tc.cuh"
#include "fitq2_m32_swiglu.cuh"
#include "fitq2_m32_tc.cuh"

#include <stdint.h>

namespace {

static bool is_aligned16(const void* ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u; }
static bool valid_gemm_shape(const int M, const int N, const int K) { return M > 0 && M <= 256 && N > 0 && K > 0 && (N & 15) == 0 && (K & 63) == 0; }
static bool valid_swiglu_shape(const int M, const int N, const int K) { return M > 0 && M <= 256 && N > 0 && K > 0 && (N & 15) == 0 && (K & 63) == 0; }

static int query_sm_count() {
    static int cached_sm = 0;
    if (cached_sm > 0) return cached_sm;
    int dev = 0, sm = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) return cached_sm = sm;
    return 48;
}

static int prep_k_chunks(const int K) { return (K + fitq2::PREP_ROT_CHUNK_ELEMS - 1) / fitq2::PREP_ROT_CHUNK_ELEMS; }

static cudaError_t launch_scalar_reduce(
    const int M, const int N, const float unit, const int split_k,
    const float* s_row, const float* sum_x, const float* partial_out, float* out, cudaStream_t stream
) {
    const dim3 g(static_cast<unsigned>((N + 255) / 256), static_cast<unsigned>(M));
    if (split_k == 2) fitq2::fitq_splitk_reduce_kernel<fitq2::MODE_FQ3, 2, float><<<g, 256, 0, stream>>>(M, N, unit, s_row, sum_x, partial_out, out);
    else if (split_k == 3) fitq2::fitq_splitk_reduce_kernel<fitq2::MODE_FQ3, 3, float><<<g, 256, 0, stream>>>(M, N, unit, s_row, sum_x, partial_out, out);
    else if (split_k == 4) fitq2::fitq_splitk_reduce_kernel<fitq2::MODE_FQ3, 4, float><<<g, 256, 0, stream>>>(M, N, unit, s_row, sum_x, partial_out, out);
    else if (split_k == 6) fitq2::fitq_splitk_reduce_kernel<fitq2::MODE_FQ3, 6, float><<<g, 256, 0, stream>>>(M, N, unit, s_row, sum_x, partial_out, out);
    else if (split_k == 8) fitq2::fitq_splitk_reduce_kernel<fitq2::MODE_FQ3, 8, float><<<g, 256, 0, stream>>>(M, N, unit, s_row, sum_x, partial_out, out);
    else if (split_k == 12) fitq2::fitq_splitk_reduce_kernel<fitq2::MODE_FQ3, 12, float><<<g, 256, 0, stream>>>(M, N, unit, s_row, sum_x, partial_out, out);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

}  // namespace

extern "C" int fitq2_m32_select_split_k(
    const int n_tiles,
    const int total_st,
    const int bn_tiles,
    const int sm_count
) {
    if (n_tiles <= 0 || total_st <= 0 || bn_tiles <= 0 || sm_count <= 0) return 1;

    const int n_blocks = (n_tiles + bn_tiles - 1) / bn_tiles;
    const int cands[] = {1, 2, 3, 4, 6, 8, 12};
    int best_sk = 1;
    float best_score = -1.0f;

    for (int i = 0; i < 7; ++i) {
        const int sk = cands[i];
        if (sk > total_st) continue;
        if (n_blocks >= sm_count && sk > 6) continue;
        if (n_blocks >= sm_count / 2 && sk > 4 && total_st < 192) continue;

        const int ctas = n_blocks * sk;
        const int waves = (ctas + sm_count - 1) / sm_count;
        const float wave_eff = static_cast<float>(ctas) / static_cast<float>(waves * sm_count);
        const float k_balance = static_cast<float>(total_st / sk) / (static_cast<float>(total_st) / static_cast<float>(sk));
        const float split_pen = (sk == 1) ? 0.0f : (0.015f * static_cast<float>(sk - 1));
        const float tiny_n_bonus = (n_blocks < sm_count / 4 && ctas >= sm_count) ? 0.25f : 0.0f;
        const float score = (wave_eff * k_balance) + tiny_n_bonus - split_pen;
        if (score > best_score) {
            best_score = score;
            best_sk = sk;
        }
    }
    return best_sk;
}

extern "C" int fitq2_m32_select_swiglu_tile(
    const int M,
    const int N,
    const int dual_x,
    const int sm_count
) {
    if (M <= 0 || N <= 0 || sm_count <= 0) return (2 << 8) | 4;

    const int bm_tiles = (M > 32) ? 4 : 2;
    const int m_blocks = (M + bm_tiles * 16 - 1) / (bm_tiles * 16);
    const int n_tiles = (N + 15) / 16;
    const int n_blocks_bn8 = (n_tiles + 7) / 8;
    const int ctas_bn8 = n_blocks_bn8 * m_blocks;
    const int waves_bn8 = (ctas_bn8 + sm_count - 1) / sm_count;
    const float wave_eff_bn8 = static_cast<float>(ctas_bn8) / static_cast<float>(waves_bn8 * sm_count);

    // BN=8 halves activation SMEM traffic; prefer it when wave efficiency is high
    // or arithmetic intensity dominates tail waves (prefill M>=256 or M>=64 DUAL_X=1).
    int bn_tiles = 4;
    if (wave_eff_bn8 >= 0.90f || M >= 256 || (bm_tiles == 4 && dual_x != 0)) {
        bn_tiles = 8;
    }
    return (bm_tiles << 8) | bn_tiles;
}

extern "C" int fitq2_m32_swiglu_baseline_launch(
    const int M, const int N, const int K, const float unit_g, const float unit_u, const int dual_x,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u,
    float* out, cudaStream_t stream
) {
    if (!valid_swiglu_shape(M, N, K) || !is_aligned16(streams_g) || !is_aligned16(streams_u) || !out) return 2;

    const dim3 grid(static_cast<unsigned>(((N >> 4) + 3) / 4), static_cast<unsigned>((M + 31) / 32));
    if (dual_x != 0) {
        fitq2::fitq_gemm_tc_swiglu_kernel<fitq2::MODE_FQ3, 2, 4, 3, true, float, fitq2::CACHE_HINT_EVICT_128B>
            <<<grid, 128, 0, stream>>>(
                M, N, K, unit_g, unit_u, streams_g, streams_u, s_row_g, s_row_u,
                x_h_g, x_h_u, sum_x_g, sum_x_u, out
            );
    } else {
        fitq2::fitq_gemm_tc_swiglu_kernel<fitq2::MODE_FQ3, 2, 4, 3, false, float, fitq2::CACHE_HINT_EVICT_128B>
            <<<grid, 128, 0, stream>>>(
                M, N, K, unit_g, unit_u, streams_g, streams_u, s_row_g, s_row_u,
                x_h_g, x_h_g, sum_x_g, sum_x_g, out
            );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int fitq2_m32_swiglu_tile_launch(
    const int bm_tiles, const int bn_tiles,
    const int M, const int N, const int K, const float unit_g, const float unit_u, const int dual_x,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u,
    float* out, cudaStream_t stream
) {
    if (!valid_swiglu_shape(M, N, K) || !is_aligned16(streams_g) || !is_aligned16(streams_u) || !out) return 2;
    if ((bm_tiles != 2 && bm_tiles != 4) || (bn_tiles != 4 && bn_tiles != 8)) return 2;

    const int bm = bm_tiles * 16;
    const dim3 grid(static_cast<unsigned>(((N >> 4) + bn_tiles - 1) / bn_tiles), static_cast<unsigned>((M + bm - 1) / bm));
    if (bm_tiles == 2 && bn_tiles == 4) {
        fitq2_m32::launch_swiglu_dx<2, 4>(grid, M, N, K, unit_g, unit_u, dual_x, streams_g, streams_u, s_row_g, s_row_u, x_h_g, x_h_u, sum_x_g, sum_x_u, out, stream);
    } else if (bm_tiles == 2 && bn_tiles == 8) {
        fitq2_m32::launch_swiglu_dx<2, 8>(grid, M, N, K, unit_g, unit_u, dual_x, streams_g, streams_u, s_row_g, s_row_u, x_h_g, x_h_u, sum_x_g, sum_x_u, out, stream);
    } else if (bm_tiles == 4 && bn_tiles == 4) {
        fitq2_m32::launch_swiglu_dx<4, 4>(grid, M, N, K, unit_g, unit_u, dual_x, streams_g, streams_u, s_row_g, s_row_u, x_h_g, x_h_u, sum_x_g, sum_x_u, out, stream);
    } else {
        fitq2_m32::launch_swiglu_dx<4, 8>(grid, M, N, K, unit_g, unit_u, dual_x, streams_g, streams_u, s_row_g, s_row_u, x_h_g, x_h_u, sum_x_g, sum_x_u, out, stream);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int fitq2_m32_swiglu_opt_launch(
    const int M, const int N, const int K, const float unit_g, const float unit_u, const int dual_x,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u,
    float* out, cudaStream_t stream
) {
    const int packed = fitq2_m32_select_swiglu_tile(M, N, dual_x, query_sm_count());
    return fitq2_m32_swiglu_tile_launch(
        packed >> 8, packed & 0xFF, M, N, K, unit_g, unit_u, dual_x,
        streams_g, streams_u, s_row_g, s_row_u, x_h_g, x_h_u, sum_x_g, sum_x_u, out, stream
    );
}

extern "C" int fitq2_m32_tc_baseline_launch(
    const int M, const int N, const int K, const float unit, const int split_k,
    const uint32_t* streams, const float* s_row,
    const __half* x_h, const float* sum_x,
    float* partial_out, float* out, cudaStream_t stream
) {
    if (!valid_gemm_shape(M, N, K) || !is_aligned16(streams) || !out) return 2;
    if (split_k > 1 && !partial_out) return 2;

    const dim3 grid(static_cast<unsigned>(((N >> 4) + 3) / 4), static_cast<unsigned>((M + 31) / 32), static_cast<unsigned>(split_k));
    if (split_k == 1) {
        fitq2::fitq_gemm_tc_kernel<fitq2::MODE_FQ3, 2, 4, 3, 1, float, fitq2::CACHE_HINT_EVICT_128B>
            <<<grid, 128, 0, stream>>>(M, N, K, unit, streams, s_row, x_h, sum_x, nullptr, out);
    } else if (split_k == 2) {
        fitq2::fitq_gemm_tc_kernel<fitq2::MODE_FQ3, 2, 4, 3, 2, float, fitq2::CACHE_HINT_EVICT_128B>
            <<<grid, 128, 0, stream>>>(M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out);
    } else if (split_k == 4) {
        fitq2::fitq_gemm_tc_kernel<fitq2::MODE_FQ3, 2, 4, 3, 4, float, fitq2::CACHE_HINT_EVICT_128B>
            <<<grid, 128, 0, stream>>>(M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out);
    } else return 2;

    if (cudaGetLastError() != cudaSuccess) return 1;
    if (split_k == 1) return 0;
    return (launch_scalar_reduce(M, N, unit, split_k, s_row, sum_x, partial_out, out, stream) == cudaSuccess) ? 0 : 1;
}

extern "C" int fitq2_m32_select_proj_cfg(
    const int M, const int N, const int K, const int sm_count
) {
    if (M <= 0 || N <= 0 || K <= 0 || sm_count <= 0) return (2 << 16) | (4 << 8) | 1;
    const int n_tiles = (N + 15) / 16;
    const int total_st = K >> 6;
    const int nb4 = (n_tiles + 3) / 4;
    if (M > 32) {
        const int mb = (M + 63) / 64, c4 = nb4 * mb, c8 = ((n_tiles + 7) / 8) * mb;
        const float e4 = static_cast<float>(c4) / static_cast<float>(((c4 + sm_count - 1) / sm_count) * sm_count);
        const float e8 = static_cast<float>(c8) / static_cast<float>(((c8 + sm_count - 1) / sm_count) * sm_count);
        return (4 << 16) | (((e8 + 0.03f >= e4) ? 8 : 4) << 8) | 1;
    }
    if (M <= 16) {
        const int sk = (nb4 < sm_count && total_st >= 4) ? 4 : ((total_st >= 2 && nb4 * 2 >= sm_count) ? 2 : 1);
        return (1 << 16) | (4 << 8) | sk;
    }
    int sk = fitq2_m32_select_split_k(n_tiles, total_st, 4, sm_count);
    if (total_st >= 256 && nb4 >= sm_count / 2) sk = 12;
    else if (nb4 >= sm_count * 2 && total_st < 96) sk = 6;
    return (2 << 16) | (4 << 8) | sk;
}

extern "C" int fitq2_m32_tc_opt_launch(
    const int M, const int N, const int K, const float unit, const int split_k, const int use_atomic,
    const uint32_t* streams, const float* s_row,
    const __half* x_h, const float* sum_x,
    float* partial_out, float* out, cudaStream_t stream
) {
    if (!valid_gemm_shape(M, N, K) || split_k <= 0 || split_k > (K >> 6) || !is_aligned16(streams) || !out) return 2;
    if (use_atomic == 0 && split_k > 1 && !partial_out) return 2;
    if (use_atomic != 0 && split_k > 1) {
        if (cudaMemsetAsync(out, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float), stream) != cudaSuccess) return 1;
        fitq2_m32::launch_tc_ep<2, 4, 3, 1>(M, N, K, unit, split_k, streams, s_row, x_h, sum_x, nullptr, out, stream);
        return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
    }
    if (split_k == 1) {
        fitq2_m32::launch_tc_ep<2, 4, 3, 0>(M, N, K, unit, 1, streams, s_row, x_h, sum_x, nullptr, out, stream);
        return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
    }
    fitq2_m32::launch_tc_ep<2, 4, 3, 0>(M, N, K, unit, split_k, streams, s_row, x_h, sum_x, partial_out, out, stream);
    if (cudaGetLastError() != cudaSuccess) return 1;
    if ((N & 3) == 0 && is_aligned16(partial_out) && is_aligned16(s_row) && is_aligned16(out)) {
        const dim3 grid_red(static_cast<unsigned>(((N >> 2) + 255) / 256), static_cast<unsigned>(M));
        fitq2_m32::splitk_reduce_f4_rt_kernel<<<grid_red, 256, 0, stream>>>(M, N, unit, split_k, s_row, sum_x, partial_out, out);
        return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
    }
    return (launch_scalar_reduce(M, N, unit, split_k, s_row, sum_x, partial_out, out, stream) == cudaSuccess) ? 0 : 1;
}

extern "C" int fitq2_m32_tc_accum_opt_launch(
    const int M, const int N, const int K, const float unit, const int split_k,
    const uint32_t* streams, const float* s_row,
    const __half* x_h, const float* sum_x, float* out, cudaStream_t stream
) {
    if (!valid_gemm_shape(M, N, K) || split_k <= 0 || split_k > (K >> 6) || !is_aligned16(streams) || !out) return 2;
    if (M > 32) fitq2_m32::launch_tc_ep<4, 4, 2, 2>(M, N, K, unit, split_k, streams, s_row, x_h, sum_x, nullptr, out, stream);
    else if (M <= 16) fitq2_m32::launch_tc_ep<1, 4, 3, 2>(M, N, K, unit, split_k, streams, s_row, x_h, sum_x, nullptr, out, stream);
    else fitq2_m32::launch_tc_ep<2, 4, 3, 2>(M, N, K, unit, split_k, streams, s_row, x_h, sum_x, nullptr, out, stream);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int fitq2_m32_tc_proj_opt_launch(
    const int M, const int N, const int K, const float unit, const int use_accum,
    const uint32_t* streams, const float* s_row,
    const __half* x_h, const float* sum_x, float* partial_out, float* out, cudaStream_t stream
) {
    if (!valid_gemm_shape(M, N, K) || !is_aligned16(streams) || !out) return 2;
    const int cfg = fitq2_m32_select_proj_cfg(M, N, K, query_sm_count());
    const int bm = (cfg >> 16) & 0xFF;
    const int bn = (cfg >> 8) & 0xFF;
    const int sk = cfg & 0xFF;
    if (bm == 4) {
        if (use_accum != 0) {
            if (bn == 8) fitq2_m32::launch_tc_ep<4, 8, 2, 2>(M, N, K, unit, 1, streams, s_row, x_h, sum_x, nullptr, out, stream);
            else fitq2_m32::launch_tc_ep<4, 4, 2, 2>(M, N, K, unit, 1, streams, s_row, x_h, sum_x, nullptr, out, stream);
        } else if (bn == 8) fitq2_m32::launch_tc_ep<4, 8, 2, 0>(M, N, K, unit, 1, streams, s_row, x_h, sum_x, nullptr, out, stream);
        else fitq2_m32::launch_tc_ep<4, 4, 2, 0>(M, N, K, unit, 1, streams, s_row, x_h, sum_x, nullptr, out, stream);
        return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
    }
    if (use_accum != 0) return fitq2_m32_tc_accum_opt_launch(M, N, K, unit, sk, streams, s_row, x_h, sum_x, out, stream);
    return fitq2_m32_tc_opt_launch(M, N, K, unit, sk, 1, streams, s_row, x_h, sum_x, partial_out, out, stream);
}

extern "C" int fitq2_m32_prep_x_rot_baseline_launch(
    const int M, const int K, const int eff_block,
    const float* in_scale, const float* signs, const float* x,
    __half* x_h, float* partial_sum, float* sum_x, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || !x || !x_h || !partial_sum || !sum_x) return 2;

    const int kc = prep_k_chunks(K);
    fitq2::fitq_prep_x_rot_tiled_kernel<<<dim3(static_cast<unsigned>(M), static_cast<unsigned>(kc)), 256, 0, stream>>>(
        M, K, kc, eff_block, in_scale, signs, x, x_h, partial_sum
    );
    if (cudaGetLastError() != cudaSuccess) return 1;

    const unsigned red_blocks = static_cast<unsigned>((M + fitq2::PREP_ROT_WARPS - 1) / fitq2::PREP_ROT_WARPS);
    fitq2::fitq_reduce_sum_x_kernel<<<red_blocks, 256, 0, stream>>>(M, kc, partial_sum, sum_x);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int fitq2_m32_prep_x_rot_opt_launch(
    const int M, const int K, const int eff_block,
    const float* in_scale, const float* signs, const float* x,
    __half* x_h, float* partial_sum, unsigned int* counters, float* sum_x, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || !x || !x_h || !partial_sum || !counters || !sum_x) return 2;

    const int kc = prep_k_chunks(K);
    fitq2_m32::prep_x_rot_lastcta_kernel<<<dim3(static_cast<unsigned>(M), static_cast<unsigned>(kc)), 256, 0, stream>>>(
        M, K, kc, eff_block, in_scale, signs, x, x_h, partial_sum, counters, sum_x
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int fitq2_m32_bench_rotating_us(
    const int kind, const int M, const int N, const int K,
    const int split_k, const int use_atomic, const int dual_x,
    const int n_bufs, uint32_t* const* weight_ptrs, const uint32_t* weight_u_off_words,
    const float* s_row, const __half* x_h_g, const __half* x_h_u,
    const float* sum_x, const float* x_f32, float* partial_out,
    unsigned int* counters, float* out,
    const int warmup, const int iters, float* out_us, cudaStream_t stream
) {
    if (n_bufs <= 0 || iters <= 0 || !out_us) return 2;
    const auto run_once = [&](const int bi) -> int {
        const uint32_t* wg = weight_ptrs[bi];
        const uint32_t* wu = weight_u_off_words ? (wg + *weight_u_off_words) : wg;
        constexpr float kUnit = 0.14904826879501343f;
        switch (kind) {
            case 0: return fitq2_m32_swiglu_baseline_launch(M, N, K, kUnit, kUnit, dual_x, wg, wu, s_row, s_row, x_h_g, x_h_u, sum_x, sum_x, out, stream);
            case 1: return fitq2_m32_swiglu_opt_launch(M, N, K, kUnit, kUnit, dual_x, wg, wu, s_row, s_row, x_h_g, x_h_u, sum_x, sum_x, out, stream);
            case 2: return fitq2_m32_tc_baseline_launch(M, N, K, kUnit, split_k, wg, s_row, x_h_g, sum_x, partial_out, out, stream);
            case 3: return fitq2_m32_tc_opt_launch(M, N, K, kUnit, split_k, use_atomic, wg, s_row, x_h_g, sum_x, partial_out, out, stream);
            case 4: return fitq2_m32_prep_x_rot_baseline_launch(M, K, 128, nullptr, nullptr, x_f32, const_cast<__half*>(x_h_g), partial_out, const_cast<float*>(sum_x), stream);
            case 5: return fitq2_m32_prep_x_rot_opt_launch(M, K, 128, nullptr, nullptr, x_f32, const_cast<__half*>(x_h_g), partial_out, counters, const_cast<float*>(sum_x), stream);
            case 6: return fitq2_m32_tc_proj_opt_launch(M, N, K, kUnit, use_atomic, wg, s_row, x_h_g, sum_x, partial_out, out, stream);
            default: return 2;
        }
    };

    for (int i = 0; i < warmup; ++i) {
        if (run_once(i % n_bufs) != 0) return 1;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return 1;

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        return 1;
    }

    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        if (run_once(i % n_bufs) != 0) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return 1;
        }
    }
    cudaEventRecord(ev1, stream);
    const cudaError_t sync_err = cudaEventSynchronize(ev1);
    float ms = 0.0f;
    if (sync_err == cudaSuccess) cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (sync_err != cudaSuccess) return 1;

    *out_us = (ms * 1000.0f) / static_cast<float>(iters);
    return 0;
}
