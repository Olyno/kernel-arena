// Standalone SM121a cold-DRAM micro-sweep for M=16 FITQ 2.0 fq3 (mode=2) kernels.
// Sweeps (BM_TILES, BN_TILES, STAGES, SPLIT_K, CACHE_HINT) for both fused SwiGLU
// (DUAL_X=0/1) and single-projection TC GEMM with explicit 64 MiB L2 flush between runs.

#include "fitq_gemm_swiglu.cuh"
#include "fitq_gemm_tc.cuh"

#include <algorithm>
#include <vector>

namespace {

__global__ void fitq_l2_flush_kernel(uint4* __restrict__ buf, const size_t vec_count, const uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_count) {
        buf[idx] = make_uint4(seed, seed ^ static_cast<uint32_t>(idx), seed + 1u, seed + 2u);
    }
}

static float fitq_median_ms(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    const size_t mid = samples.size() >> 1;
    if (samples.size() & 1u) return samples[mid];
    return 0.5f * (samples[mid - 1] + samples[mid]);
}

template <typename LaunchFn>
static int fitq_time_cold_ms(
    uint4* flush_buf,
    const size_t flush_vecs,
    const int warmup,
    const int iters,
    LaunchFn&& launch_fn,
    float* out_ms,
    cudaStream_t stream
) {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
        if (ev0 != nullptr) cudaEventDestroy(ev0);
        if (ev1 != nullptr) cudaEventDestroy(ev1);
        return -1;
    }

    const int flush_blocks = static_cast<int>((flush_vecs + 255u) / 256u);
    for (int i = 0; i < warmup; ++i) {
        if (launch_fn(stream) != cudaSuccess) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return -2;
        }
    }
    cudaStreamSynchronize(stream);

    std::vector<float> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        fitq_l2_flush_kernel<<<flush_blocks, 256, 0, stream>>>(flush_buf, flush_vecs, static_cast<uint32_t>(i + 1));
        cudaEventRecord(ev0, stream);
        if (launch_fn(stream) != cudaSuccess) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return -3;
        }
        cudaEventRecord(ev1, stream);
        if (cudaEventSynchronize(ev1) != cudaSuccess) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return -4;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        samples.push_back(ms);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    *out_ms = fitq_median_ms(samples);
    return 0;
}

template <int BM_TILES, int BN_TILES, int STAGES, int SPLIT_K, int CACHE_HINT>
static cudaError_t fitq_run_tc_cfg(
    const int M, const int N, const int K, const float unit,
    const uint32_t* streams, const float* s_row, const __half* x_h,
    const float* sum_x, float* partial_out, float* out, cudaStream_t stream
) {
    const int n_blocks = ((N >> 4) + BN_TILES - 1) / BN_TILES;
    const int m_blocks = (M + BM_TILES * 16 - 1) / (BM_TILES * 16);
    const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks), static_cast<unsigned>(SPLIT_K));
    fitq2::fitq_gemm_tc_kernel<fitq2::MODE_FQ3, BM_TILES, BN_TILES, STAGES, SPLIT_K, float, CACHE_HINT>
        <<<grid, BN_TILES * 32, 0, stream>>>(
            M, N, K, unit, streams, s_row, x_h, sum_x, (SPLIT_K > 1) ? partial_out : nullptr, out
        );
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if constexpr (SPLIT_K > 1) {
        const dim3 grid_red(static_cast<unsigned>((N + 255) / 256), static_cast<unsigned>(M));
        fitq2::fitq_splitk_reduce_kernel<fitq2::MODE_FQ3, SPLIT_K, float>
            <<<grid_red, 256, 0, stream>>>(M, N, unit, s_row, sum_x, partial_out, out);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

template <int BN_TILES, int STAGES, bool DUAL_X, int CACHE_HINT>
static cudaError_t fitq_run_swiglu_cfg(
    const int M, const int N, const int K, const float unit,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u,
    float* out, cudaStream_t stream
) {
    const int n_blocks = ((N >> 4) + BN_TILES - 1) / BN_TILES;
    const dim3 grid(static_cast<unsigned>(n_blocks), 1u);
    fitq2::fitq_gemm_tc_swiglu_kernel<fitq2::MODE_FQ3, 1, BN_TILES, STAGES, DUAL_X, float, CACHE_HINT>
        <<<grid, BN_TILES * 32, 0, stream>>>(
            M, N, K, unit, unit, streams_g, streams_u, s_row_g, s_row_u,
            x_h_g, x_h_u, sum_x_g, sum_x_u, out
        );
    return cudaGetLastError();
}

static int fitq_dispatch_tc_sweep(
    const int bm, const int bn, const int st, const int sk, const int ch,
    const int M, const int N, const int K, const float unit,
    const uint32_t* streams, const float* s_row, const __half* x_h,
    const float* sum_x, float* partial_out, float* out, cudaStream_t stream
) {
#define FITQ_TRY_TC(BM, BN, ST, SK, CH) \
    if (bm == (BM) && bn == (BN) && st == (ST) && sk == (SK) && ch == (CH)) { \
        return (fitq_run_tc_cfg<BM, BN, ST, SK, CH>(M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out, stream) == cudaSuccess) ? 0 : 1; \
    }
    FITQ_TRY_TC(2, 2, 3, 1, 0) FITQ_TRY_TC(2, 2, 3, 2, 0) FITQ_TRY_TC(2, 2, 3, 4, 0)
    FITQ_TRY_TC(2, 4, 3, 1, 0) FITQ_TRY_TC(2, 4, 3, 2, 0) FITQ_TRY_TC(2, 4, 3, 4, 0)
    FITQ_TRY_TC(1, 2, 2, 1, 0) FITQ_TRY_TC(1, 2, 3, 1, 0) FITQ_TRY_TC(1, 2, 4, 1, 0)
    FITQ_TRY_TC(1, 2, 2, 2, 0) FITQ_TRY_TC(1, 2, 3, 2, 0) FITQ_TRY_TC(1, 2, 4, 2, 0)
    FITQ_TRY_TC(1, 2, 2, 4, 0) FITQ_TRY_TC(1, 2, 3, 4, 0) FITQ_TRY_TC(1, 2, 4, 4, 0)
    FITQ_TRY_TC(1, 2, 3, 8, 0)
    FITQ_TRY_TC(1, 4, 2, 1, 0) FITQ_TRY_TC(1, 4, 3, 1, 0) FITQ_TRY_TC(1, 4, 4, 1, 0)
    FITQ_TRY_TC(1, 4, 2, 2, 0) FITQ_TRY_TC(1, 4, 3, 2, 0) FITQ_TRY_TC(1, 4, 4, 2, 0)
    FITQ_TRY_TC(1, 4, 2, 4, 0) FITQ_TRY_TC(1, 4, 3, 4, 0) FITQ_TRY_TC(1, 4, 4, 4, 0)
    FITQ_TRY_TC(1, 4, 3, 8, 0)
    FITQ_TRY_TC(1, 2, 3, 1, 1) FITQ_TRY_TC(1, 2, 3, 2, 1) FITQ_TRY_TC(1, 2, 3, 4, 1)
    FITQ_TRY_TC(1, 4, 3, 1, 1) FITQ_TRY_TC(1, 4, 3, 2, 1) FITQ_TRY_TC(1, 4, 3, 4, 1)
    FITQ_TRY_TC(1, 2, 3, 1, 2) FITQ_TRY_TC(1, 2, 3, 2, 2) FITQ_TRY_TC(1, 2, 3, 4, 2)
    FITQ_TRY_TC(1, 4, 3, 1, 2) FITQ_TRY_TC(1, 4, 3, 2, 2) FITQ_TRY_TC(1, 4, 3, 4, 2)
    FITQ_TRY_TC(1, 2, 3, 1, 3) FITQ_TRY_TC(1, 2, 3, 2, 3) FITQ_TRY_TC(1, 2, 3, 4, 3)
    FITQ_TRY_TC(1, 4, 3, 1, 3) FITQ_TRY_TC(1, 4, 3, 2, 3) FITQ_TRY_TC(1, 4, 3, 4, 3)
    FITQ_TRY_TC(1, 4, 3, 8, 1) FITQ_TRY_TC(1, 4, 3, 8, 3)
    FITQ_TRY_TC(1, 2, 4, 2, 1) FITQ_TRY_TC(1, 2, 4, 4, 1) FITQ_TRY_TC(1, 4, 4, 2, 1) FITQ_TRY_TC(1, 4, 4, 4, 1)
#undef FITQ_TRY_TC
    return 2;
}

static int fitq_dispatch_swiglu_sweep(
    const int bn, const int st, const int dual_x, const int ch,
    const int M, const int N, const int K, const float unit,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u,
    float* out, cudaStream_t stream
) {
#define FITQ_TRY_SW(BN, ST, DX, CH) \
    if (bn == (BN) && st == (ST) && dual_x == ((DX) ? 1 : 0) && ch == (CH)) { \
        return (fitq_run_swiglu_cfg<BN, ST, DX, CH>(M, N, K, unit, streams_g, streams_u, s_row_g, s_row_u, x_h_g, x_h_u, sum_x_g, sum_x_u, out, stream) == cudaSuccess) ? 0 : 1; \
    }
    FITQ_TRY_SW(2, 2, true, 0) FITQ_TRY_SW(2, 3, true, 0) FITQ_TRY_SW(2, 4, true, 0)
    FITQ_TRY_SW(4, 2, true, 0) FITQ_TRY_SW(4, 3, true, 0) FITQ_TRY_SW(4, 4, true, 0)
    FITQ_TRY_SW(2, 3, true, 1) FITQ_TRY_SW(2, 3, true, 2) FITQ_TRY_SW(2, 3, true, 3)
    FITQ_TRY_SW(4, 3, true, 1) FITQ_TRY_SW(4, 3, true, 2) FITQ_TRY_SW(4, 3, true, 3)
    FITQ_TRY_SW(4, 2, true, 1) FITQ_TRY_SW(4, 4, true, 1) FITQ_TRY_SW(4, 2, true, 3) FITQ_TRY_SW(4, 4, true, 3)
    FITQ_TRY_SW(2, 2, false, 0) FITQ_TRY_SW(2, 3, false, 0) FITQ_TRY_SW(2, 4, false, 0)
    FITQ_TRY_SW(4, 2, false, 0) FITQ_TRY_SW(4, 3, false, 0) FITQ_TRY_SW(4, 4, false, 0)
    FITQ_TRY_SW(2, 3, false, 1) FITQ_TRY_SW(4, 3, false, 1)
    FITQ_TRY_SW(4, 3, false, 2) FITQ_TRY_SW(4, 3, false, 3) FITQ_TRY_SW(4, 4, false, 1)
#undef FITQ_TRY_SW
    return 2;
}

}  // namespace

extern "C" int fitq_m16_sweep_tc_ms(
    const int bm, const int bn, const int st, const int sk, const int ch,
    const int M, const int N, const int K, const float unit,
    const uint32_t* streams, const float* s_row, const __half* x_h,
    const float* sum_x, float* partial_out, float* out,
    uint4* flush_buf, const size_t flush_vecs,
    const int warmup, const int iters, float* out_ms, cudaStream_t stream
) {
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0 || !out_ms) return 2;
    auto fn = [&](cudaStream_t strm) -> cudaError_t {
        const int rc = fitq_dispatch_tc_sweep(bm, bn, st, sk, ch, M, N, K, unit, streams, s_row, x_h, sum_x, partial_out, out, strm);
        return (rc == 0) ? cudaSuccess : cudaErrorInvalidValue;
    };
    return fitq_time_cold_ms(flush_buf, flush_vecs, warmup, iters, fn, out_ms, stream);
}

extern "C" int fitq_m16_sweep_swiglu_ms(
    const int bn, const int st, const int dual_x, const int ch,
    const int M, const int N, const int K, const float unit,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u, float* out,
    uint4* flush_buf, const size_t flush_vecs,
    const int warmup, const int iters, float* out_ms, cudaStream_t stream
) {
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0 || !out_ms) return 2;
    auto fn = [&](cudaStream_t strm) -> cudaError_t {
        const int rc = fitq_dispatch_swiglu_sweep(bn, st, dual_x, ch, M, N, K, unit, streams_g, streams_u, s_row_g, s_row_u, x_h_g, x_h_u, sum_x_g, sum_x_u, out, strm);
        return (rc == 0) ? cudaSuccess : cudaErrorInvalidValue;
    };
    return fitq_time_cold_ms(flush_buf, flush_vecs, warmup, iters, fn, out_ms, stream);
}
