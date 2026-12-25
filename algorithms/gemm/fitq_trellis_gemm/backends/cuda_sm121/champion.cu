// SM121a host launcher for FITQ 2.0 LUT-free trellis GEMM (fq2, fq2p5, fq3).
// Exposes FP32/BF16 launch entry points plus fused FlatQuant + sign-Hadamard variants.

#include "fitq_gemv_gemm.cuh"
#include "fitq_rot_prologue.cuh"

namespace {

static __half* g_fitq_xh = nullptr;
static size_t g_fitq_xh_cap = 0u;
static float* g_fitq_ws = nullptr;
static size_t g_fitq_ws_cap = 0u;

static bool fitq_ensure_xh(const size_t need) {
    if (g_fitq_xh_cap >= need && g_fitq_xh != nullptr) return true;
    if (g_fitq_xh != nullptr) cudaFree(g_fitq_xh);
    g_fitq_xh = nullptr;
    if (cudaMalloc(&g_fitq_xh, need * sizeof(__half)) != cudaSuccess) {
        g_fitq_xh_cap = 0u;
        return false;
    }
    g_fitq_xh_cap = need;
    return true;
}

static bool fitq_ensure_ws(const size_t need) {
    if (g_fitq_ws_cap >= need && g_fitq_ws != nullptr) return true;
    if (g_fitq_ws != nullptr) cudaFree(g_fitq_ws);
    g_fitq_ws = nullptr;
    if (cudaMalloc(&g_fitq_ws, need * sizeof(float)) != cudaSuccess) {
        g_fitq_ws_cap = 0u;
        return false;
    }
    g_fitq_ws_cap = need;
    return true;
}

template <int MODE, typename OutT>
static void fitq_dispatch_mode(
    const int M,
    const int N,
    const int K,
    const float unit,
    const uint32_t* streams,
    const float* s_row,
    const float* x,
    OutT* out,
    cudaStream_t stream
) {
    const int n_tiles = N >> 4;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(streams)) & 15u) == 0u);

    if (M == 1 && (K & 63) == 0 && aligned16) {
        constexpr int kGemvWarps = 4;
        const dim3 grid(static_cast<unsigned>((n_tiles + kGemvWarps - 1) / kGemvWarps));
        fitq2::fitq_gemv_m1_pipe_kernel<MODE, kGemvWarps, 4, 3, OutT><<<grid, kGemvWarps * 32, 0, stream>>>(
            N, K, unit, streams, s_row, x, out
        );
        return;
    }

    if (M >= 2 && (K & 63) == 0 && aligned16) {
        const size_t need_xh = static_cast<size_t>(M) * K;
        if (fitq_ensure_xh(need_xh) && fitq_ensure_ws(static_cast<size_t>(M))) {
            float* sum_x = g_fitq_ws;
            fitq2::fitq_prep_x_kernel<<<M, 256, 0, stream>>>(M, K, x, g_fitq_xh, sum_x);

            constexpr int kBnTiles = 4;
            const int n_blocks = (n_tiles + kBnTiles - 1) / kBnTiles;
            if (M <= 32) {
                const int m_blocks = (M + 31) / 32;
                const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks));
                fitq2::fitq_gemm_tc_kernel<MODE, 2, kBnTiles, 3, 1, OutT><<<grid, kBnTiles * 32, 0, stream>>>(
                    M, N, K, unit, streams, s_row, g_fitq_xh, sum_x, nullptr, out
                );
            } else {
                const int m_blocks = (M + 63) / 64;
                const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks));
                fitq2::fitq_gemm_tc_kernel<MODE, 4, kBnTiles, 2, 1, OutT><<<grid, kBnTiles * 32, 0, stream>>>(
                    M, N, K, unit, streams, s_row, g_fitq_xh, sum_x, nullptr, out
                );
            }
            return;
        }
    }

    const dim3 grid(static_cast<unsigned>((n_tiles + 3) / 4), static_cast<unsigned>(M));
    fitq2::fitq_gemm_generic_kernel<MODE, OutT><<<grid, 128, 0, stream>>>(
        M, N, K, unit, streams, s_row, x, out
    );
}

template <typename OutT>
static void fitq_launch_common(
    const int M,
    const int N,
    const int K,
    const int mode,
    const float unit,
    const int32_t* streams,
    const float* s_row,
    const float* x,
    OutT* out,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0) return;
    const uint32_t* u_streams = reinterpret_cast<const uint32_t*>(streams);
    if (mode == fitq2::MODE_FQ2) {
        fitq_dispatch_mode<fitq2::MODE_FQ2>(M, N, K, unit, u_streams, s_row, x, out, stream);
    } else if (mode == fitq2::MODE_FQ2P5) {
        fitq_dispatch_mode<fitq2::MODE_FQ2P5>(M, N, K, unit, u_streams, s_row, x, out, stream);
    } else if (mode == fitq2::MODE_FQ3) {
        fitq_dispatch_mode<fitq2::MODE_FQ3>(M, N, K, unit, u_streams, s_row, x, out, stream);
    }
}

template <int MODE, typename OutT>
static cudaError_t fitq_dispatch_mode_rot(
    const int M,
    const int N,
    const int K,
    const float unit,
    const int eff_block,
    const uint32_t* streams,
    const float* s_row,
    const float* in_scale,
    const float* signs,
    const float* x,
    OutT* out,
    cudaStream_t stream
) {
    const int n_tiles = N >> 4;
    const bool streams_aligned16 = ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u);

    if (M == 1 && (K & 63) == 0 && streams_aligned16) {
        constexpr int kGemvWarps = 4;
        const dim3 grid(static_cast<unsigned>((n_tiles + kGemvWarps - 1) / kGemvWarps));
        fitq2::fitq_gemv_m1_pipe_rot_kernel<MODE, kGemvWarps, 4, 3, OutT><<<grid, kGemvWarps * 32, 0, stream>>>(
            N, K, unit, eff_block, streams, s_row, in_scale, signs, x, out
        );
        return cudaGetLastError();
    }

    if (M >= 2 && (K & 63) == 0 && streams_aligned16) {
        const size_t need_xh = static_cast<size_t>(M) * K;
        if (fitq_ensure_xh(need_xh) && fitq_ensure_ws(static_cast<size_t>(M))) {
            float* sum_x = g_fitq_ws;
            fitq2::fitq_prep_x_rot_kernel<<<M, 256, 0, stream>>>(
                M, K, eff_block, in_scale, signs, x, g_fitq_xh, sum_x
            );
            const cudaError_t prep_err = cudaGetLastError();
            if (prep_err != cudaSuccess) return prep_err;

            constexpr int kBnTiles = 4;
            const int n_blocks = (n_tiles + kBnTiles - 1) / kBnTiles;
            if (M <= 32) {
                const int m_blocks = (M + 31) / 32;
                const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks));
                fitq2::fitq_gemm_tc_kernel<MODE, 2, kBnTiles, 3, 1, OutT><<<grid, kBnTiles * 32, 0, stream>>>(
                    M, N, K, unit, streams, s_row, g_fitq_xh, sum_x, nullptr, out
                );
            } else {
                const int m_blocks = (M + 63) / 64;
                const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(m_blocks));
                fitq2::fitq_gemm_tc_kernel<MODE, 4, kBnTiles, 2, 1, OutT><<<grid, kBnTiles * 32, 0, stream>>>(
                    M, N, K, unit, streams, s_row, g_fitq_xh, sum_x, nullptr, out
                );
            }
            return cudaGetLastError();
        }
        // Clear handled workspace allocation error before launching workspace-free fallback.
        (void)cudaGetLastError();
    }

    const dim3 grid(static_cast<unsigned>((n_tiles + 3) / 4), static_cast<unsigned>(M));
    fitq2::fitq_gemm_generic_rot_kernel<MODE, OutT><<<grid, 128, 0, stream>>>(
        M, N, K, unit, eff_block, streams, s_row, in_scale, signs, x, out
    );
    return cudaGetLastError();
}

template <typename OutT>
static cudaError_t fitq_launch_common_rot(
    const int M,
    const int N,
    const int K,
    const int mode,
    const float unit,
    const int block_size,
    const int32_t* streams,
    const float* s_row,
    const float* in_scale,
    const float* signs,
    const float* x,
    OutT* out,
    cudaStream_t stream
) {
    if (
        M <= 0
        || N <= 0
        || K <= 0
        || (N & 15) != 0
        || (K & 15) != 0
        || !fitq2::is_valid_rot_block_size(block_size)
        || streams == nullptr
        || s_row == nullptr
        || x == nullptr
        || out == nullptr
    ) {
        return cudaErrorInvalidValue;
    }

    const int eff_block = fitq2::effective_rot_block_size(K, block_size);
    const uint32_t* u_streams = reinterpret_cast<const uint32_t*>(streams);
    if (mode == fitq2::MODE_FQ2) {
        return fitq_dispatch_mode_rot<fitq2::MODE_FQ2>(
            M, N, K, unit, eff_block, u_streams, s_row, in_scale, signs, x, out, stream
        );
    }

    if (mode == fitq2::MODE_FQ2P5) {
        return fitq_dispatch_mode_rot<fitq2::MODE_FQ2P5>(
            M, N, K, unit, eff_block, u_streams, s_row, in_scale, signs, x, out, stream
        );
    }

    if (mode == fitq2::MODE_FQ3) {
        return fitq_dispatch_mode_rot<fitq2::MODE_FQ3>(
            M, N, K, unit, eff_block, u_streams, s_row, in_scale, signs, x, out, stream
        );
    }
    return cudaErrorInvalidValue;
}

}  // namespace

extern "C" void fitq_trellis_gemm_cuda_launch(
    const int M,
    const int N,
    const int K,
    const int mode,
    const float unit,
    const int32_t* streams,
    const float* s_row,
    const float* x,
    float* out,
    cudaStream_t stream
) {
    fitq_launch_common(M, N, K, mode, unit, streams, s_row, x, out, stream);
}

extern "C" void fitq_trellis_gemm_bf16_cuda_launch(
    const int M,
    const int N,
    const int K,
    const int mode,
    const float unit,
    const int32_t* streams,
    const float* s_row,
    const float* x,
    __nv_bfloat16* out,
    cudaStream_t stream
) {
    fitq_launch_common(M, N, K, mode, unit, streams, s_row, x, out, stream);
}

extern "C" cudaError_t fitq_trellis_gemm_rot_cuda_launch(
    const int M,
    const int N,
    const int K,
    const int mode,
    const float unit,
    const int block_size,
    const int32_t* streams,
    const float* s_row,
    const float* in_scale,
    const float* signs,
    const float* x,
    float* out,
    cudaStream_t stream
) {
    return fitq_launch_common_rot(
        M, N, K, mode, unit, block_size, streams, s_row, in_scale, signs, x, out, stream
    );
}

extern "C" cudaError_t fitq_trellis_gemm_rot_bf16_cuda_launch(
    const int M,
    const int N,
    const int K,
    const int mode,
    const float unit,
    const int block_size,
    const int32_t* streams,
    const float* s_row,
    const float* in_scale,
    const float* signs,
    const float* x,
    __nv_bfloat16* out,
    cudaStream_t stream
) {
    return fitq_launch_common_rot(
        M, N, K, mode, unit, block_size, streams, s_row, in_scale, signs, x, out, stream
    );
}
