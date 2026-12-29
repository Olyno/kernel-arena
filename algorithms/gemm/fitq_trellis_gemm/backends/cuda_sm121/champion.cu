// SM121a host launcher for FITQ 2.0 LUT-free trellis GEMM (fq2, fq2p5, fq3).
// Includes wave-balanced BN_TILES/SPLIT_K dispatch, tiled prep_x_rot, and fused SwiGLU.
//
// Single-stream workspace contract: g_fitq_xh, g_fitq_ws, and g_fitq_pair_ws grow lazily
// on demand. Call fitq_trellis_ensure_workspace_cuda_launch() once before CUDA Graph
// capture or steady-state execution to prevent cudaMalloc/cudaFree during capture.

#include "fitq_dispatch.cuh"
#include "fitq_a8.cuh"

namespace {

static __half* g_fitq_xh = nullptr;
static size_t g_fitq_xh_cap = 0u;
static float* g_fitq_ws = nullptr;
static size_t g_fitq_ws_cap = 0u;
static float* g_fitq_pair_ws = nullptr;
static size_t g_fitq_pair_ws_cap = 0u;

template <typename T>
static bool fitq_ensure_buf(T*& ptr, size_t& cap, const size_t need) {
    if (need == 0u || (cap >= need && ptr != nullptr)) return true;
    if (ptr != nullptr) cudaFree(ptr);
    ptr = nullptr;
    if (cudaMalloc(&ptr, need * sizeof(T)) != cudaSuccess) {
        cap = 0u;
        (void)cudaGetLastError();
        return false;
    }
    cap = need;
    return true;
}

template <int MODE, typename OutT>
static cudaError_t fitq_dispatch_tc(
    const int M, const int N, const int K, const float unit,
    const bool is_rot, const int eff_block,
    const uint32_t* streams, const float* s_row,
    const float* in_scale, const float* signs, const float* x,
    OutT* out, cudaStream_t stream
) {
    const bool streams_ok = ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u);
    const bool x_ok = is_rot || ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool aligned_fast = streams_ok && x_ok;

    if (M >= 2 && (K & 63) == 0 && aligned_fast) {
        const fitq2::FitqTcCfg cfg = fitq2::fitq_select_tc_cfg(M, N, K, MODE, fitq2::fitq_sm_count());
        const size_t need_xh = static_cast<size_t>(M) * static_cast<size_t>(K);
        const size_t scratch_off = fitq2::fitq_align4_elems(static_cast<size_t>(M));
        const size_t part_sum_need = is_rot ? (static_cast<size_t>(M) * fitq2::fitq_prep_k_chunks(K)) : 0u;
        const size_t part_out_need = (cfg.split_k > 1)
            ? (static_cast<size_t>(cfg.split_k) * static_cast<size_t>(M) * static_cast<size_t>(N)) : 0u;
        const size_t tail_need = (part_sum_need > part_out_need) ? part_sum_need : part_out_need;

        if (fitq_ensure_buf(g_fitq_xh, g_fitq_xh_cap, need_xh) && fitq_ensure_buf(g_fitq_ws, g_fitq_ws_cap, scratch_off + tail_need)) {
            float* sum_x = g_fitq_ws;
            float* scratch = g_fitq_ws + scratch_off;
            cudaError_t prep_err = cudaSuccess;
            if (is_rot) {
                prep_err = fitq2::fitq_launch_prep_x_rot(M, K, eff_block, in_scale, signs, x, g_fitq_xh, sum_x, scratch, false, stream);
            } else {
                fitq2::fitq_prep_x_kernel<<<M, 256, 0, stream>>>(M, K, x, g_fitq_xh, sum_x);
                prep_err = cudaGetLastError();
            }
            if (prep_err != cudaSuccess) return prep_err;

            return fitq2::fitq_launch_tc_selected<MODE, OutT>(
                M, N, K, unit, cfg.bn_tiles, cfg.split_k,
                streams, s_row, g_fitq_xh, sum_x, (cfg.split_k > 1) ? scratch : nullptr, out, stream
            );
        }
    }

    return fitq2::fitq_launch_gemv_or_generic<MODE, OutT>(
        M, N, K, unit, is_rot, eff_block, aligned_fast, streams, s_row, in_scale, signs, x, out, stream
    );
}

template <int MODE, typename OutT>
static cudaError_t fitq_dispatch_swiglu(
    const int M, const int N, const int K, const float unit_g, const float unit_u,
    const bool is_rot, const int eff_block,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const float* in_scale_g, const float* signs_g,
    const float* in_scale_u, const float* signs_u,
    const float* x, OutT* out, cudaStream_t stream
) {
    const bool streams_ok = (((reinterpret_cast<uintptr_t>(streams_g) | reinterpret_cast<uintptr_t>(streams_u)) & 15u) == 0u);
    const bool x_ok = is_rot || ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool aligned_fast = streams_ok && x_ok;
    const bool shared_rot = !is_rot || (in_scale_g == in_scale_u && signs_g == signs_u);

    if (M >= 2 && (K & 63) == 0 && aligned_fast) {
        const size_t mk = static_cast<size_t>(M) * static_cast<size_t>(K);
        const size_t sum_off = fitq2::fitq_align4_elems(static_cast<size_t>(M));
        const size_t scratch_off = shared_rot ? sum_off : (2u * sum_off);
        const size_t need_xh = shared_rot ? mk : (2u * mk);
        const size_t part_sum_need = is_rot ? (static_cast<size_t>(M) * fitq2::fitq_prep_k_chunks(K)) : 0u;
        if (!fitq_ensure_buf(g_fitq_xh, g_fitq_xh_cap, need_xh) || !fitq_ensure_buf(g_fitq_ws, g_fitq_ws_cap, scratch_off + part_sum_need)) {
            return cudaErrorMemoryAllocation;
        }

        __half* xh_g = g_fitq_xh;
        __half* xh_u = shared_rot ? xh_g : (g_fitq_xh + mk);
        float* sum_g = g_fitq_ws;
        float* sum_u = shared_rot ? sum_g : (g_fitq_ws + sum_off);
        float* scratch = (part_sum_need > 0u) ? (g_fitq_ws + scratch_off) : nullptr;
        cudaError_t prep_err = cudaSuccess;
        if (is_rot) {
            prep_err = fitq2::fitq_launch_prep_x_rot(M, K, eff_block, in_scale_g, signs_g, x, xh_g, sum_g, scratch, false, stream);
            if (prep_err == cudaSuccess && !shared_rot) {
                prep_err = fitq2::fitq_launch_prep_x_rot(M, K, eff_block, in_scale_u, signs_u, x, xh_u, sum_u, scratch, false, stream);
            }
        } else {
            fitq2::fitq_prep_x_kernel<<<M, 256, 0, stream>>>(M, K, x, xh_g, sum_g);
            prep_err = cudaGetLastError();
        }
        if (prep_err != cudaSuccess) return prep_err;

        if (shared_rot) {
            return fitq2::fitq_launch_swiglu_tc<MODE, false, OutT>(M, N, K, unit_g, unit_u, streams_g, streams_u, s_row_g, s_row_u, xh_g, xh_g, sum_g, sum_g, out, stream);
        }
        return fitq2::fitq_launch_swiglu_tc<MODE, true, OutT>(M, N, K, unit_g, unit_u, streams_g, streams_u, s_row_g, s_row_u, xh_g, xh_u, sum_g, sum_u, out, stream);
    }

    // Distinct rotation parameters, M=1, or unaligned inputs: keep gate/up in a dedicated
    // pair buffer disjoint from g_fitq_ws so nested TC dispatches never alias or invalidate it.
    const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
    if (!fitq_ensure_buf(g_fitq_pair_ws, g_fitq_pair_ws_cap, 2u * mn)) return cudaErrorMemoryAllocation;

    float* gate_buf = g_fitq_pair_ws;
    float* up_buf = g_fitq_pair_ws + mn;
    const cudaError_t g_err = fitq_dispatch_tc<MODE, float>(
        M, N, K, unit_g, is_rot, eff_block, streams_g, s_row_g, in_scale_g, signs_g, x, gate_buf, stream
    );
    if (g_err != cudaSuccess) return g_err;

    const cudaError_t u_err = fitq_dispatch_tc<MODE, float>(
        M, N, K, unit_u, is_rot, eff_block, streams_u, s_row_u, in_scale_u, signs_u, x, up_buf, stream
    );
    if (u_err != cudaSuccess) return u_err;

    const dim3 grid_sw(static_cast<unsigned>((N + 255) / 256), static_cast<unsigned>(M));
    fitq2::fitq_swiglu_pair_kernel<OutT><<<grid_sw, 256, 0, stream>>>(M, N, gate_buf, up_buf, out);
    return cudaGetLastError();
}

template <typename OutT>
static cudaError_t fitq_launch_entry(
    const int M, const int N, const int K, const int mode, const float unit,
    const bool is_rot, const int block_size,
    const int32_t* streams, const float* s_row,
    const float* in_scale, const float* signs, const float* x,
    OutT* out, cudaStream_t stream
) {
    if (
        M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0
        || (is_rot && !fitq2::is_valid_rot_block_size(block_size))
        || streams == nullptr || s_row == nullptr || x == nullptr || out == nullptr
    ) {
        return cudaErrorInvalidValue;
    }

    const int eff_block = is_rot ? fitq2::effective_rot_block_size(K, block_size) : 1;
    const uint32_t* u_streams = reinterpret_cast<const uint32_t*>(streams);
    if (mode == fitq2::MODE_FQ2) return fitq_dispatch_tc<fitq2::MODE_FQ2>(M, N, K, unit, is_rot, eff_block, u_streams, s_row, in_scale, signs, x, out, stream);
    if (mode == fitq2::MODE_FQ2P5) return fitq_dispatch_tc<fitq2::MODE_FQ2P5>(M, N, K, unit, is_rot, eff_block, u_streams, s_row, in_scale, signs, x, out, stream);
    if (mode == fitq2::MODE_FQ3) return fitq_dispatch_tc<fitq2::MODE_FQ3>(M, N, K, unit, is_rot, eff_block, u_streams, s_row, in_scale, signs, x, out, stream);
    return cudaErrorInvalidValue;
}

template <typename OutT>
static cudaError_t fitq_launch_swiglu_entry(
    const int M, const int N, const int K, const int mode,
    const float unit_g, const float unit_u, const bool is_rot, const int block_size,
    const int32_t* streams_g, const int32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const float* in_scale_g, const float* signs_g,
    const float* in_scale_u, const float* signs_u,
    const float* x, OutT* out, cudaStream_t stream
) {
    if (
        M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0
        || (is_rot && !fitq2::is_valid_rot_block_size(block_size))
        || streams_g == nullptr || streams_u == nullptr
        || s_row_g == nullptr || s_row_u == nullptr || x == nullptr || out == nullptr
    ) {
        return cudaErrorInvalidValue;
    }

    const int eff_block = is_rot ? fitq2::effective_rot_block_size(K, block_size) : 1;
    const uint32_t* ug = reinterpret_cast<const uint32_t*>(streams_g);
    const uint32_t* uu = reinterpret_cast<const uint32_t*>(streams_u);
    if (mode == fitq2::MODE_FQ2) return fitq_dispatch_swiglu<fitq2::MODE_FQ2>(M, N, K, unit_g, unit_u, is_rot, eff_block, ug, uu, s_row_g, s_row_u, in_scale_g, signs_g, in_scale_u, signs_u, x, out, stream);
    if (mode == fitq2::MODE_FQ2P5) return fitq_dispatch_swiglu<fitq2::MODE_FQ2P5>(M, N, K, unit_g, unit_u, is_rot, eff_block, ug, uu, s_row_g, s_row_u, in_scale_g, signs_g, in_scale_u, signs_u, x, out, stream);
    if (mode == fitq2::MODE_FQ3) return fitq_dispatch_swiglu<fitq2::MODE_FQ3>(M, N, K, unit_g, unit_u, is_rot, eff_block, ug, uu, s_row_g, s_row_u, in_scale_g, signs_g, in_scale_u, signs_u, x, out, stream);
    return cudaErrorInvalidValue;
}

template <typename OutT>
static cudaError_t fitq_splitk_dispatch(
    const int M, const int N, const int K, const int mode, const float unit,
    const int bn_tiles, const int split_k, const int is_rot, const int block_size,
    const uint32_t* streams, const float* s_row,
    const float* in_scale, const float* signs, const float* x,
    OutT* out, cudaStream_t stream
) {
    const int eff_block = (is_rot != 0) ? fitq2::effective_rot_block_size(K, block_size) : 1;
    const size_t need_xh = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t scratch_off = fitq2::fitq_align4_elems(static_cast<size_t>(M));
    const size_t part_sum_need = (is_rot != 0) ? (static_cast<size_t>(M) * fitq2::fitq_prep_k_chunks(K)) : 0u;
    const size_t part_out_need = (split_k > 1) ? (static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(N)) : 0u;
    const size_t tail_need = (part_sum_need > part_out_need) ? part_sum_need : part_out_need;
    if (!fitq_ensure_buf(g_fitq_xh, g_fitq_xh_cap, need_xh) || !fitq_ensure_buf(g_fitq_ws, g_fitq_ws_cap, scratch_off + tail_need)) {
        return cudaErrorMemoryAllocation;
    }

    float* scratch = g_fitq_ws + scratch_off;
    cudaError_t prep_err = cudaSuccess;
    if (is_rot != 0) {
        prep_err = fitq2::fitq_launch_prep_x_rot(M, K, eff_block, in_scale, signs, x, g_fitq_xh, g_fitq_ws, scratch, false, stream);
    } else {
        fitq2::fitq_prep_x_kernel<<<M, 256, 0, stream>>>(M, K, x, g_fitq_xh, g_fitq_ws);
        prep_err = cudaGetLastError();
    }
    if (prep_err != cudaSuccess) return prep_err;

    float* part = (split_k > 1) ? scratch : nullptr;
    if (mode == fitq2::MODE_FQ2) return fitq2::fitq_launch_tc_selected<fitq2::MODE_FQ2, OutT>(M, N, K, unit, bn_tiles, split_k, streams, s_row, g_fitq_xh, g_fitq_ws, part, out, stream);
    if (mode == fitq2::MODE_FQ2P5) return fitq2::fitq_launch_tc_selected<fitq2::MODE_FQ2P5, OutT>(M, N, K, unit, bn_tiles, split_k, streams, s_row, g_fitq_xh, g_fitq_ws, part, out, stream);
    if (mode == fitq2::MODE_FQ3) return fitq2::fitq_launch_tc_selected<fitq2::MODE_FQ3, OutT>(M, N, K, unit, bn_tiles, split_k, streams, s_row, g_fitq_xh, g_fitq_ws, part, out, stream);
    return cudaErrorInvalidValue;
}

}  // namespace

extern "C" cudaError_t fitq_trellis_ensure_workspace_cuda_launch(
    const int max_m, const int max_n, const int max_k, const int max_split_k
) {
    if (max_m <= 0 || max_n <= 0 || max_k <= 0 || max_split_k <= 0) return cudaErrorInvalidValue;

    const size_t need_xh = 2u * static_cast<size_t>(max_m) * static_cast<size_t>(max_k);
    const size_t scratch_off = 2u * fitq2::fitq_align4_elems(static_cast<size_t>(max_m));
    const size_t part_sum_need = static_cast<size_t>(max_m) * static_cast<size_t>(fitq2::fitq_prep_k_chunks(max_k));
    const size_t part_out_need = (max_split_k > 1)
        ? (static_cast<size_t>(max_split_k) * static_cast<size_t>(max_m) * static_cast<size_t>(max_n)) : 0u;
    const size_t tail_need = (part_sum_need > part_out_need) ? part_sum_need : part_out_need;
    const size_t pair_need = 2u * static_cast<size_t>(max_m) * static_cast<size_t>(max_n);

    if (
        !fitq_ensure_buf(g_fitq_xh, g_fitq_xh_cap, need_xh)
        || !fitq_ensure_buf(g_fitq_ws, g_fitq_ws_cap, scratch_off + tail_need)
        || !fitq_ensure_buf(g_fitq_pair_ws, g_fitq_pair_ws_cap, pair_need)
    ) {
        return cudaErrorMemoryAllocation;
    }
    return cudaSuccess;
}

extern "C" void fitq_trellis_gemm_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit,
    const int32_t* streams, const float* s_row, const float* x, float* out, cudaStream_t stream
) {
    (void)fitq_launch_entry(M, N, K, mode, unit, false, 1, streams, s_row, nullptr, nullptr, x, out, stream);
}

extern "C" void fitq_trellis_gemm_bf16_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit,
    const int32_t* streams, const float* s_row, const float* x, __nv_bfloat16* out, cudaStream_t stream
) {
    (void)fitq_launch_entry(M, N, K, mode, unit, false, 1, streams, s_row, nullptr, nullptr, x, out, stream);
}

extern "C" cudaError_t fitq_trellis_gemm_rot_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit, const int block_size,
    const int32_t* streams, const float* s_row, const float* in_scale, const float* signs,
    const float* x, float* out, cudaStream_t stream
) {
    return fitq_launch_entry(M, N, K, mode, unit, true, block_size, streams, s_row, in_scale, signs, x, out, stream);
}

extern "C" cudaError_t fitq_trellis_gemm_rot_bf16_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit, const int block_size,
    const int32_t* streams, const float* s_row, const float* in_scale, const float* signs,
    const float* x, __nv_bfloat16* out, cudaStream_t stream
) {
    return fitq_launch_entry(M, N, K, mode, unit, true, block_size, streams, s_row, in_scale, signs, x, out, stream);
}

extern "C" cudaError_t fitq_trellis_gemm_swiglu_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit_g, const float unit_u,
    const int32_t* streams_g, const int32_t* streams_u, const float* s_row_g, const float* s_row_u,
    const float* x, float* out, cudaStream_t stream
) {
    return fitq_launch_swiglu_entry(M, N, K, mode, unit_g, unit_u, false, 1, streams_g, streams_u, s_row_g, s_row_u, nullptr, nullptr, nullptr, nullptr, x, out, stream);
}

extern "C" cudaError_t fitq_trellis_gemm_swiglu_bf16_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit_g, const float unit_u,
    const int32_t* streams_g, const int32_t* streams_u, const float* s_row_g, const float* s_row_u,
    const float* x, __nv_bfloat16* out, cudaStream_t stream
) {
    return fitq_launch_swiglu_entry(M, N, K, mode, unit_g, unit_u, false, 1, streams_g, streams_u, s_row_g, s_row_u, nullptr, nullptr, nullptr, nullptr, x, out, stream);
}

extern "C" cudaError_t fitq_trellis_gemm_swiglu_rot_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit_g, const float unit_u,
    const int block_size, const int32_t* streams_g, const int32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const float* in_scale_g, const float* signs_g, const float* in_scale_u, const float* signs_u,
    const float* x, float* out, cudaStream_t stream
) {
    return fitq_launch_swiglu_entry(M, N, K, mode, unit_g, unit_u, true, block_size, streams_g, streams_u, s_row_g, s_row_u, in_scale_g, signs_g, in_scale_u, signs_u, x, out, stream);
}

extern "C" cudaError_t fitq_trellis_gemm_swiglu_rot_bf16_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit_g, const float unit_u,
    const int block_size, const int32_t* streams_g, const int32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const float* in_scale_g, const float* signs_g, const float* in_scale_u, const float* signs_u,
    const float* x, __nv_bfloat16* out, cudaStream_t stream
) {
    return fitq_launch_swiglu_entry(M, N, K, mode, unit_g, unit_u, true, block_size, streams_g, streams_u, s_row_g, s_row_u, in_scale_g, signs_g, in_scale_u, signs_u, x, out, stream);
}

extern "C" cudaError_t fitq_trellis_gemm_splitk_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit,
    const int bn_tiles, const int split_k, const int is_rot, const int block_size,
    const int32_t* streams, const float* s_row, const float* in_scale, const float* signs,
    const float* x, void* out, const int bf16_out, cudaStream_t stream
) {
    if (
        M < 2 || M > 32 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0
        || (bn_tiles != 2 && bn_tiles != 4) || (split_k != 1 && split_k != 2 && split_k != 4)
        || (K >> 6) < split_k || (is_rot != 0 && !fitq2::is_valid_rot_block_size(block_size))
        || streams == nullptr || s_row == nullptr || x == nullptr || out == nullptr
        || ((reinterpret_cast<uintptr_t>(streams) & 15u) != 0u)
        || (is_rot == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) != 0u)
    ) {
        return cudaErrorInvalidValue;
    }

    const uint32_t* u_streams = reinterpret_cast<const uint32_t*>(streams);
    if (bf16_out != 0) {
        return fitq_splitk_dispatch(M, N, K, mode, unit, bn_tiles, split_k, is_rot, block_size, u_streams, s_row, in_scale, signs, x, reinterpret_cast<__nv_bfloat16*>(out), stream);
    }
    return fitq_splitk_dispatch(M, N, K, mode, unit, bn_tiles, split_k, is_rot, block_size, u_streams, s_row, in_scale, signs, x, reinterpret_cast<float*>(out), stream);
}

extern "C" cudaError_t fitq_trellis_prep_x_rot_cuda_launch(
    const int M, const int K, const int block_size,
    const float* in_scale, const float* signs, const float* x,
    __half* x_h, float* sum_x, const int use_tiled, cudaStream_t stream
) {
    if (
        M <= 0 || K <= 0 || (K & 15) != 0 || !fitq2::is_valid_rot_block_size(block_size)
        || x == nullptr || x_h == nullptr || sum_x == nullptr
    ) {
        return cudaErrorInvalidValue;
    }

    const int eff_block = fitq2::effective_rot_block_size(K, block_size);
    float* part = nullptr;
    if (use_tiled != 0) {
        const size_t part_need = static_cast<size_t>(M) * static_cast<size_t>(fitq2::fitq_prep_k_chunks(K));
        if (!fitq_ensure_buf(g_fitq_ws, g_fitq_ws_cap, part_need)) return cudaErrorMemoryAllocation;
        part = g_fitq_ws;
    }
    return fitq2::fitq_launch_prep_x_rot(M, K, eff_block, in_scale, signs, x, x_h, sum_x, part, use_tiled != 0, stream);
}

extern "C" cudaError_t fitq_trellis_gemm_a8_cuda_launch(
    const int M, const int N, const int K, const int mode, const float unit,
    const int rot_in, const int rot_out, const int a8_block_size,
    const int32_t* streams, const float* s_row, const uint32_t* in_signs, const uint32_t* out_signs,
    const float* x, float* out, cudaStream_t stream
) {
    return fitq2::fitq_a8_launch(M, N, K, mode, unit, rot_in, rot_out, a8_block_size, streams, s_row, in_signs, out_signs, x, out, stream);
}
