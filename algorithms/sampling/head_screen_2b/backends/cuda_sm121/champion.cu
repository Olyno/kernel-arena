// SPDX-License-Identifier: Apache-2.0
// SM121a host launcher for split-bitplane 2-bit LM head screener + exact NVFP4 rescore.
// Modes: 0=full NVFP4 exact baseline, 1=full 2-bit screen, 2=2-stage cascaded screen,
// 3=certified exact mode 1 (TC fallback), 4=certified exact mode 2 (TC fallback),
// 5=certified exact top-1 (Cauchy-Schwarz per-row residual norm + TC fallback).
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "head_screen_helpers.cuh"
#include "head_screen_baseline.cuh"
#include "head_screen_kernels.cuh"
#include "head_screen_stages.cuh"
#include "head_screen_v2.cuh"
#include "head_screen_v2_launch.cuh"

namespace {

static uint8_t* g_hs_ws = nullptr;
static size_t g_hs_ws_cap = 0u;

static size_t hs_align256(const size_t bytes) {
    return (bytes + 255u) & ~static_cast<size_t>(255u);
}

static uint8_t* hs_ensure_ws(const size_t need) {
    if (need <= g_hs_ws_cap && g_hs_ws != nullptr) return g_hs_ws;

    if (g_hs_ws != nullptr) cudaFree(g_hs_ws);
    size_t cap = (need < 1024u * 1024u) ? (1024u * 1024u) : need;
    if (cudaMalloc(&g_hs_ws, cap) != cudaSuccess) {
        g_hs_ws = nullptr;
        g_hs_ws_cap = 0u;
        return nullptr;
    }

    g_hs_ws_cap = cap;
    return g_hs_ws;
}

template <bool USE_MAG>
static void hs_launch_bp_screen(
    const int M,
    const int V,
    const int K,
    const uint32_t c0_splat,
    const uint32_t d_mag,
    const float s1_mul,
    const int8_t* qx,
    const float* s_x,
    const uint8_t* plane_sign,
    const uint8_t* plane_mag,
    const float* row_scale,
    uint16_t* scores_ord,
    cudaStream_t stream
) {
    if (M == 1) {
        int nblk = (V + 15) / 16;
        if (nblk > 1536) nblk = 1536;
        hs_bp_screen_m1_k<USE_MAG><<<nblk, 256, 0, stream>>>(
            V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord
        );
        return;
    }

    if (M <= 8 || (K & 255) != 0) {
        int nblk = (V + kHsWarps - 1) / kHsWarps;
        if (nblk > 384) nblk = 384;
        if (M <= 4) {
            hs_bp_screen_dp4a_k<4, USE_MAG><<<nblk, kHsThreads, 0, stream>>>(
                M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord
            );
        } else {
            hs_bp_screen_dp4a_k<8, USE_MAG><<<nblk, kHsThreads, 0, stream>>>(
                M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord
            );
        }
        return;
    }

    const int nblk = (V + 63) / 64;
    if (M <= 16) {
        hs_bp_screen_tc_k<2, USE_MAG><<<nblk, 128, 0, stream>>>(
            M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord
        );
    } else if (M <= 32) {
        hs_bp_screen_tc_k<4, USE_MAG><<<nblk, 128, 0, stream>>>(
            M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord
        );
    } else {
        hs_bp_screen_tc_k<8, USE_MAG><<<nblk, 128, 0, stream>>>(
            M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord
        );
    }
}

static void hs_launch_nvfp4_exact_f32(
    const int M,
    const int V,
    const int K,
    const float scale2,
    const float* x,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    const uint8_t* row_mask,
    float* scores_f32,
    cudaStream_t stream
) {
    int nblk = (V + kHsWarps - 1) / kHsWarps;
    if (nblk > 384) nblk = 384;
    if (M <= 1) {
        hs_nvfp4_full_f32_k<1, float><<<nblk, kHsThreads, 0, stream>>>(
            M, V, K, scale2, x, w_packed, w_scales, row_mask, scores_f32
        );
    } else if (M <= 4) {
        hs_nvfp4_full_f32_k<4, float><<<nblk, kHsThreads, 0, stream>>>(
            M, V, K, scale2, x, w_packed, w_scales, row_mask, scores_f32
        );
    } else if (M <= 8) {
        hs_nvfp4_full_f32_k<8, float><<<nblk, kHsThreads, 0, stream>>>(
            M, V, K, scale2, x, w_packed, w_scales, row_mask, scores_f32
        );
    } else if (M <= 16) {
        hs_nvfp4_full_f32_k<16, float><<<nblk, kHsThreads, 0, stream>>>(
            M, V, K, scale2, x, w_packed, w_scales, row_mask, scores_f32
        );
    } else if (M <= 32) {
        hs_nvfp4_full_f32_k<32, float><<<nblk, kHsThreads, 0, stream>>>(
            M, V, K, scale2, x, w_packed, w_scales, row_mask, scores_f32
        );
    } else {
        hs_nvfp4_full_f32_k<64, float, 1><<<nblk, kHsThreads, 0, stream>>>(
            M, V, K, scale2, x, w_packed, w_scales, row_mask, scores_f32
        );
    }
}

static void hs_launch_nvfp4_tc(
    const int M,
    const int V,
    const int K,
    const float scale2,
    const float* x,
    const __nv_bfloat16* bx,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    const uint8_t* fb_flags,
    const int32_t* fb_count,
    float* scores_f32,
    cudaStream_t stream
) {
    if (M <= 4) {
        hs_launch_nvfp4_exact_f32(M, V, K, scale2, x, w_packed, w_scales, fb_flags, scores_f32, stream);
        return;
    }

    const int nblk = (V + 63) / 64;
    if (M <= 8) {
        hs_nvfp4_full_tc_k<1, false><<<nblk, 128, 0, stream>>>(M, V, K, scale2, bx, w_packed, w_scales, nullptr, nullptr, scores_f32);
    } else if (M <= 16) {
        hs_nvfp4_full_tc_k<2, false><<<nblk, 128, 0, stream>>>(M, V, K, scale2, bx, w_packed, w_scales, nullptr, nullptr, scores_f32);
    } else if (M <= 32) {
        hs_nvfp4_full_tc_k<4, false><<<nblk, 128, 0, stream>>>(M, V, K, scale2, bx, w_packed, w_scales, nullptr, nullptr, scores_f32);
    } else {
        hs_nvfp4_full_tc_k<8, false><<<nblk, 128, 0, stream>>>(M, V, K, scale2, bx, w_packed, w_scales, nullptr, nullptr, scores_f32);
    }
}

static void hs_launch_cert_top1_raw(
    const int M, const int V, const int K, const int G,
    const uint32_t c0_splat, const uint32_t d_mag,
    const int8_t* qx, const float* s_x, const float* x_norm, const float* err_x,
    const uint8_t* plane_sign, const uint8_t* plane_mag,
    const float* row_scale, const float* row_norm, const float* row_err_2b,
    HsTop1Entry* g_top1, cudaStream_t stream
) {
    for (int r_base = 0; r_base < M; r_base += 4) {
        hs_cert_top1_raw_k<4><<<G, kHsThreads, 0, stream>>>(
            M, V, K, r_base, c0_splat, d_mag, qx, s_x, x_norm, err_x,
            plane_sign, plane_mag, row_scale, row_norm, row_err_2b, g_top1
        );
    }
}

}  // namespace

extern "C" size_t head_screen_2b_workspace_bytes(
    const int M,
    const int V,
    const int K,
    const int k_rescore,
    const int stage1_k
) {
    if (M <= 0 || V <= 0 || K <= 0 || k_rescore <= 0) return 0u;

    const int eff_c1 = (stage1_k > k_rescore) ? stage1_k : k_rescore;
    size_t total = 0u;
    total += hs_align256(static_cast<size_t>(M) * static_cast<size_t>(K));
    total += hs_align256(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__nv_bfloat16));
    total += hs_align256(static_cast<size_t>(M) * sizeof(float)) * 3u;
    total += hs_align256(static_cast<size_t>(M) * static_cast<size_t>(V) * sizeof(float));
    total += hs_align256(static_cast<size_t>(M) * static_cast<size_t>(V) * sizeof(uint16_t));
    total += hs_align256(static_cast<size_t>(M) * static_cast<size_t>(eff_c1) * sizeof(uint16_t));
    total += hs_align256(static_cast<size_t>(M) * static_cast<size_t>(eff_c1) * sizeof(int32_t));
    total += hs_align256(static_cast<size_t>(M) * static_cast<size_t>(k_rescore) * sizeof(int32_t));
    total += hs_align256(static_cast<size_t>(M) * 512u * sizeof(int32_t));
    total += hs_align256(static_cast<size_t>(M) * 512u * sizeof(float));
    total += hs_align256(static_cast<size_t>(kHsV2GridDefault) * M * sizeof(HsTop1Entry));
    total += hs_align256(static_cast<size_t>(M) * sizeof(uint16_t)) * 2u;
    total += hs_align256(static_cast<size_t>(M) * sizeof(uint8_t));
    total += hs_align256(sizeof(float)) * 3u + hs_align256(sizeof(int32_t));
    return total;
}

extern "C" void head_screen_2b_cuda_launch_ex(
    const int M, const int V, const int K, const int k_rescore, const int mode, const int stage1_k,
    const float scale2, const int c0_int, const int c1_int,
    const float* x, const uint8_t* w_packed, const uint8_t* w_scales,
    const uint8_t* plane_sign, const uint8_t* plane_mag,
    const float* row_scale, const float* row_norm, const float* row_err_2b, const float* row_err_1b,
    int32_t* out_ids, float* out_vals, int32_t* out_fallback_count,
    void* ws, const size_t ws_bytes, cudaStream_t stream
) {
    if (M <= 0 || V <= 0 || K <= 0 || k_rescore <= 0 || M > kHsMaxM || k_rescore > kHsMaxRescore || (K & 127) != 0) return;

    const int eff_k = (k_rescore < V) ? k_rescore : V;
    const int eff_c1 = (stage1_k > eff_k && stage1_k < V) ? stage1_k : ((eff_k < V) ? eff_k : V);
    const size_t need = head_screen_2b_workspace_bytes(M, V, K, eff_k, eff_c1);
    uint8_t* base = (ws != nullptr && ws_bytes >= need) ? static_cast<uint8_t*>(ws) : hs_ensure_ws(need);
    if (base == nullptr) return;

    size_t off = 0u;
    int8_t* qx = reinterpret_cast<int8_t*>(base + off); off += hs_align256(static_cast<size_t>(M) * K);
    __nv_bfloat16* bx = reinterpret_cast<__nv_bfloat16*>(base + off); off += hs_align256(static_cast<size_t>(M) * K * sizeof(__nv_bfloat16));
    float* s_x = reinterpret_cast<float*>(base + off); off += hs_align256(static_cast<size_t>(M) * sizeof(float));
    float* x_norm = reinterpret_cast<float*>(base + off); off += hs_align256(static_cast<size_t>(M) * sizeof(float));
    float* err_x = reinterpret_cast<float*>(base + off); off += hs_align256(static_cast<size_t>(M) * sizeof(float));
    float* scores_f32 = reinterpret_cast<float*>(base + off); off += hs_align256(static_cast<size_t>(M) * V * sizeof(float));
    uint16_t* scores_ord = reinterpret_cast<uint16_t*>(base + off); off += hs_align256(static_cast<size_t>(M) * V * sizeof(uint16_t));
    uint16_t* s2_scores_ord = reinterpret_cast<uint16_t*>(base + off); off += hs_align256(static_cast<size_t>(M) * eff_c1 * sizeof(uint16_t));
    int32_t* s1_ids = reinterpret_cast<int32_t*>(base + off); off += hs_align256(static_cast<size_t>(M) * eff_c1 * sizeof(int32_t));
    int32_t* s2_ids = reinterpret_cast<int32_t*>(base + off); off += hs_align256(static_cast<size_t>(M) * eff_k * sizeof(int32_t));
    int32_t* fb_cand_ids = reinterpret_cast<int32_t*>(base + off); off += hs_align256(static_cast<size_t>(M) * 512u * sizeof(int32_t));
    float* fb_cand_vals = reinterpret_cast<float*>(base + off); off += hs_align256(static_cast<size_t>(M) * 512u * sizeof(float));
    HsTop1Entry* g_top1 = reinterpret_cast<HsTop1Entry*>(base + off); off += hs_align256(static_cast<size_t>(kHsV2GridDefault) * M * sizeof(HsTop1Entry));
    uint16_t* s1_cut_ord = reinterpret_cast<uint16_t*>(base + off); off += hs_align256(static_cast<size_t>(M) * sizeof(uint16_t));
    uint16_t* s2_cut_ord = reinterpret_cast<uint16_t*>(base + off); off += hs_align256(static_cast<size_t>(M) * sizeof(uint16_t));
    uint8_t* fb_flags = base + off; off += hs_align256(static_cast<size_t>(M));
    float* max_e2 = reinterpret_cast<float*>(base + off); off += hs_align256(sizeof(float));
    float* max_e1 = reinterpret_cast<float*>(base + off); off += hs_align256(sizeof(float));
    float* max_wn = reinterpret_cast<float*>(base + off); off += hs_align256(sizeof(float));
    int32_t* fb_cnt = (out_fallback_count != nullptr) ? out_fallback_count : reinterpret_cast<int32_t*>(base + off);

    const uint32_t c0_splat = static_cast<uint32_t>(c0_int & 0x7F) * 0x01010101u;
    const uint32_t d_mag = static_cast<uint32_t>((c1_int - c0_int) & 0x7F);
    const float s1_mul = 0.5f * static_cast<float>(c0_int + c1_int);
    const bool use_cascade = (mode == 2 || mode == 4);
    const bool certify = (mode == 3 || mode == 4);
    const dim3 rescore_grid(static_cast<unsigned>((eff_k + kHsWarps - 1) / kHsWarps), static_cast<unsigned>(M));

    cudaMemsetAsync(fb_cnt, 0, sizeof(int32_t), stream);
    hs_prep_x_k<<<M, kHsThreads, 0, stream>>>(K, x, qx, bx, s_x, x_norm, err_x);

    if (mode == 0) {
        hs_launch_nvfp4_tc(M, V, K, scale2, x, bx, w_packed, w_scales, nullptr, nullptr, scores_f32, stream);
        hs_select_topk_f32_k<<<M, kHsThreads, 0, stream>>>(V, eff_k, nullptr, scores_f32, s2_ids);
        hs_stage3_rescore_k<<<rescore_grid, kHsThreads, 0, stream>>>(M, K, eff_k, 0, scale2, nullptr, x, w_packed, w_scales, s1_ids, s2_ids, eff_c1, out_ids, out_vals);
        hs_sort_rescore_k<<<M, kHsThreads, 0, stream>>>(eff_k, nullptr, out_ids, out_vals);
        return;
    }

    if (mode == 5) {
        int g = (V + kHsWarps - 1) / kHsWarps;
        if (g > kHsV2GridDefault) g = kHsV2GridDefault;
        hs_launch_cert_top1_raw(M, V, K, g, c0_splat, d_mag, qx, s_x, x_norm, err_x, plane_sign, plane_mag, row_scale, row_norm, row_err_2b, g_top1, stream);
        hs_cert_top1_reduce_k<<<M, 128, 0, stream>>>(g, K, eff_k, scale2, g_top1, x, w_packed, w_scales, out_ids, out_vals, fb_flags, fb_cnt);
        hs_run_tc_fallback_exact(M, V, K, eff_k, scale2, x, bx, w_packed, w_scales, fb_flags, fb_cnt, scores_f32, fb_cand_ids, fb_cand_vals, out_ids, out_vals, stream);
        return;
    }

    if (use_cascade) {
        const dim3 s2_grid(static_cast<unsigned>((eff_c1 + kHsWarps - 1) / kHsWarps), static_cast<unsigned>(M));
        hs_launch_bp_screen<false>(M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord, stream);
        hs_select_topk_ord16_k<<<M, kHsThreads, 0, stream>>>(V, eff_c1, scores_ord, s1_ids, s1_cut_ord);
        hs_stage2_refine_k<<<s2_grid, kHsThreads, 0, stream>>>(M, K, eff_c1, c0_splat, d_mag, qx, s_x, plane_sign, plane_mag, row_scale, s1_ids, s2_scores_ord);
        hs_select_topk_ord16_k<<<M, kHsThreads, 0, stream>>>(eff_c1, eff_k, s2_scores_ord, s2_ids, s2_cut_ord);
        hs_stage3_rescore_k<<<rescore_grid, kHsThreads, 0, stream>>>(M, K, eff_k, 1, scale2, nullptr, x, w_packed, w_scales, s1_ids, s2_ids, eff_c1, out_ids, out_vals);
    } else {
        hs_launch_bp_screen<true>(M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord, stream);
        hs_select_topk_ord16_k<<<M, kHsThreads, 0, stream>>>(V, eff_k, scores_ord, s2_ids, s2_cut_ord);
        hs_stage3_rescore_k<<<rescore_grid, kHsThreads, 0, stream>>>(M, K, eff_k, 0, scale2, nullptr, x, w_packed, w_scales, s1_ids, s2_ids, eff_c1, out_ids, out_vals);
    }
    hs_sort_rescore_k<<<M, kHsThreads, 0, stream>>>(eff_k, nullptr, out_ids, out_vals);

    if (certify && row_err_2b != nullptr && row_err_1b != nullptr && row_norm != nullptr) {
        hs_max_float_k<<<1, kHsThreads, 0, stream>>>(V, row_err_2b, max_e2);
        hs_max_float_k<<<1, kHsThreads, 0, stream>>>(V, row_err_1b, max_e1);
        hs_max_float_k<<<1, kHsThreads, 0, stream>>>(V, row_norm, max_wn);
        hs_cert_check_k<<<1, 64, 0, stream>>>(M, eff_k, use_cascade ? 1 : 0, max_e2, max_e1, max_wn, x_norm, err_x, s1_cut_ord, s2_cut_ord, out_vals, fb_flags, fb_cnt);
        hs_run_tc_fallback_exact(M, V, K, eff_k, scale2, x, bx, w_packed, w_scales, fb_flags, fb_cnt, scores_f32, fb_cand_ids, fb_cand_vals, out_ids, out_vals, stream);
    }
}

extern "C" void head_screen_2b_cuda_launch_v2(
    const int M, const int V, const int K, const int k_cand, const int top_k, const int mode, const int run_rescore,
    const float scale2, const int c0_int, const int c1_int,
    const float* x, const uint8_t* w_packed, const uint8_t* w_scales,
    const uint8_t* tile_sign, const uint8_t* tile_mag,
    const float* row_scale, const float* row_norm, const float* row_err_2b,
    int32_t* out_ids, float* out_vals, int32_t* out_fallback_count,
    void* ws, const size_t ws_bytes, cudaStream_t stream
) {
    if (M <= 0 || V <= 0 || K <= 0 || k_cand <= 0 || top_k <= 0 || M > kHsMaxM || top_k > kHsMaxRescore || (K & 255) != 0) return;
    const int eff_k = (top_k < V) ? top_k : V;
    const int eff_c = (k_cand >= eff_k && k_cand <= V) ? k_cand : eff_k;
    const size_t need = head_screen_2b_v2_workspace_bytes(M, V, K, eff_c, eff_k);
    uint8_t* base = (ws != nullptr && ws_bytes >= need) ? static_cast<uint8_t*>(ws) : hs_ensure_ws(need);
    if (base == nullptr) return;
    hs_run_v2_pipeline(
        M, V, K, eff_c, eff_k, mode, run_rescore, scale2, c0_int, c1_int,
        x, w_packed, w_scales, tile_sign, tile_mag, row_scale, row_norm, row_err_2b,
        out_ids, out_vals, out_fallback_count, base, stream
    );
}

extern "C" void head_screen_2b_cuda_launch(
    const int M, const int V, const int K, const int k_rescore, const int mode, const int stage1_k,
    const float scale2, const int c0_int, const int c1_int,
    const float* x, const uint8_t* w_packed, const uint8_t* w_scales,
    const uint8_t* plane_sign, const uint8_t* plane_mag,
    const float* row_scale, const float* row_norm, const float* row_err_2b, const float* row_err_1b,
    int32_t* out_ids, float* out_vals, cudaStream_t stream
) {
    head_screen_2b_cuda_launch_ex(
        M, V, K, k_rescore, mode, stage1_k, scale2, c0_int, c1_int,
        x, w_packed, w_scales, plane_sign, plane_mag, row_scale,
        row_norm, row_err_2b, row_err_1b, out_ids, out_vals,
        nullptr, nullptr, 0u, stream
    );
}
