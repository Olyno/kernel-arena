// SPDX-License-Identifier: Apache-2.0
// Host launcher and C ABI entrypoints for the SM121a 2-bit Lloyd-Max / MSB bitplane challenger.
#ifndef HEAD_SCREEN_2B_CHALLENGER_LAUNCH_CUH
#define HEAD_SCREEN_2B_CHALLENGER_LAUNCH_CUH

#include "../../../../../algorithms/sampling/head_screen_2b/backends/cuda_sm121/head_screen_helpers.cuh"
#include "../../../../../algorithms/sampling/head_screen_2b/backends/cuda_sm121/head_screen_kernels.cuh"

namespace hs2 {

static uint8_t* g_ws = nullptr;
static size_t g_ws_cap = 0u;

static uint8_t* ensure_ws(const size_t need) {
    if (need <= g_ws_cap && g_ws != nullptr) return g_ws;
    if (g_ws != nullptr) cudaFree(g_ws);
    const size_t cap = (need < 1024u * 1024u) ? (1024u * 1024u) : need;
    if (cudaMalloc(&g_ws, cap) != cudaSuccess) {
        g_ws = nullptr;
        g_ws_cap = 0u;
        return nullptr;
    }

    g_ws_cap = cap;
    return g_ws;
}

static int pick_grid(const int vocab_size) {
    int grid = (vocab_size + kWarps - 1) / kWarps;
    if (grid > kMaxGrid) grid = kMaxGrid;
    return (grid < 1) ? 1 : grid;
}

static void launch_exact_fallback(
    const int num_rows,
    const int vocab_size,
    const int hidden_dim,
    const int eff_k,
    const float scale2,
    const float* x,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    const uint8_t* fb_flags,
    float* scores_f32,
    int32_t* fb_cand_ids,
    int32_t* out_ids,
    float* out_vals,
    cudaStream_t stream
) {
    const int grid = pick_grid(vocab_size);
    const dim3 res_grid(static_cast<unsigned>((eff_k + kWarps - 1) / kWarps), static_cast<unsigned>(num_rows));
    for (int row_base = 0; row_base < num_rows; row_base += kRowChunk) {
        nvfp4_exact_k<<<grid, kThreads, 0, stream>>>(
            num_rows,
            vocab_size,
            hidden_dim,
            row_base,
            scale2,
            fb_flags,
            x,
            w_packed,
            w_scales,
            scores_f32
        );
    }

    select_topk_f32_k<<<num_rows, kThreads, 0, stream>>>(vocab_size, eff_k, fb_flags, scores_f32, fb_cand_ids);
    stage3_rescore_k<<<res_grid, kThreads, 0, stream>>>(
        num_rows,
        hidden_dim,
        eff_k,
        0,
        scale2,
        fb_flags,
        x,
        w_packed,
        w_scales,
        nullptr,
        fb_cand_ids,
        eff_k,
        out_ids,
        out_vals
    );
    sort_rescore_k<<<num_rows, kThreads, 0, stream>>>(eff_k, fb_flags, out_ids, out_vals);
}

// Hybrid bitplane screen dispatch:
//   - M == 1, 1-bit MSB (modes 2, 4): screen_bitplane_k<false, false> (1.54x winner)
//   - M == 1, 2-bit (modes 1, 3): hs_bp_screen_m1_k<true> (16-lane coalesced warp dot)
//   - M >= 2, K % 256 == 0: hs_bp_screen_tc_k<NT, USE_MAG> (single-pass INT8 TC)
//   - M <= 8, K % 256 != 0: hs_bp_screen_dp4a_k<4/8, USE_MAG> (single-pass dp4a)
//   - M > 8, K % 256 != 0: chunked screen_bitplane_k<USE_MAG, false>
template <bool USE_MAG>
static void dispatch_screen(
    const int M, const int V, const int K,
    const uint32_t c0_splat, const uint32_t d_mag, const float s1_mul,
    const int8_t* qx, const float* s_x, const float* x_norm, const float* err_x,
    const uint8_t* plane_sign, const uint8_t* plane_mag,
    const float* row_scale, const float* row_norm, const float* row_err_2b,
    uint16_t* scores_ord, Top1Entry* g_top1, cudaStream_t stream
) {
    if (M == 1 && !USE_MAG) {
        const int grid = pick_grid(V);
        screen_bitplane_k<false, false><<<grid, kThreads, 0, stream>>>(
            M, V, K, 0, c0_splat, d_mag, s1_mul, qx, s_x, x_norm, err_x,
            plane_sign, plane_mag, row_scale, row_norm, row_err_2b, scores_ord, g_top1
        );
        return;
    }

    if (M == 1) {
        int nblk = (V + 15) / 16;
        if (nblk > 1536) nblk = 1536;
        hs_bp_screen_m1_k<true><<<nblk, 256, 0, stream>>>(
            V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord
        );
        return;
    }

    if ((K & 255) == 0) {
        const int nblk = (V + 63) / 64;
        if (M <= 8) {
            hs_bp_screen_tc_k<1, USE_MAG><<<nblk, 128, 0, stream>>>(
                M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, plane_sign, plane_mag, row_scale, scores_ord
            );
        } else if (M <= 16) {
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
        return;
    }

    if (M <= 8) {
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

    const int grid = pick_grid(V);
    for (int row_base = 0; row_base < M; row_base += kRowChunk) {
        screen_bitplane_k<USE_MAG, false><<<grid, kThreads, 0, stream>>>(
            M, V, K, row_base, c0_splat, d_mag, s1_mul, qx, s_x, x_norm, err_x,
            plane_sign, plane_mag, row_scale, row_norm, row_err_2b, scores_ord, g_top1
        );
    }
}

}  // namespace hs2

extern "C" size_t head_screen_2b_challenger_workspace_bytes(
    const int M,
    const int V,
    const int K,
    const int k_rescore,
    const int stage1_k
) {
    if (M <= 0 || V <= 0 || K <= 0 || k_rescore <= 0) return 0u;

    const int eff_c1 = (stage1_k > k_rescore) ? stage1_k : k_rescore;
    size_t total = 0u;
    total += hs2::align256(static_cast<size_t>(M) * static_cast<size_t>(K));
    total += hs2::align256(static_cast<size_t>(M) * sizeof(float)) * 3u;
    total += hs2::align256(static_cast<size_t>(M) * static_cast<size_t>(V) * sizeof(float));
    total += hs2::align256(static_cast<size_t>(M) * static_cast<size_t>(V) * sizeof(uint16_t));
    total += hs2::align256(static_cast<size_t>(M) * static_cast<size_t>(eff_c1) * sizeof(uint16_t));
    total += hs2::align256(static_cast<size_t>(M) * static_cast<size_t>(eff_c1) * sizeof(int32_t));
    total += hs2::align256(static_cast<size_t>(M) * static_cast<size_t>(k_rescore) * sizeof(int32_t));
    total += hs2::align256(static_cast<size_t>(M) * static_cast<size_t>(k_rescore) * sizeof(int32_t));
    total += hs2::align256(static_cast<size_t>(hs2::kMaxGrid) * M * sizeof(hs2::Top1Entry));
    total += hs2::align256(static_cast<size_t>(M) * sizeof(uint16_t)) * 2u;
    total += hs2::align256(static_cast<size_t>(M) * sizeof(uint8_t));
    total += hs2::align256(sizeof(float)) * 3u + hs2::align256(sizeof(int32_t));
    return total;
}

extern "C" int head_screen_2b_challenger_launch_ex(
    const int M, const int V, const int K, const int k_rescore, const int mode, const int stage1_k,
    const float scale2, const int c0_int, const int c1_int,
    const float* x, const uint8_t* w_packed, const uint8_t* w_scales,
    const uint8_t* plane_sign, const uint8_t* plane_mag,
    const float* row_scale, const float* row_norm, const float* row_err_2b, const float* row_err_1b,
    int32_t* out_ids, float* out_vals, int32_t* out_fallback_count,
    void* ws, const size_t ws_bytes, cudaStream_t stream
) {
    if (
        M <= 0 || V <= 0 || K <= 0 || k_rescore <= 0
        || M > hs2::kMaxM || k_rescore > hs2::kMaxRescore || (K & 127) != 0
        || mode < 0 || mode > 5
        || c0_int < 0 || c1_int > 127 || c1_int < c0_int
    ) {
        return -1;
    }

    const int eff_k = (k_rescore < V) ? k_rescore : V;
    const int eff_c1 = (stage1_k > eff_k && stage1_k < V) ? stage1_k : eff_k;
    const size_t need = head_screen_2b_challenger_workspace_bytes(M, V, K, eff_k, eff_c1);
    uint8_t* base = (ws != nullptr && ws_bytes >= need) ? static_cast<uint8_t*>(ws) : hs2::ensure_ws(need);
    if (base == nullptr) return -2;

    size_t off = 0u;
    int8_t* qx = reinterpret_cast<int8_t*>(base + off); off += hs2::align256(static_cast<size_t>(M) * K);
    float* s_x = reinterpret_cast<float*>(base + off); off += hs2::align256(static_cast<size_t>(M) * sizeof(float));
    float* x_norm = reinterpret_cast<float*>(base + off); off += hs2::align256(static_cast<size_t>(M) * sizeof(float));
    float* err_x = reinterpret_cast<float*>(base + off); off += hs2::align256(static_cast<size_t>(M) * sizeof(float));
    float* scores_f32 = reinterpret_cast<float*>(base + off); off += hs2::align256(static_cast<size_t>(M) * V * sizeof(float));
    uint16_t* scores_ord = reinterpret_cast<uint16_t*>(base + off); off += hs2::align256(static_cast<size_t>(M) * V * sizeof(uint16_t));
    uint16_t* s2_ord = reinterpret_cast<uint16_t*>(base + off); off += hs2::align256(static_cast<size_t>(M) * eff_c1 * sizeof(uint16_t));
    int32_t* s1_ids = reinterpret_cast<int32_t*>(base + off); off += hs2::align256(static_cast<size_t>(M) * eff_c1 * sizeof(int32_t));
    int32_t* s2_ids = reinterpret_cast<int32_t*>(base + off); off += hs2::align256(static_cast<size_t>(M) * eff_k * sizeof(int32_t));
    int32_t* fb_cand = reinterpret_cast<int32_t*>(base + off); off += hs2::align256(static_cast<size_t>(M) * eff_k * sizeof(int32_t));
    hs2::Top1Entry* g_top1 = reinterpret_cast<hs2::Top1Entry*>(base + off);
    off += hs2::align256(static_cast<size_t>(hs2::kMaxGrid) * M * sizeof(hs2::Top1Entry));
    uint16_t* s1_cut = reinterpret_cast<uint16_t*>(base + off); off += hs2::align256(static_cast<size_t>(M) * sizeof(uint16_t));
    uint16_t* s2_cut = reinterpret_cast<uint16_t*>(base + off); off += hs2::align256(static_cast<size_t>(M) * sizeof(uint16_t));
    uint8_t* fb_flags = base + off; off += hs2::align256(static_cast<size_t>(M));
    float* max_e2 = reinterpret_cast<float*>(base + off); off += hs2::align256(sizeof(float));
    float* max_e1 = reinterpret_cast<float*>(base + off); off += hs2::align256(sizeof(float));
    float* max_wn = reinterpret_cast<float*>(base + off); off += hs2::align256(sizeof(float));
    int32_t* fb_cnt = (out_fallback_count != nullptr) ? out_fallback_count : reinterpret_cast<int32_t*>(base + off);

    const uint32_t c0_splat = static_cast<uint32_t>(c0_int) * 0x01010101u;
    const uint32_t d_mag = static_cast<uint32_t>(c1_int - c0_int);
    const float s1_mul = 0.5f * static_cast<float>(c0_int + c1_int);
    const bool use_cascade = (mode == 2 || mode == 4);
    const bool certify = (mode == 3 || mode == 4);
    const int grid = hs2::pick_grid(V);
    const dim3 res_grid(static_cast<unsigned>((eff_k + hs2::kWarps - 1) / hs2::kWarps), static_cast<unsigned>(M));

    cudaMemsetAsync(fb_cnt, 0, sizeof(int32_t), stream);
    hs2::prep_x_k<<<M, hs2::kThreads, 0, stream>>>(K, x, qx, s_x, x_norm, err_x);

    if (mode == 0) {
        hs2::launch_exact_fallback(M, V, K, eff_k, scale2, x, w_packed, w_scales, nullptr, scores_f32, fb_cand, out_ids, out_vals, stream);
        return 0;
    }

    if (mode == 5) {
        if (row_err_2b == nullptr || row_norm == nullptr) {
            hs2::set_i32_k<<<1, 1, 0, stream>>>(fb_cnt, static_cast<int32_t>(M));
            hs2::launch_exact_fallback(M, V, K, eff_k, scale2, x, w_packed, w_scales, nullptr, scores_f32, fb_cand, out_ids, out_vals, stream);
            return 0;
        }

        for (int row_base = 0; row_base < M; row_base += hs2::kRowChunk) {
            hs2::screen_bitplane_k<true, true><<<grid, hs2::kThreads, 0, stream>>>(
                M, V, K, row_base, c0_splat, d_mag, s1_mul, qx, s_x, x_norm, err_x,
                plane_sign, plane_mag, row_scale, row_norm, row_err_2b, scores_ord, g_top1
            );
        }
        hs2::cert_top1_reduce_k<<<M, 128, 0, stream>>>(grid, K, eff_k, scale2, g_top1, x, w_packed, w_scales, out_ids, out_vals, fb_flags, fb_cnt);
        hs2::launch_exact_fallback(M, V, K, eff_k, scale2, x, w_packed, w_scales, fb_flags, scores_f32, fb_cand, out_ids, out_vals, stream);
        return 0;
    }

    if (certify && (row_err_2b == nullptr || row_err_1b == nullptr || row_norm == nullptr)) {
        hs2::set_i32_k<<<1, 1, 0, stream>>>(fb_cnt, static_cast<int32_t>(M));
        hs2::launch_exact_fallback(M, V, K, eff_k, scale2, x, w_packed, w_scales, nullptr, scores_f32, fb_cand, out_ids, out_vals, stream);
        return 0;
    }

    if (use_cascade) {
        const dim3 s2_grid(static_cast<unsigned>((eff_c1 + hs2::kWarps - 1) / hs2::kWarps), static_cast<unsigned>(M));
        hs2::dispatch_screen<false>(
            M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, x_norm, err_x,
            plane_sign, plane_mag, row_scale, row_norm, row_err_2b, scores_ord, g_top1, stream
        );
        hs2::select_topk_ord16_k<<<M, hs2::kThreads, 0, stream>>>(V, eff_c1, scores_ord, s1_ids, s1_cut);
        hs2::stage2_refine_k<<<s2_grid, hs2::kThreads, 0, stream>>>(M, K, eff_c1, c0_splat, d_mag, qx, s_x, plane_sign, plane_mag, row_scale, s1_ids, s2_ord);
        hs2::select_topk_ord16_k<<<M, hs2::kThreads, 0, stream>>>(eff_c1, eff_k, s2_ord, s2_ids, s2_cut);
        hs2::stage3_rescore_k<<<res_grid, hs2::kThreads, 0, stream>>>(M, K, eff_k, 1, scale2, nullptr, x, w_packed, w_scales, s1_ids, s2_ids, eff_c1, out_ids, out_vals);
    } else {
        hs2::dispatch_screen<true>(
            M, V, K, c0_splat, d_mag, s1_mul, qx, s_x, x_norm, err_x,
            plane_sign, plane_mag, row_scale, row_norm, row_err_2b, scores_ord, g_top1, stream
        );
        hs2::select_topk_ord16_k<<<M, hs2::kThreads, 0, stream>>>(V, eff_k, scores_ord, s2_ids, s2_cut);
        hs2::stage3_rescore_k<<<res_grid, hs2::kThreads, 0, stream>>>(M, K, eff_k, 0, scale2, nullptr, x, w_packed, w_scales, s1_ids, s2_ids, eff_c1, out_ids, out_vals);
    }
    hs2::sort_rescore_k<<<M, hs2::kThreads, 0, stream>>>(eff_k, nullptr, out_ids, out_vals);

    if (certify) {
        hs2::max_float_k<<<1, hs2::kThreads, 0, stream>>>(V, row_err_2b, max_e2);
        hs2::max_float_k<<<1, hs2::kThreads, 0, stream>>>(V, row_err_1b, max_e1);
        hs2::max_float_k<<<1, hs2::kThreads, 0, stream>>>(V, row_norm, max_wn);
        hs2::cert_check_k<<<1, 64, 0, stream>>>(M, eff_k, use_cascade ? 1 : 0, max_e2, max_e1, max_wn, x_norm, err_x, s1_cut, s2_cut, out_vals, fb_flags, fb_cnt);
        hs2::launch_exact_fallback(M, V, K, eff_k, scale2, x, w_packed, w_scales, fb_flags, scores_f32, fb_cand, out_ids, out_vals, stream);
    }
    return 0;
}

extern "C" void head_screen_2b_cuda_launch(
    const int M, const int V, const int K, const int k_rescore, const int mode, const int stage1_k,
    const float scale2, const int c0_int, const int c1_int,
    const float* x, const uint8_t* w_packed, const uint8_t* w_scales,
    const uint8_t* plane_sign, const uint8_t* plane_mag,
    const float* row_scale, const float* row_norm, const float* row_err_2b, const float* row_err_1b,
    int32_t* out_ids, float* out_vals, cudaStream_t stream
) {
    head_screen_2b_challenger_launch_ex(
        M, V, K, k_rescore, mode, stage1_k, scale2, c0_int, c1_int,
        x, w_packed, w_scales, plane_sign, plane_mag, row_scale,
        row_norm, row_err_2b, row_err_1b, out_ids, out_vals,
        nullptr, nullptr, 0u, stream
    );
}

#endif  // HEAD_SCREEN_2B_CHALLENGER_LAUNCH_CUH
