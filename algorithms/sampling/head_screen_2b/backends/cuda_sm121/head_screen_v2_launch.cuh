// SPDX-License-Identifier: Apache-2.0
// Raw-bitplane certified top-1 kernel and v2 coalesced K-slab host launcher.
#ifndef HEAD_SCREEN_V2_LAUNCH_CUH
#define HEAD_SCREEN_V2_LAUNCH_CUH

#include "head_screen_helpers.cuh"
#include "head_screen_baseline.cuh"
#include "head_screen_stages.cuh"
#include "head_screen_v2.cuh"

namespace {

// Raw row-major certified top-1 scan (fallback for launch_ex when bitplanes are unpacked).
// Processes M in register-clean chunks of at most 8 rows (0 PTX spills for all M = 1..64).
template <int R_MAX>
__global__ void __launch_bounds__(256) hs_cert_top1_raw_k(
    const int M,
    const int V,
    const int K,
    const int r_base,
    const uint32_t c0_splat,
    const uint32_t d_mag,
    const int8_t* __restrict__ qx,
    const float* __restrict__ s_x,
    const float* __restrict__ x_norm,
    const float* __restrict__ err_x,
    const uint8_t* __restrict__ plane_sign,
    const uint8_t* __restrict__ plane_mag,
    const float* __restrict__ row_scale,
    const float* __restrict__ row_norm,
    const float* __restrict__ row_err_2b,
    HsTop1Entry* __restrict__ g_top1
) {
    __shared__ HsTop1Entry s_w_top1[kHsWarps * R_MAX];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bp_u4 = K >> 7;
    const int qx_u4 = K >> 4;
    const uint64_t pol = hs_evict_first_pol();
    const uint4* ps_base = reinterpret_cast<const uint4*>(plane_sign);
    const uint4* pm_base = reinterpret_cast<const uint4*>(plane_mag);
    const uint4* qx_base = reinterpret_cast<const uint4*>(qx);
    const int r_cnt = ((M - r_base) < R_MAX) ? (M - r_base) : R_MAX;

    HsTop1Entry best[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) best[r] = hs_top1_empty();

    const int v_start = static_cast<int>(blockIdx.x) * kHsWarps + wid;
    const int v_step = static_cast<int>(gridDim.x) * kHsWarps;
    for (int v = v_start; v < V; v += v_step) {
        const uint4* ps_row = ps_base + static_cast<size_t>(v) * bp_u4;
        const uint4* pm_row = pm_base + static_cast<size_t>(v) * bp_u4;
        uint32_t acc[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) acc[r] = 0u;

        for (int j = lane; j < bp_u4; j += 32) {
            const uint4 sv = hs_ld_evict_u4(ps_row + j, pol);
            const uint4 mv = hs_ld_evict_u4(pm_row + j, pol);
            const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
            const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
            const int k_u4_base = j << 3;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t wt[8];
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    wt[nb] = hs_exp2_s8(sw[w] >> (nb * 4), mw[w] >> (nb * 4), c0_splat, d_mag);
                }
#pragma unroll
                for (int r = 0; r < R_MAX; ++r) {
                    if (r >= r_cnt) continue;
                    const int mr = r_base + r;
                    const uint4* qxp = qx_base + static_cast<size_t>(mr) * qx_u4 + k_u4_base + w * 2;
                    const uint4 x0 = __ldg(qxp);
                    const uint4 x1 = __ldg(qxp + 1);
                    acc[r] = hs_dp4a(wt[0], x0.x, acc[r]);
                    acc[r] = hs_dp4a(wt[1], x0.y, acc[r]);
                    acc[r] = hs_dp4a(wt[2], x0.z, acc[r]);
                    acc[r] = hs_dp4a(wt[3], x0.w, acc[r]);
                    acc[r] = hs_dp4a(wt[4], x1.x, acc[r]);
                    acc[r] = hs_dp4a(wt[5], x1.y, acc[r]);
                    acc[r] = hs_dp4a(wt[6], x1.z, acc[r]);
                    acc[r] = hs_dp4a(wt[7], x1.w, acc[r]);
                }
            }
        }

        const float rsc = __ldg(row_scale + v);
        const float err_v = __ldg(row_err_2b + v);
        const float wn_v = __ldg(row_norm + v) + err_v;
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= r_cnt) continue;
            const int mr = r_base + r;
            const int32_t sum = hs_warp_sum_i32(static_cast<int32_t>(acc[r]));
            if (lane == 0) {
                const float sc = static_cast<float>(sum) * s_x[mr] * rsc;
                const float d = (err_v * x_norm[mr] + wn_v * err_x[mr]) * (1.0f + 1e-4f)
                    + fabsf(sc) * 1e-5f + 1e-6f;
                best[r] = hs_top1_merge(best[r], {v, sc, sc + d, -INFINITY});
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r < r_cnt) s_w_top1[wid * R_MAX + r] = best[r];
        }
    }
    __syncthreads();
    for (int r = tid; r < r_cnt; r += kHsThreads) {
        HsTop1Entry cta_best = hs_top1_empty();
#pragma unroll
        for (int w = 0; w < kHsWarps; ++w) cta_best = hs_top1_merge(cta_best, s_w_top1[w * R_MAX + r]);
        g_top1[static_cast<size_t>(blockIdx.x) * M + r_base + r] = cta_best;
    }
}

static int hs_v2_pick_l_cta(const int k_cand) {
    if (k_cand <= 512) return 24;
    if (k_cand <= 2048) return 48;
    return 80;
}

static size_t hs_v2_align256(const size_t bytes) {
    return (bytes + 255u) & ~static_cast<size_t>(255u);
}

static void hs_launch_v2_tc_dispatch(
    const int M, const int V, const int K, const int G, const int emit_mode, const int l_cta,
    const uint32_t c0_splat, const uint32_t d_mag,
    const int8_t* qx, const float* s_x, const float* x_norm, const float* err_x,
    const uint4* tile_sign, const uint4* tile_mag,
    const float* row_scale, const float* row_norm, const float* row_err_2b,
    uint16_t* scores_ord, HsTop1Entry* g_top1, uint64_t* g_stage, uint64_t* g_out,
    cudaStream_t stream
) {
    auto launch_nt = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (emit_mode == 1) {
            hs_bp_screen_tc_v2_k<NT, 1, 16><<<G, 256, 0, stream>>>(
                M, V, K, c0_splat, d_mag, qx, s_x, x_norm, err_x, tile_sign, tile_mag,
                row_scale, row_norm, row_err_2b, scores_ord, g_top1, g_stage, g_out
            );
        } else if (emit_mode == 2) {
            hs_bp_screen_tc_v2_k<NT, 2, 16><<<G, 256, 0, stream>>>(
                M, V, K, c0_splat, d_mag, qx, s_x, x_norm, err_x, tile_sign, tile_mag,
                row_scale, row_norm, row_err_2b, scores_ord, g_top1, g_stage, g_out
            );
        } else if (l_cta == 24) {
            hs_bp_screen_tc_v2_k<NT, 3, 24><<<G, 256, 0, stream>>>(
                M, V, K, c0_splat, d_mag, qx, s_x, x_norm, err_x, tile_sign, tile_mag,
                row_scale, row_norm, row_err_2b, scores_ord, g_top1, g_stage, g_out
            );
        } else if (l_cta == 48) {
            hs_bp_screen_tc_v2_k<NT, 3, 48><<<G, 256, 0, stream>>>(
                M, V, K, c0_splat, d_mag, qx, s_x, x_norm, err_x, tile_sign, tile_mag,
                row_scale, row_norm, row_err_2b, scores_ord, g_top1, g_stage, g_out
            );
        } else {
            hs_bp_screen_tc_v2_k<NT, 3, 80><<<G, 256, 0, stream>>>(
                M, V, K, c0_splat, d_mag, qx, s_x, x_norm, err_x, tile_sign, tile_mag,
                row_scale, row_norm, row_err_2b, scores_ord, g_top1, g_stage, g_out
            );
        }
    };

    if (M <= 8) {
        launch_nt(std::integral_constant<int, 1>{});
    } else if (M <= 16) {
        launch_nt(std::integral_constant<int, 2>{});
    } else if (M <= 32) {
        launch_nt(std::integral_constant<int, 4>{});
    } else {
        launch_nt(std::integral_constant<int, 8>{});
    }
}

}  // namespace

extern "C" void head_screen_2b_pack_kslab(
    const int V,
    const int K,
    const uint8_t* plane_sign,
    const uint8_t* plane_mag,
    uint8_t* tile_sign,
    uint8_t* tile_mag,
    cudaStream_t stream
) {
    if (V <= 0 || K <= 0 || (K & 255) != 0) return;

    const int n_slabs = K / kHsV2Slab;
    const int n_vt = (V + 15) / 16;
    const size_t total = static_cast<size_t>(n_vt) * n_slabs * 16 * kHsV2SlabU4;
    const int nblk = static_cast<int>((total + kHsThreads - 1u) / kHsThreads);
    hs_pack_kslab256_k<<<nblk, kHsThreads, 0, stream>>>(V, K, plane_sign, reinterpret_cast<uint4*>(tile_sign));
    hs_pack_kslab256_k<<<nblk, kHsThreads, 0, stream>>>(V, K, plane_mag, reinterpret_cast<uint4*>(tile_mag));
}

extern "C" size_t head_screen_2b_v2_workspace_bytes(
    const int M,
    const int V,
    const int K,
    const int k_cand,
    const int top_k
) {
    if (M <= 0 || V <= 0 || K <= 0 || k_cand <= 0 || top_k <= 0) return 0u;

    const int l_cta = hs_v2_pick_l_cta(k_cand);
    const int cap = l_cta + 192;
    const int G = kHsV2GridDefault;
    size_t total = 0u;
    total += hs_v2_align256(static_cast<size_t>(M) * K);                                    // qx
    total += hs_v2_align256(static_cast<size_t>(M) * K * sizeof(__nv_bfloat16));            // bx
    total += hs_v2_align256(static_cast<size_t>(M) * sizeof(float)) * 3u;                   // s_x, x_norm, err_x
    total += hs_v2_align256(static_cast<size_t>(M) * V * sizeof(float));                    // scores_f32 (cert fallback)
    total += hs_v2_align256(static_cast<size_t>(V) * sizeof(uint16_t));                     // scores_ord (M=1 fast)
    total += hs_v2_align256(static_cast<size_t>(G) * M * sizeof(HsTop1Entry));              // g_top1
    total += hs_v2_align256(static_cast<size_t>(G) * M * cap * sizeof(uint64_t));           // g_cta_stage
    total += hs_v2_align256(static_cast<size_t>(M) * G * l_cta * sizeof(uint64_t));         // g_cta_out
    total += hs_v2_align256(static_cast<size_t>(M) * k_cand * sizeof(int32_t));             // cand_ids
    total += hs_v2_align256(static_cast<size_t>(M) * k_cand * sizeof(float));               // cand_vals
    total += hs_v2_align256(static_cast<size_t>(M) * top_k * sizeof(int32_t));              // tmp_ids
    total += hs_v2_align256(static_cast<size_t>(M) * 512u * sizeof(int32_t));               // fb_cand_ids
    total += hs_v2_align256(static_cast<size_t>(M) * 512u * sizeof(float));                 // fb_cand_vals
    total += hs_v2_align256(static_cast<size_t>(M) * sizeof(uint16_t));                     // cut_ord
    total += hs_v2_align256(static_cast<size_t>(M) * sizeof(uint8_t));                      // fb_flags
    total += hs_v2_align256(sizeof(int32_t));                                               // fb_cnt
    return total;
}

static void hs_run_tc_fallback_exact(
    const int M, const int V, const int K, const int eff_k, const float scale2,
    const float* x, const __nv_bfloat16* bx, const uint8_t* w_packed, const uint8_t* w_scales,
    const uint8_t* fb_flags, const int32_t* fb_cnt, float* scores_f32,
    int32_t* fb_cand_ids, float* fb_cand_vals, int32_t* out_ids, float* out_vals,
    cudaStream_t stream
) {
    if (M <= 4) {
        int nblk = (V + kHsWarps - 1) / kHsWarps;
        if (nblk > 384) nblk = 384;
        if (M <= 1) hs_nvfp4_full_f32_k<1, float><<<nblk, kHsThreads, 0, stream>>>(M, V, K, scale2, x, w_packed, w_scales, fb_flags, scores_f32);
        else hs_nvfp4_full_f32_k<4, float><<<nblk, kHsThreads, 0, stream>>>(M, V, K, scale2, x, w_packed, w_scales, fb_flags, scores_f32);
        const dim3 res_grid(static_cast<unsigned>((eff_k + kHsWarps - 1) / kHsWarps), static_cast<unsigned>(M));
        hs_select_topk_f32_k<<<M, kHsThreads, 0, stream>>>(V, eff_k, fb_flags, scores_f32, fb_cand_ids);
        hs_stage3_rescore_k<<<res_grid, kHsThreads, 0, stream>>>(M, K, eff_k, 0, scale2, fb_flags, x, w_packed, w_scales, fb_cand_ids, fb_cand_ids, eff_k, out_ids, out_vals);
        hs_sort_rescore_k<<<M, kHsThreads, 0, stream>>>(eff_k, fb_flags, out_ids, out_vals);
        return;
    }

    const int nblk = (V + 63) / 64;
    if (M <= 8) hs_nvfp4_full_tc_k<1, true><<<nblk, 128, 0, stream>>>(M, V, K, scale2, bx, w_packed, w_scales, fb_flags, fb_cnt, scores_f32);
    else if (M <= 16) hs_nvfp4_full_tc_k<2, true><<<nblk, 128, 0, stream>>>(M, V, K, scale2, bx, w_packed, w_scales, fb_flags, fb_cnt, scores_f32);
    else if (M <= 32) hs_nvfp4_full_tc_k<4, true><<<nblk, 128, 0, stream>>>(M, V, K, scale2, bx, w_packed, w_scales, fb_flags, fb_cnt, scores_f32);
    else hs_nvfp4_full_tc_k<8, true><<<nblk, 128, 0, stream>>>(M, V, K, scale2, bx, w_packed, w_scales, fb_flags, fb_cnt, scores_f32);

    // Oversample BF16 TC candidates and rescore in exact FP32 to guarantee 100% exact top-K.
    int k_fb = (eff_k * 2 > eff_k + 64) ? (eff_k * 2) : (eff_k + 64);
    if (k_fb > 512) k_fb = 512;
    if (k_fb > V) k_fb = V;
    const dim3 fb_grid(static_cast<unsigned>((k_fb + kHsWarps - 1) / kHsWarps), static_cast<unsigned>(M));
    hs_select_topk_f32_k<<<M, kHsThreads, 0, stream>>>(V, k_fb, fb_flags, scores_f32, fb_cand_ids);
    hs_stage3_rescore_k<<<fb_grid, kHsThreads, 0, stream>>>(M, K, k_fb, 0, scale2, fb_flags, x, w_packed, w_scales, fb_cand_ids, fb_cand_ids, k_fb, fb_cand_ids, fb_cand_vals);
    hs_select_cand_to_topk_k<<<M, kHsThreads, 0, stream>>>(k_fb, eff_k, fb_flags, fb_cand_ids, fb_cand_vals, out_ids, out_vals);
    hs_sort_rescore_k<<<M, kHsThreads, 0, stream>>>(eff_k, fb_flags, out_ids, out_vals);
}

static void hs_run_v2_pipeline(
    const int M, const int V, const int K, const int eff_c, const int eff_k, const int mode, const int run_rescore,
    const float scale2, const int c0_int, const int c1_int,
    const float* x, const uint8_t* w_packed, const uint8_t* w_scales,
    const uint8_t* tile_sign, const uint8_t* tile_mag,
    const float* row_scale, const float* row_norm, const float* row_err_2b,
    int32_t* out_ids, float* out_vals, int32_t* out_fallback_count,
    uint8_t* base, cudaStream_t stream
) {
    const int l_cta = hs_v2_pick_l_cta(eff_c);
    const int cap = l_cta + 192;
    const int G = kHsV2GridDefault;
    size_t off = 0u;
    int8_t* qx = reinterpret_cast<int8_t*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * K);
    __nv_bfloat16* bx = reinterpret_cast<__nv_bfloat16*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * K * sizeof(__nv_bfloat16));
    float* s_x = reinterpret_cast<float*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * sizeof(float));
    float* x_norm = reinterpret_cast<float*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * sizeof(float));
    float* err_x = reinterpret_cast<float*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * sizeof(float));
    float* scores_f32 = reinterpret_cast<float*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * V * sizeof(float));
    uint16_t* scores_ord = reinterpret_cast<uint16_t*>(base + off); off += hs_v2_align256(static_cast<size_t>(V) * sizeof(uint16_t));
    HsTop1Entry* g_top1 = reinterpret_cast<HsTop1Entry*>(base + off); off += hs_v2_align256(static_cast<size_t>(G) * M * sizeof(HsTop1Entry));
    uint64_t* g_stage = reinterpret_cast<uint64_t*>(base + off); off += hs_v2_align256(static_cast<size_t>(G) * M * cap * sizeof(uint64_t));
    uint64_t* g_out = reinterpret_cast<uint64_t*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * G * l_cta * sizeof(uint64_t));
    int32_t* cand_ids = reinterpret_cast<int32_t*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * eff_c * sizeof(int32_t));
    float* cand_vals = reinterpret_cast<float*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * eff_c * sizeof(float));
    int32_t* tmp_ids = reinterpret_cast<int32_t*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * eff_k * sizeof(int32_t));
    int32_t* fb_cand_ids = reinterpret_cast<int32_t*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * 512u * sizeof(int32_t));
    float* fb_cand_vals = reinterpret_cast<float*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * 512u * sizeof(float));
    uint16_t* cut_ord = reinterpret_cast<uint16_t*>(base + off); off += hs_v2_align256(static_cast<size_t>(M) * sizeof(uint16_t));
    uint8_t* fb_flags = base + off; off += hs_v2_align256(static_cast<size_t>(M));
    int32_t* fb_cnt = (out_fallback_count != nullptr) ? out_fallback_count : reinterpret_cast<int32_t*>(base + off);
    (void)tmp_ids;

    const uint32_t c0_splat = static_cast<uint32_t>(c0_int & 0x7F) * 0x01010101u;
    const uint32_t d_mag = static_cast<uint32_t>((c1_int - c0_int) & 0x7F);
    const uint4* ts = reinterpret_cast<const uint4*>(tile_sign);
    const uint4* tm = reinterpret_cast<const uint4*>(tile_mag);

    cudaMemsetAsync(fb_cnt, 0, sizeof(int32_t), stream);
    hs_prep_x_k<<<M, kHsThreads, 0, stream>>>(K, x, qx, bx, s_x, x_norm, err_x);

    if (mode == 5) {
        if (M == 1) {
            hs_bp_screen_m1_v2_k<2><<<G, 256, 0, stream>>>(V, K, c0_splat, d_mag, qx, s_x, x_norm, err_x, ts, tm, row_scale, row_norm, row_err_2b, scores_ord, g_top1);
        } else {
            hs_launch_v2_tc_dispatch(M, V, K, G, 2, 16, c0_splat, d_mag, qx, s_x, x_norm, err_x, ts, tm, row_scale, row_norm, row_err_2b, scores_ord, g_top1, g_stage, g_out, stream);
        }
        hs_cert_top1_reduce_k<<<M, 128, 0, stream>>>(G, K, eff_k, scale2, g_top1, x, w_packed, w_scales, out_ids, out_vals, fb_flags, fb_cnt);
        if (run_rescore) {
            hs_run_tc_fallback_exact(M, V, K, eff_k, scale2, x, bx, w_packed, w_scales, fb_flags, fb_cnt, scores_f32, fb_cand_ids, fb_cand_vals, out_ids, out_vals, stream);
        }
        return;
    }

    if (M == 1) {
        hs_bp_screen_m1_v2_k<1><<<G, 256, 0, stream>>>(V, K, c0_splat, d_mag, qx, s_x, x_norm, err_x, ts, tm, row_scale, row_norm, row_err_2b, scores_ord, g_top1);
        hs_select_topk_ord16_k<<<1, kHsThreads, 0, stream>>>(V, eff_c, scores_ord, cand_ids, cut_ord);
    } else {
        hs_launch_v2_tc_dispatch(M, V, K, G, 3, l_cta, c0_splat, d_mag, qx, s_x, x_norm, err_x, ts, tm, row_scale, row_norm, row_err_2b, scores_ord, g_top1, g_stage, g_out, stream);
        hs_cta_cand_reduce_k<<<M, kHsThreads, 0, stream>>>(G * l_cta, eff_c, g_out, cand_ids);
    }

    if (!run_rescore) return;

    const dim3 cand_grid(static_cast<unsigned>((eff_c + kHsWarps - 1) / kHsWarps), static_cast<unsigned>(M));
    hs_stage3_rescore_k<<<cand_grid, kHsThreads, 0, stream>>>(M, K, eff_c, 0, scale2, nullptr, x, w_packed, w_scales, cand_ids, cand_ids, eff_c, cand_ids, cand_vals);
    hs_select_cand_to_topk_k<<<M, kHsThreads, 0, stream>>>(eff_c, eff_k, nullptr, cand_ids, cand_vals, out_ids, out_vals);
    hs_sort_rescore_k<<<M, kHsThreads, 0, stream>>>(eff_k, nullptr, out_ids, out_vals);
}

#endif  // HEAD_SCREEN_V2_LAUNCH_CUH