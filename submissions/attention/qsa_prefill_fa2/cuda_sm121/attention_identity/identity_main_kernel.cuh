// SM121 Challenger `attention_identity` for attention/qsa_prefill_fa2: FP16 KV cast kernel
// and the full attention kernel. Bit-for-bit the frozen champion except for the identity
// rescaling bypass: the online-softmax KV-accumulator rescale (O *= alpha) is skipped only
// when the rescale factor is bitwise +1.0f for every affected accumulator row (exact
// equality on +1.0f, never an epsilon threshold). Multiplication by an exact +1.0f is the
// identity for every IEEE-754 value (normals, signed zeros, infinities, NaNs); under the
// harness's --use_fast_math build the only divergence class is subnormal accumulator
// entries, and those are unreachable with score-bounded inputs (rescale factors stay >=
// 2^-14 for the harness's bounded fills, so rescaled accumulator entries stay >= 2^-98,
// far above the subnormal floor) -- and any such entry that existed would be flushed to
// the same signed zero as the baseline's by the final 1/l_row multiply, since every valid
// row ends with l_row >= 1 (the tile holding the running maximum contributes
// ex2(+0) = 1.0) so its inverse lies in [0, 1]. Running-max updates, l_row normalization,
// masked-tile handling, signed zeros, reduction order and NaN/Inf semantics are unchanged.
#pragma once

namespace {

__global__ void __launch_bounds__(256, 4) fa2_cast_kv_fp16_kernel(
    int seq_len, int KV_heads, int D,
    const float* __restrict__ k,
    const float* __restrict__ v,
    __half* __restrict__ k_h,
    __half* __restrict__ v_h
) {
    // 16 threads per token (D=128 -> 8 elems = 16B uint4 store per thread) -> 16 tokens per 256-thread CTA.
    const int tid = static_cast<int>(threadIdx.x);
    const int tk = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
    const int kvh = static_cast<int>(blockIdx.y);
    if (tk >= seq_len || kvh >= KV_heads) return;

    const int d0 = (tid & 15) << 3;
    const size_t in_base = (static_cast<size_t>(tk) * KV_heads + kvh) * D + d0;
    const size_t out_base = (static_cast<size_t>(kvh) * seq_len + tk) * D;
    const int swz = d0 ^ ((tk & 7) << 3);

    const float4 k4a = __ldg(reinterpret_cast<const float4*>(k + in_base));
    const float4 k4b = __ldg(reinterpret_cast<const float4*>(k + in_base + 4));
    const float4 v4a = __ldg(reinterpret_cast<const float4*>(v + in_base));
    const float4 v4b = __ldg(reinterpret_cast<const float4*>(v + in_base + 4));

    *reinterpret_cast<uint4*>(k_h + out_base + swz) = make_uint4(
        fa2_pack_fp16x2(k4a.x, k4a.y), fa2_pack_fp16x2(k4a.z, k4a.w),
        fa2_pack_fp16x2(k4b.x, k4b.y), fa2_pack_fp16x2(k4b.z, k4b.w));
    *reinterpret_cast<uint4*>(v_h + out_base + swz) = make_uint4(
        fa2_pack_fp16x2(v4a.x, v4a.y), fa2_pack_fp16x2(v4a.z, v4a.w),
        fa2_pack_fp16x2(v4b.x, v4b.y), fa2_pack_fp16x2(v4b.z, v4b.w));
}

template <int HEAD_DIM, int HEADS_CTA, int MIN_CTAS_SM>
__global__ void __launch_bounds__(256, MIN_CTAS_SM)
fa2_sq48_min2_opt_kernel(
    int seq_len, int Q_heads, int KV_heads,
    const float* __restrict__ q,
    const __half* __restrict__ k_h,
    const __half* __restrict__ v_h,
    float* __restrict__ out
) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr int K_SLICES = HEAD_DIM >> 4;
    constexpr int T_TILES = HEAD_DIM >> 3;
    constexpr int VPL4 = HEAD_DIM >> 7;
    constexpr int BC = 32;

    __shared__ alignas(16) unsigned short sQ[HEADS_CTA][16][HEAD_DIM];
    __shared__ alignas(16) unsigned short sK[BC][HEAD_DIM];
    __shared__ alignas(16) unsigned short sV[BC][HEAD_DIM];
    float (*sQScale)[16] = reinterpret_cast<float (*)[16]>(&sK[0][0]);

    const int tid_all = static_cast<int>(threadIdx.x);
    const int lane = tid_all & 31;
    const int warp = tid_all >> 5;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int group = Q_heads / KV_heads;
    const int kvh = static_cast<int>(blockIdx.x);
    const int bx = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
    const int q_row0 = bx * 16;
    const int head_base = static_cast<int>(blockIdx.z) * HEADS_CTA;
    const float base_scale = rsqrtf(static_cast<float>(HEAD_DIM)) * kLog2E;

    const bool valid_w = (warp < HEADS_CTA) && (head_base + warp < group);

    if (valid_w) {
        const int hh = kvh * group + head_base + warp;
        for (int r = 0; r < 16; ++r) {
            const int qr = q_row0 + r;
            const float* qrow = q + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
            float4 qt[VPL4 > 0 ? VPL4 : 1];
            float qm = 0.0f;
            if (HEAD_DIM >= 128) {
                const float4* q4 = reinterpret_cast<const float4*>(qrow);
#pragma unroll
                for (int i = 0; i < (VPL4 > 0 ? VPL4 : 1); ++i) {
                    const float4 qv = (qr < seq_len) ? __ldg(q4 + i * 32 + lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    qt[i] = qv;
                    qm = fmaxf(qm, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
                }
            }
            qm = fa2_warp_max(qm);
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            int qshift = (qm > 0.0f) ? (14 - qe) : 0;
            if (qshift > 120) qshift = 120;
            if (qshift < -120) qshift = -120;
            const float qup = ldexpf(1.0f, qshift);
            if (lane == 0) sQScale[warp][r] = ldexpf(1.0f, -qshift);
            if (HEAD_DIM >= 128) {
#pragma unroll
                for (int i = 0; i < (VPL4 > 0 ? VPL4 : 1); ++i) {
                    const int d0 = (i * 32 + lane) * 4;
                    const unsigned lo = fa2_pack_fp16x2(qt[i].x * qup, qt[i].y * qup);
                    const unsigned hi = fa2_pack_fp16x2(qt[i].z * qup, qt[i].w * qup);
                    const int swz_d = (d0 & ~7) ^ ((r & ((HEAD_DIM >> 3) >= 8 ? 7 : ((HEAD_DIM >> 3) - 1))) << 3);
                    *reinterpret_cast<uint2*>(&sQ[warp][r][swz_d + (d0 & 4)]) = make_uint2(lo, hi);
                }
            }
        }
    }
    __syncthreads();

    const float qdown0 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid]) : base_scale;
    const float qdown1 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid + 8]) : base_scale;

    float o_acc[T_TILES][4];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
        o_acc[t][0] = o_acc[t][1] = o_acc[t][2] = o_acc[t][3] = 0.0f;
    }
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    const int last_qr = (q_row0 + 15 < seq_len - 1) ? (q_row0 + 15) : (seq_len - 1);
    const int max_pos = last_qr;
    const int n_tiles = (max_pos >= 0) ? ((max_pos + BC) / BC) : 0;
    const int total_chunks8 = BC * (HEAD_DIM >> 3);

    const int m_id = lane >> 3;
    const int k_sub = (m_id & 1) << 3;
    const int n_sub = ((m_id >> 1) << 3) + (lane & 7);
    const int r_ld_q = (lane & 7) + ((m_id & 1) << 3);
    const int k_sub_q = (m_id >> 1) << 3;
    const int k_sub0 = ((m_id & 1) << 3) + (lane & 7);
    const int d_off_m = (m_id >> 1) << 3;

    const size_t kv_head_off = static_cast<size_t>(kvh) * seq_len * HEAD_DIM;
    auto load_k_tile = [&](int t_idx) {
        const int t0_l = t_idx * BC;
        for (int idx8 = tid_all; idx8 < total_chunks8; idx8 += 256) {
            const int b = idx8 >> 4;
            const int c8 = (idx8 & 15) << 3;
            const int tk = t0_l + b;
            const bool pred = (tk <= max_pos);
            const size_t off = kv_head_off + static_cast<size_t>(pred ? tk : 0) * HEAD_DIM + c8;
            fa2_cp16_ca_z(&sK[b][c8], k_h + off, pred);
        }
        fa2_kv_commit();
    };
    auto load_v_tile = [&](int t_idx) {
        const int t0_l = t_idx * BC;
        for (int idx8 = tid_all; idx8 < total_chunks8; idx8 += 256) {
            const int b = idx8 >> 4;
            const int c8 = (idx8 & 15) << 3;
            const int tk = t0_l + b;
            const bool pred = (tk <= max_pos);
            const size_t off = kv_head_off + static_cast<size_t>(pred ? tk : 0) * HEAD_DIM + c8;
            fa2_cp16_ca_z(&sV[b][c8], v_h + off, pred);
        }
        fa2_kv_commit();
    };

    if (n_tiles > 0) {
        load_k_tile(0);
        load_v_tile(0);
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int t0 = tile * BC;
        const int tile_len = (t0 + BC <= max_pos + 1) ? BC : (max_pos + 1 - t0);

        fa2_kv_wait<1>();
        __syncthreads();

        float s_acc[4][4] = {};
        if (valid_w) {
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                unsigned q0, q1, q2, q3;
                fa2_ldmatrix_x4(&sQ[warp][r_ld_q][fa2_swz_kv<HEAD_DIM>(r_ld_q, ks * 16 + k_sub_q)], q0, q1, q2, q3);
                const int k_base = ks * 16 + k_sub;
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    const int b_row = nt2 * 16 + n_sub;
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4(&sK[b_row][fa2_swz_kv<HEAD_DIM>(b_row, k_base)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2][0], s_acc[nt2 * 2][1], s_acc[nt2 * 2][2],
                                          s_acc[nt2 * 2][3], q0, q1, q2, q3, b0, b1);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                          s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], q0, q1, q2, q3,
                                          b2, b3);
                }
            }
        }

        // Overlap sK[tile + 1] prefetch with softmax/PV after sV[tile] arrives and warps finish reading sK[tile].
        fa2_kv_wait<0>();
        __syncthreads();
        if (tile + 1 < n_tiles) {
            load_k_tile(tile + 1);
        }

        if (valid_w) {
            const bool full_tile = (q_row0 + 15 < seq_len) && (tile_len == BC) && (t0 + BC - 1 <= q_row0);
            unsigned pa[2][4];
            if (full_tile) {
                float rmax0 = -1e30f, rmax1 = -1e30f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
                rmax0 *= qdown0;
                rmax1 *= qdown1;

                const float m_new0 = fmaxf(m_row[0], rmax0);
                const float m_new1 = fmaxf(m_row[1], rmax1);
                const float alpha0 = (l_row[0] > 0.0f) ? fa2_ex2_f32(m_row[0] - m_new0) : 0.0f;
                const float alpha1 = (l_row[1] > 0.0f) ? fa2_ex2_f32(m_row[1] - m_new1) : 0.0f;

                // Identity rescaling bypass: multiplication by an exact bitwise +1.0f is
                // the identity; guard on exact equality, never an epsilon threshold.
                if ((alpha0 != 1.0f) || (alpha1 != 1.0f)) {
#pragma unroll
                    for (int t = 0; t < T_TILES; ++t) {
                        o_acc[t][0] *= alpha0; o_acc[t][1] *= alpha0;
                        o_acc[t][2] *= alpha1; o_acc[t][3] *= alpha1;
                    }
                }

                float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float p0 = fa2_ex2_f32(fmaf(s_acc[nt][0], qdown0, -m_new0));
                    const float p1 = fa2_ex2_f32(fmaf(s_acc[nt][1], qdown0, -m_new0));
                    const float p2 = fa2_ex2_f32(fmaf(s_acc[nt][2], qdown1, -m_new1));
                    const float p3 = fa2_ex2_f32(fmaf(s_acc[nt][3], qdown1, -m_new1));
                    rsum0 += p0 + p1;
                    rsum1 += p2 + p3;
                    pa[nt >> 1][(nt & 1) << 1] = fa2_pack_fp16x2(p0, p1);
                    pa[nt >> 1][((nt & 1) << 1) | 1] = fa2_pack_fp16x2(p2, p3);
                }
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
                l_row[0] = l_row[0] * alpha0 + rsum0;
                l_row[1] = l_row[1] * alpha1 + rsum1;
                m_row[0] = m_new0;
                m_row[1] = m_new1;
            } else {
                const int qr0 = q_row0 + gid;
                const int qr1 = qr0 + 8;
                float rmax0 = -INFINITY, rmax1 = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int k0 = nt * 8 + tid * 2;
                    const int col0 = t0 + k0;
                    s_acc[nt][0] = (qr0 < seq_len && k0 < tile_len && col0 <= qr0) ? (s_acc[nt][0] * qdown0) : -INFINITY;
                    s_acc[nt][1] = (qr0 < seq_len && k0 + 1 < tile_len && col0 + 1 <= qr0) ? (s_acc[nt][1] * qdown0) : -INFINITY;
                    s_acc[nt][2] = (qr1 < seq_len && k0 < tile_len && col0 <= qr1) ? (s_acc[nt][2] * qdown1) : -INFINITY;
                    s_acc[nt][3] = (qr1 < seq_len && k0 + 1 < tile_len && col0 + 1 <= qr1) ? (s_acc[nt][3] * qdown1) : -INFINITY;
                    rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));

                const bool hv0 = (rmax0 > -INFINITY), hv1 = (rmax1 > -INFINITY);
                const float m_new0 = hv0 ? fmaxf(m_row[0], rmax0) : m_row[0];
                const float m_new1 = hv1 ? fmaxf(m_row[1], rmax1) : m_row[1];
                const float alpha0 = (hv0 && m_row[0] > -INFINITY) ? fa2_ex2_f32(m_row[0] - m_new0) : (hv0 ? 0.0f : 1.0f);
                const float alpha1 = (hv1 && m_row[1] > -INFINITY) ? fa2_ex2_f32(m_row[1] - m_new1) : (hv1 ? 0.0f : 1.0f);

                // Identity rescaling bypass: an all-masked row yields an exact +1.0f
                // factor here; guard on exact equality, never an epsilon threshold.
                if ((alpha0 != 1.0f) || (alpha1 != 1.0f)) {
#pragma unroll
                    for (int t = 0; t < T_TILES; ++t) {
                        o_acc[t][0] *= alpha0; o_acc[t][1] *= alpha0;
                        o_acc[t][2] *= alpha1; o_acc[t][3] *= alpha1;
                    }
                }

                float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float pv0 = (hv0 && s_acc[nt][0] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][0] - m_new0) : 0.0f;
                    const float pv1 = (hv0 && s_acc[nt][1] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][1] - m_new0) : 0.0f;
                    const float pv2 = (hv1 && s_acc[nt][2] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][2] - m_new1) : 0.0f;
                    const float pv3 = (hv1 && s_acc[nt][3] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][3] - m_new1) : 0.0f;
                    rsum0 += pv0 + pv1;
                    rsum1 += pv2 + pv3;
                    pa[nt >> 1][(nt & 1) << 1] = fa2_pack_fp16x2(pv0, pv1);
                    pa[nt >> 1][((nt & 1) << 1) | 1] = fa2_pack_fp16x2(pv2, pv3);
                }
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
                if (hv0) { l_row[0] = l_row[0] * alpha0 + rsum0; m_row[0] = m_new0; }
                if (hv1) { l_row[1] = l_row[1] * alpha1 + rsum1; m_row[1] = m_new1; }
            }

#pragma unroll
            for (int t = 0; t < T_TILES; t += 2) {
                const int d_sub = t * 8 + d_off_m;
                {
                    const int vr = k_sub0;
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4_trans(&sV[vr][fa2_swz_kv<HEAD_DIM>(vr, d_sub)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(o_acc[t][0], o_acc[t][1], o_acc[t][2], o_acc[t][3],
                                          pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(o_acc[t + 1][0], o_acc[t + 1][1], o_acc[t + 1][2],
                                          o_acc[t + 1][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                                          b2, b3);
                }
                {
                    const int vr = 16 + k_sub0;
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4_trans(&sV[vr][fa2_swz_kv<HEAD_DIM>(vr, d_sub)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(o_acc[t][0], o_acc[t][1], o_acc[t][2], o_acc[t][3],
                                          pa[1][0], pa[1][1], pa[1][2], pa[1][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(o_acc[t + 1][0], o_acc[t + 1][1], o_acc[t + 1][2],
                                          o_acc[t + 1][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                                          b2, b3);
                }
            }
        }
        __syncthreads();
        if (tile + 1 < n_tiles) {
            load_v_tile(tile + 1);
        }
    }

    float* smem_out_base = reinterpret_cast<float*>(&sQ[0][0][0]);
    const float inv0 = (l_row[0] > 0.0f) ? __fdividef(1.0f, l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? __fdividef(1.0f, l_row[1]) : 0.0f;
    for (int batch = 0; batch < 2; ++batch) {
        const int h_lo = batch * 4;
        if (valid_w && warp >= h_lo && warp < h_lo + 4) {
            float* dst = smem_out_base + (warp - h_lo) * (16 * HEAD_DIM);
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                const int d0 = t * 8 + tid * 2;
                dst[gid * HEAD_DIM + d0] = o_acc[t][0] * inv0;
                dst[gid * HEAD_DIM + d0 + 1] = o_acc[t][1] * inv0;
                dst[(gid + 8) * HEAD_DIM + d0] = o_acc[t][2] * inv1;
                dst[(gid + 8) * HEAD_DIM + d0 + 1] = o_acc[t][3] * inv1;
            }
        }
        __syncthreads();
        for (int idx = warp; idx < 64; idx += 8) {
            const int lw = idx >> 4;
            const int r = idx & 15;
            const int hh_rel = h_lo + lw;
            if (hh_rel < HEADS_CTA && (head_base + hh_rel) < group) {
                const int qr = q_row0 + r;
                if (qr < seq_len) {
                    const int hh = kvh * group + head_base + hh_rel;
                    float* orow = out + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                    const float* srow = smem_out_base + lw * (16 * HEAD_DIM) + r * HEAD_DIM;
                    for (int d0 = lane * 4; d0 < HEAD_DIM; d0 += 128) {
                        *reinterpret_cast<float4*>(orow + d0) = *reinterpret_cast<const float4*>(srow + d0);
                    }
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace
