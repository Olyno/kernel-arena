// SM121 Challenger `attention_overlap` for attention/qsa_prefill_fa2: the unchanged
// D=32/D=64 cp.async staging kernel with its helpers and the generic fallback,
// carried verbatim from the frozen champion so every dispatch route outside the
// D=128 specialization replays bit-for-bit.
#pragma once

namespace {

__device__ __forceinline__ unsigned short fa2_f32_to_fp16_bits(float x) {
    const __half h = __float2half_rn(x);
    return *reinterpret_cast<const unsigned short*>(&h);
}

__device__ __forceinline__ void fa2_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                     "r"(fa2_smem_addr(smem_dst)), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void fa2_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void fa2_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

template <int HEAD_DIM, int HEADS_CTA, int MIN_CTAS_SM>
__global__ void __launch_bounds__(256, MIN_CTAS_SM)
fa2_cpasync_pipe_small_kernel(
    int seq_len, int Q_heads, int KV_heads,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out
) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr int K_SLICES = HEAD_DIM >> 4;
    constexpr int T_TILES = HEAD_DIM >> 3;
    constexpr int VPL = HEAD_DIM >> 5;
    constexpr int BC = 32;

    __shared__ alignas(16) unsigned short sK[BC][HEAD_DIM];
    __shared__ alignas(16) unsigned short sV[BC][HEAD_DIM];
    __shared__ alignas(16) float rawK[BC][HEAD_DIM];
    __shared__ alignas(16) float rawV[BC][HEAD_DIM];
    float (*sQScale)[16] = reinterpret_cast<float (*)[16]>(&rawK[0][0]);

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
    unsigned q_reg[K_SLICES][4];
#pragma unroll
    for (int ks = 0; ks < K_SLICES; ++ks) q_reg[ks][0] = q_reg[ks][1] = q_reg[ks][2] = q_reg[ks][3] = 0u;

    for (int qpair = 0; qpair < ((HEADS_CTA + 1) >> 1); ++qpair) {
        const int pp0 = qpair * 2, pp1 = pp0 + 1;
        const bool v0 = (head_base + pp0) < group && (pp0 < HEADS_CTA);
        const bool v1 = (head_base + pp1) < group && (pp1 < HEADS_CTA);
        for (int r = warp; r < 16; r += 8) {
            const int qr = q_row0 + r;
            auto stage_head = [&](int pp, bool vld, unsigned short (&dst)[BC][HEAD_DIM]) {
                const int hh = kvh * group + head_base + pp;
                const float* qrow = q + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                float qt[VPL], qm = 0.0f;
#pragma unroll
                for (int i = 0; i < VPL; ++i) {
                    const float qv = (vld && qr < seq_len) ? __ldg(&qrow[lane + i * 32]) : 0.0f;
                    qt[i] = qv; qm = fmaxf(qm, fabsf(qv));
                }
                qm = fa2_warp_max(qm);
                int qe = 0; if (qm > 0.0f) frexpf(qm, &qe);
                int qshift = (qm > 0.0f) ? (14 - qe) : 0;
                if (qshift > 120) qshift = 120; if (qshift < -120) qshift = -120;
                const float qup = ldexpf(1.0f, qshift);
                if (lane == 0 && pp < HEADS_CTA) sQScale[pp][r] = ldexpf(1.0f, -qshift);
#pragma unroll
                for (int i = 0; i < VPL; ++i) {
                    const int dim = lane + i * 32;
                    dst[r][fa2_swz_kv<HEAD_DIM>(r, dim)] = fa2_f32_to_fp16_bits(qt[i] * qup);
                }
            };
            stage_head(pp0, v0, sK);
            stage_head(pp1, v1, sV);
        }
        __syncthreads();
        const int m_id = lane >> 3, r_ld = (lane & 7) + ((m_id & 1) << 3), k_sub = (m_id >> 1) << 3;
        if (valid_w && (warp == pp0 || warp == pp1)) {
            const unsigned short (&src)[BC][HEAD_DIM] = (warp == pp0) ? sK : sV;
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                fa2_ldmatrix_x4(&src[r_ld][fa2_swz_kv<HEAD_DIM>(r_ld, ks * 16 + k_sub)],
                                q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3]);
            }
        }
        __syncthreads();
    }

    const float qdown0 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid]) : base_scale;
    const float qdown1 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid + 8]) : base_scale;
    __syncthreads();

    float o_acc[T_TILES][4];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) o_acc[t][0] = o_acc[t][1] = o_acc[t][2] = o_acc[t][3] = 0.0f;
    float m_row[2] = {-INFINITY, -INFINITY}, l_row[2] = {0.0f, 0.0f};

    const int last_qr = (q_row0 + 15 < seq_len - 1) ? (q_row0 + 15) : (seq_len - 1);
    const int max_pos = last_qr, n_tiles = (max_pos >= 0) ? ((max_pos + BC) / BC) : 0;
    const int total_kv_vec4 = BC * (HEAD_DIM >> 2), total_kv_elems = BC * HEAD_DIM;
    const bool kv_vec_ok = (HEAD_DIM & 3) == 0;
    auto stage_kv = [&](int tile_idx) {
        const int t0 = tile_idx * BC;
        if (kv_vec_ok) {
            for (int idx4 = tid_all; idx4 < total_kv_vec4; idx4 += 256) {
                const int b = idx4 / (HEAD_DIM >> 2), d4 = (idx4 % (HEAD_DIM >> 2)) << 2, tk = t0 + b;
                if (tk <= max_pos) {
                    const size_t base = (static_cast<size_t>(tk) * KV_heads + kvh) * HEAD_DIM + d4;
                    fa2_cp_async16(&rawK[b][d4], k + base); fa2_cp_async16(&rawV[b][d4], v + base);
                } else {
                    *reinterpret_cast<float4*>(&rawK[b][d4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<float4*>(&rawV[b][d4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            fa2_cp_commit();
        } else {
            for (int idx = tid_all; idx < total_kv_elems; idx += 256) {
                const int b = idx / HEAD_DIM, d = idx % HEAD_DIM, tk = t0 + b;
                if (tk <= max_pos) {
                    const size_t off = (static_cast<size_t>(tk) * KV_heads + kvh) * HEAD_DIM + d;
                    rawK[b][d] = k[off]; rawV[b][d] = v[off];
                } else { rawK[b][d] = 0.0f; rawV[b][d] = 0.0f; }
            }
        }
    };
    if (n_tiles > 0) stage_kv(0);

    const int m_id = lane >> 3, k_sub = (m_id & 1) << 3, n_sub = ((m_id >> 1) << 3) + (lane & 7);
    const int k_sub0 = ((m_id & 1) << 3) + (lane & 7), d_off_m = (m_id >> 1) << 3;

    for (int tile = 0; tile < n_tiles; ++tile) {
        if (kv_vec_ok) fa2_cp_wait<0>();
        __syncthreads();
        const int t0 = tile * BC, tile_len = (t0 + BC <= max_pos + 1) ? BC : (max_pos + 1 - t0);
        for (int idx2 = tid_all; idx2 < total_kv_elems / 2; idx2 += 256) {
            const int b = (idx2 * 2) / HEAD_DIM, d0 = (idx2 * 2) % HEAD_DIM;
            const int swz0 = fa2_swz_kv<HEAD_DIM>(b, d0), swz1 = fa2_swz_kv<HEAD_DIM>(b, d0 + 1);
            sK[b][swz0] = fa2_f32_to_fp16_bits(rawK[b][d0]); sK[b][swz1] = fa2_f32_to_fp16_bits(rawK[b][d0 + 1]);
            sV[b][swz0] = fa2_f32_to_fp16_bits(rawV[b][d0]); sV[b][swz1] = fa2_f32_to_fp16_bits(rawV[b][d0 + 1]);
        }
        __syncthreads();
        if (tile + 1 < n_tiles) stage_kv(tile + 1);

        if (valid_w) {
            float s_acc[4][4] = {};
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                const int k_base = ks * 16 + k_sub;
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    const int b_row = nt2 * 16 + n_sub; unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4(&sK[b_row][fa2_swz_kv<HEAD_DIM>(b_row, k_base)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2][0], s_acc[nt2 * 2][1], s_acc[nt2 * 2][2], s_acc[nt2 * 2][3], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1], s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b2, b3);
                }
            }
            unsigned pa[2][4];
#pragma unroll
            for (int r_idx = 0; r_idx < 2; ++r_idx) {
                const int qr = q_row0 + gid + r_idx * 8, s_lo = r_idx * 2;
                const float row_sc = (r_idx == 0) ? qdown0 : qdown1;
                float rmax = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int k0 = nt * 8 + tid * 2, col0 = t0 + k0;
                    s_acc[nt][s_lo] = (qr < seq_len && k0 < tile_len && col0 <= qr) ? (s_acc[nt][s_lo] * row_sc) : -INFINITY;
                    s_acc[nt][s_lo + 1] = (qr < seq_len && k0 + 1 < tile_len && col0 + 1 <= qr) ? (s_acc[nt][s_lo + 1] * row_sc) : -INFINITY;
                    rmax = fmaxf(rmax, fmaxf(s_acc[nt][s_lo], s_acc[nt][s_lo + 1]));
                }
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2)); rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                const bool has_valid = (rmax > -INFINITY);
                const float m_new = has_valid ? fmaxf(m_row[r_idx], rmax) : m_row[r_idx];
                const float alpha = (has_valid && m_row[r_idx] > -INFINITY) ? fa2_ex2_f32(m_row[r_idx] - m_new) : (has_valid ? 0.0f : 1.0f);
#pragma unroll
                for (int t = 0; t < T_TILES; ++t) { if (r_idx == 0) { o_acc[t][0] *= alpha; o_acc[t][1] *= alpha; } else { o_acc[t][2] *= alpha; o_acc[t][3] *= alpha; } }
                float rsum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float pv0 = (has_valid && s_acc[nt][s_lo] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][s_lo] - m_new) : 0.0f;
                    const float pv1 = (has_valid && s_acc[nt][s_lo + 1] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][s_lo + 1] - m_new) : 0.0f;
                    rsum += pv0 + pv1;
                    const unsigned pk = fa2_pack_fp16x2(pv0, pv1);
                    if (r_idx == 0) pa[nt >> 1][(nt & 1) << 1] = pk; else pa[nt >> 1][((nt & 1) << 1) | 1] = pk;
                }
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 2); rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
                if (has_valid) { l_row[r_idx] = l_row[r_idx] * alpha + rsum; m_row[r_idx] = m_new; }
            }
#pragma unroll
            for (int t = 0; t < T_TILES; t += 2) {
                const int d_sub = t * 8 + d_off_m;
                for (int vt = 0; vt < 2; ++vt) {
                    const int vr = vt * 16 + k_sub0; unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4_trans(&sV[vr][fa2_swz_kv<HEAD_DIM>(vr, d_sub)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(o_acc[t][0], o_acc[t][1], o_acc[t][2], o_acc[t][3], pa[vt][0], pa[vt][1], pa[vt][2], pa[vt][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(o_acc[t + 1][0], o_acc[t + 1][1], o_acc[t + 1][2], o_acc[t + 1][3], pa[vt][0], pa[vt][1], pa[vt][2], pa[vt][3], b2, b3);
                }
            }
        }
        __syncthreads();
    }

    float* smem_out0 = reinterpret_cast<float*>(&rawK[0][0]);
    float* smem_out1 = reinterpret_cast<float*>(&rawV[0][0]);
    const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    const bool out_vec_ok = (HEAD_DIM & 3) == 0;
    auto flush_head = [&](int pp, bool vld, const float* src) {
        if (!vld) return;
        const int hh = kvh * group + head_base + pp;
        for (int r = warp; r < 16; r += 8) {
            const int qr = q_row0 + r;
            if (qr < seq_len) {
                float* orow = out + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                if (out_vec_ok) {
                    for (int d0 = lane * 4; d0 < HEAD_DIM; d0 += 128)
                        *reinterpret_cast<float4*>(orow + d0) = *reinterpret_cast<const float4*>(src + r * HEAD_DIM + d0);
                } else {
                    for (int i = 0; i < VPL; ++i) { const int dim = lane + i * 32; orow[dim] = src[r * HEAD_DIM + dim]; }
                }
            }
        }
    };
    for (int qpair = 0; qpair < ((HEADS_CTA + 1) >> 1); ++qpair) {
        const int pp0 = qpair * 2, pp1 = pp0 + 1;
        const bool v0 = (head_base + pp0) < group && (pp0 < HEADS_CTA);
        const bool v1 = (head_base + pp1) < group && (pp1 < HEADS_CTA);
        if (valid_w && (warp == pp0 || warp == pp1)) {
            float* dst = (warp == pp0) ? smem_out0 : smem_out1;
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                const int d0 = t * 8 + tid * 2;
                dst[gid * HEAD_DIM + d0] = o_acc[t][0] * inv0; dst[gid * HEAD_DIM + d0 + 1] = o_acc[t][1] * inv0;
                dst[(gid + 8) * HEAD_DIM + d0] = o_acc[t][2] * inv1; dst[(gid + 8) * HEAD_DIM + d0 + 1] = o_acc[t][3] * inv1;
            }
        }
        __syncthreads();
        flush_head(pp0, v0, smem_out0);
        flush_head(pp1, v1, smem_out1);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
fa2_generic_kernel(
    int seq_len, int Q_heads, int KV_heads, int D,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ out
) {
    const int tq = static_cast<int>(blockIdx.x), qh = static_cast<int>(blockIdx.y), lane = static_cast<int>(threadIdx.x & 31u);
    if (tq >= seq_len || qh >= Q_heads) return;
    const int kvh = qh / (Q_heads / KV_heads), vpl = (D + 31) >> 5;
    const float scale = rsqrtf(static_cast<float>(D));
    const float* qp = q + (static_cast<size_t>(tq) * Q_heads + qh) * D;
    float qv[8] = {}, acc[8] = {}, m = -1e30f, l = 0.0f;
    for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) qv[i] = qp[d]; }
    for (int tk = 0; tk <= tq; ++tk) {
        const size_t kv_off = (static_cast<size_t>(tk) * KV_heads + kvh) * D; float dot = 0.0f;
        for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) dot += qv[i] * k[kv_off + d]; }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float sc = dot * scale, m_new = fmaxf(m, sc), alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f, p = expf(sc - m_new);
        l = l * alpha + p; m = m_new;
        for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) acc[i] = acc[i] * alpha + p * v[kv_off + d]; }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(tq) * Q_heads + qh) * D;
    for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) op[d] = acc[i] * inv_l; }
}

}  // namespace
