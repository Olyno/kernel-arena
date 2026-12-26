// SPDX-License-Identifier: Apache-2.0
// SM121a query-tiled K-split GQA tree-verify attention kernel (M=1..32).
// Four warps split the shared prefix round-robin using L1/L2-cached __ldg vector
// loads amortized across QT_TILE query tokens per CTA (only 2 CTA barriers total),
// then merge and run each query's draft-ancestor loop in parallel across warps.
// Supports linear causal, 5-bit packed remap (-1), and parent-index (-2) modes
// with exact per-query sliding-window bounds. Zero PTX spills, zero odd-UR.
#ifndef GQA_VERIFY_TREE_QTILE_CUH
#define GQA_VERIFY_TREE_QTILE_CUH

#include "gqa_verify_tree_helpers.cuh"

namespace {

template <int HEAD_DIM, int QT_TILE, int VEC_W>
__global__ void __launch_bounds__(kGvtThreads, (HEAD_DIM == 256 && QT_TILE == 4) ? 4 : 6) gvt_ksplit_qtile_kernel(
    const int q_tokens,
    const int Q_heads,
    const int KV_heads,
    const int prefix_len,
    const int window_left,
    const float scale,
    const float* __restrict__ q,
    const float* __restrict__ k_prefix,
    const float* __restrict__ v_prefix,
    const float* __restrict__ k_draft,
    const float* __restrict__ v_draft,
    const int32_t* __restrict__ tree_remap,
    float* __restrict__ out
) {
    using Traits = GvtVecTraits<VEC_W>;
    using Vec = typename Traits::Vec;

    constexpr int kVec = HEAD_DIM / (32 * VEC_W);
    static_assert(kVec >= 1 && kVec * 32 * VEC_W == HEAD_DIM, "HEAD_DIM must match lane vector width");
    static_assert(QT_TILE >= 1 && QT_TILE <= kGvtWarps, "QT_TILE must fit in 1..4 warps");

    __shared__ float s_m[kGvtWarps][QT_TILE];
    __shared__ float s_l[kGvtWarps][QT_TILE];
    __shared__ __align__(16) Vec s_acc[kGvtWarps][QT_TILE][kVec * 32];
    __shared__ int s_slots[QT_TILE][kGvtMaxQ];
    __shared__ int s_seq_sub[QT_TILE];
    __shared__ int s_base_sub[QT_TILE];
    __shared__ uint32_t s_remap[QT_TILE];
    __shared__ int s_pos_q[QT_TILE];
    __shared__ int s_pstart[QT_TILE];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int qt_base = static_cast<int>(blockIdx.x) * QT_TILE;
    const int qh = static_cast<int>(blockIdx.y);
    const int gqa_ratio = Q_heads / KV_heads;
    const int kvh = qh / gqa_ratio;
    const int tree_mode = gvt_tree_mode(tree_remap);
    const size_t kv_tok_stride = static_cast<size_t>(KV_heads) * static_cast<size_t>(HEAD_DIM);
    const size_t kvh_off = static_cast<size_t>(kvh) * static_cast<size_t>(HEAD_DIM);

    if (tid < QT_TILE) {
        const int qt_cur = qt_base + tid;

        if (qt_cur < q_tokens) {
            int row_mode = 0;
            int seq_sub = 0;
            int base_sub = 0;
            int pos_q = 0;
            int pstart = 0;
            uint32_t remap_packed = 0u;
            gvt_decode_tree_row(
                qt_cur, prefix_len, window_left, tree_remap,
                row_mode, seq_sub, base_sub, remap_packed, pos_q, pstart
            );

            if (row_mode == 2) {
                seq_sub = gvt_decode_parent_chain(qt_cur, q_tokens, tree_remap, s_slots[tid]);
                pos_q = prefix_len + (seq_sub > 0 ? seq_sub - 1 : 0);
                pstart = gvt_prefix_start(pos_q, prefix_len, window_left);
            }

            s_seq_sub[tid] = seq_sub;
            s_base_sub[tid] = base_sub;
            s_remap[tid] = remap_packed;
            s_pos_q[tid] = pos_q;
            s_pstart[tid] = pstart;
        } else {
            s_seq_sub[tid] = 0;
            s_base_sub[tid] = 0;
            s_remap[tid] = 0u;
            s_pos_q[tid] = prefix_len;
            s_pstart[tid] = prefix_len;
        }
    }

    __syncthreads();

    Vec q_reg[QT_TILE][kVec];
    Vec o_reg[QT_TILE][kVec];
    float m_reg[QT_TILE];
    float l_reg[QT_TILE];
    int pstart_r[QT_TILE];
    bool q_valid[QT_TILE];
    int min_pstart = prefix_len;

#pragma unroll
    for (int r = 0; r < QT_TILE; ++r) {
        const int qt_cur = qt_base + r;
        q_valid[r] = (qt_cur < q_tokens);
        pstart_r[r] = s_pstart[r];
        if (q_valid[r] && pstart_r[r] < min_pstart) min_pstart = pstart_r[r];
        m_reg[r] = -1e30f;
        l_reg[r] = 0.0f;

        const float* const qp = q + (static_cast<size_t>(qt_cur) * static_cast<size_t>(Q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(HEAD_DIM);

#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            o_reg[r][v] = Traits::zero();
            q_reg[r][v] = q_valid[r]
                ? __ldg(reinterpret_cast<const Vec*>(qp) + v * 32 + lane)
                : Traits::zero();
        }
    }

    // Prefix pass: 4 warps split [min_pstart, prefix_len) round-robin; zero barriers inside.
    // Load key_in before val_in so key registers die before value loads (cuts peak live regs).
    for (int pk = min_pstart + wid; pk < prefix_len; pk += kGvtWarps) {
        const size_t off = static_cast<size_t>(pk) * kv_tok_stride + kvh_off;
        float score_r[QT_TILE];

        {
            Vec key_in[kVec];

#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                key_in[v] = __ldg(reinterpret_cast<const Vec*>(k_prefix + off) + v * 32 + lane);
            }

#pragma unroll
            for (int r = 0; r < QT_TILE; ++r) {
                if (!q_valid[r] || pk < pstart_r[r]) {
                    score_r[r] = -1e30f;
                    continue;
                }

                float dot = 0.0f;

#pragma unroll
                for (int v = 0; v < kVec; ++v) {
                    dot = Traits::dot(q_reg[r][v], key_in[v], dot);
                }

                score_r[r] = gvt_warp_sum_f32(dot) * scale;
            }
        }

        Vec val_in[kVec];

#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            val_in[v] = __ldg(reinterpret_cast<const Vec*>(v_prefix + off) + v * 32 + lane);
        }

#pragma unroll
        for (int r = 0; r < QT_TILE; ++r) {
            if (!q_valid[r] || pk < pstart_r[r]) continue;

            const float score = score_r[r];
            const float max_new = fmaxf(score, m_reg[r]);
            const float alpha = (l_reg[r] > 0.0f) ? expf(m_reg[r] - max_new) : 0.0f;
            const float prob = expf(score - max_new);
            l_reg[r] = l_reg[r] * alpha + prob;
            m_reg[r] = max_new;

#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                Traits::accum(o_reg[r][v], val_in[v], prob, alpha);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < QT_TILE; ++r) {
        if (lane == 0) {
            s_m[wid][r] = m_reg[r];
            s_l[wid][r] = l_reg[r];
        }

#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            s_acc[wid][r][v * 32 + lane] = o_reg[r][v];
        }
    }

    __syncthreads();

    // Merge + draft-ancestor pass: warp wid owns query qt_base + wid in parallel.
    if (wid >= QT_TILE) return;

    const int qt_out = qt_base + wid;
    if (qt_out >= q_tokens) return;

    float m_all = -1e30f;

#pragma unroll
    for (int w = 0; w < kGvtWarps; ++w) {
        if (s_l[w][wid] > 0.0f) m_all = fmaxf(m_all, s_m[w][wid]);
    }

    float l_all = 0.0f;
    Vec out_v[kVec];

#pragma unroll
    for (int v = 0; v < kVec; ++v) {
        out_v[v] = Traits::zero();
    }

#pragma unroll
    for (int w = 0; w < kGvtWarps; ++w) {
        const float lw = s_l[w][wid];
        if (lw <= 0.0f) continue;

        const float fac = expf(s_m[w][wid] - m_all);
        l_all = fmaf(lw, fac, l_all);

#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            Traits::accum(out_v[v], s_acc[w][wid][v * 32 + lane], fac, 1.0f);
        }
    }

    const int seq_sub = s_seq_sub[wid];
    const int base_sub = s_base_sub[wid];
    const uint32_t remap_packed = s_remap[wid];
    const int pos_q = s_pos_q[wid];
    const size_t qo_off = (static_cast<size_t>(qt_out) * static_cast<size_t>(Q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(HEAD_DIM);
    Vec q_draft[kVec];

#pragma unroll
    for (int v = 0; v < kVec; ++v) {
        q_draft[v] = __ldg(reinterpret_cast<const Vec*>(q + qo_off) + v * 32 + lane);
    }

    for (int step_idx = 0; step_idx < seq_sub; ++step_idx) {
        const int pos_k = prefix_len + step_idx;
        if (window_left >= 0 && pos_k < pos_q - window_left) continue;
        const int slot = gvt_draft_slot(step_idx, tree_mode, base_sub, remap_packed, s_slots[wid], q_tokens);
        if (slot < 0) continue;

        const size_t off = static_cast<size_t>(slot) * kv_tok_stride + kvh_off;
        float dot = 0.0f;

        {
            Vec key_in[kVec];

#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                key_in[v] = __ldg(reinterpret_cast<const Vec*>(k_draft + off) + v * 32 + lane);
                dot = Traits::dot(q_draft[v], key_in[v], dot);
            }
        }

        const float score = gvt_warp_sum_f32(dot) * scale;
        const float max_new = fmaxf(score, m_all);
        const float alpha = (l_all > 0.0f) ? expf(m_all - max_new) : 0.0f;
        const float prob = expf(score - max_new);
        l_all = l_all * alpha + prob;
        m_all = max_new;

#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            const Vec val_v = __ldg(reinterpret_cast<const Vec*>(v_draft + off) + v * 32 + lane);
            Traits::accum(out_v[v], val_v, prob, alpha);
        }
    }

    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    Vec* const out_vec_ptr = reinterpret_cast<Vec*>(out + qo_off);

#pragma unroll
    for (int v = 0; v < kVec; ++v) {
        out_vec_ptr[v * 32 + lane] = Traits::scale(out_v[v], inv_l);
    }
}

}  // namespace

#endif  // GQA_VERIFY_TREE_QTILE_CUH
