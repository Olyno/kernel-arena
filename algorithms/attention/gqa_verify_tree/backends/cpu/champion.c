/* SPDX-License-Identifier: Apache-2.0 */
/* Adapted from the gqa16_decode tree-verify remap design by Layr Labs. */
/* C99 CPU oracle for geometry-parameterized GQA tree-verify attention (M=1..32). */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static void gvt_online_step(
    int D,
    const float* kp,
    const float* vp,
    const float* qp,
    float scale,
    float* m_ptr,
    float* l_ptr,
    float* op
) {
    float dot = 0.0f;
    for (int d = 0; d < D; ++d) {
        dot += qp[d] * kp[d];
    }
    const float sc = dot * scale;
    const float m_old = *m_ptr;
    const float l_old = *l_ptr;
    const float m_new = (sc > m_old) ? sc : m_old;
    const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
    const float p = expf(sc - m_new);
    *l_ptr = l_old * alpha + p;
    *m_ptr = m_new;
    for (int d = 0; d < D; ++d) {
        op[d] = op[d] * alpha + p * vp[d];
    }
}

void gqa_verify_tree_run(
    int q_tokens,
    int Q_heads,
    int KV_heads,
    int D,
    int prefix_len,
    int window_left,
    const float* q,
    const float* k_prefix,
    const float* v_prefix,
    const float* k_draft,
    const float* v_draft,
    const int32_t* tree_remap,
    float* out
) {
    if (q_tokens <= 0 || q_tokens > 32 || Q_heads <= 0 || KV_heads <= 0 || D <= 0) return;
    if ((Q_heads % KV_heads) != 0 || prefix_len < 0) return;
    if (!q || !k_draft || !v_draft || !out) return;
    if (prefix_len > 0 && (!k_prefix || !v_prefix)) return;

    const int gqa = Q_heads / KV_heads;
    const float scale = 1.0f / sqrtf((float)D);
    const int use_tree = (tree_remap != NULL && tree_remap[0] == -1);
    const size_t kv_tok_stride = (size_t)KV_heads * (size_t)D;

    for (int qt = 0; qt < q_tokens; ++qt) {
        int seq_sub = qt + 1;
        int base_sub = 0;
        uint32_t remap_packed = 0u;
        int pos_q = prefix_len + qt;
        if (use_tree) {
            seq_sub = tree_remap[1 + 3 * qt + 0];
            base_sub = tree_remap[1 + 3 * qt + 1];
            remap_packed = (uint32_t)tree_remap[1 + 3 * qt + 2];
            if (seq_sub < 0) seq_sub = 0;
            pos_q = prefix_len + (seq_sub > 0 ? seq_sub - 1 : 0);
        }
        int prefix_start = 0;
        if (window_left >= 0 && pos_q > window_left) {
            prefix_start = pos_q - window_left;
        }
        if (prefix_start > prefix_len) prefix_start = prefix_len;

        for (int qh = 0; qh < Q_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* qp = q + ((size_t)qt * (size_t)Q_heads + (size_t)qh) * (size_t)D;
            float* op = out + ((size_t)qt * (size_t)Q_heads + (size_t)qh) * (size_t)D;
            for (int d = 0; d < D; ++d) op[d] = 0.0f;

            float m = -1e30f;
            float l = 0.0f;

            for (int pk = prefix_start; pk < prefix_len; ++pk) {
                const size_t koff = (size_t)pk * kv_tok_stride + (size_t)kvh * (size_t)D;
                gvt_online_step(D, k_prefix + koff, v_prefix + koff, qp, scale, &m, &l, op);
            }

            if (use_tree) {
                for (int j = 0; j < seq_sub; ++j) {
                    const int pos_k = prefix_len + j;
                    if (window_left >= 0 && pos_k < pos_q - window_left) continue;
                    const int slot = (j < 6)
                        ? (base_sub + (int)((remap_packed >> (5 * j)) & 0x1Fu))
                        : (base_sub + j);
                    if (slot < 0 || slot >= q_tokens) continue;
                    const size_t doff = (size_t)slot * kv_tok_stride + (size_t)kvh * (size_t)D;
                    gvt_online_step(D, k_draft + doff, v_draft + doff, qp, scale, &m, &l, op);
                }
            } else {
                for (int j = 0; j <= qt; ++j) {
                    const int pos_k = prefix_len + j;
                    if (window_left >= 0 && pos_k < pos_q - window_left) continue;
                    const size_t doff = (size_t)j * kv_tok_stride + (size_t)kvh * (size_t)D;
                    gvt_online_step(D, k_draft + doff, v_draft + doff, qp, scale, &m, &l, op);
                }
            }

            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int d = 0; d < D; ++d) op[d] *= inv_l;
        }
    }
}
