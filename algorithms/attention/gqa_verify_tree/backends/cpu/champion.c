/* SPDX-License-Identifier: Apache-2.0 */
/* Adapted from the gqa16_decode tree-verify remap design by Layr Labs. */
/* C99 CPU oracle for geometry-parameterized GQA tree-verify attention (M=1..32). */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

enum {
    GVT_MAX_Q = 32,
    GVT_REMAP_PACKED_TAG = -1,
    GVT_REMAP_PARENT_TAG = -2,
    GVT_PACKED_DEPTH_LIMIT = 6
};

static int gvt_compute_prefix_start(const int pos_q, const int prefix_len, const int window_left) {
    int prefix_start = 0;

    if (window_left >= 0 && pos_q > window_left) {
        prefix_start = pos_q - window_left;
    }

    if (prefix_start > prefix_len) prefix_start = prefix_len;
    return prefix_start;
}

static int gvt_decode_parent_chain(
    const int query_token,
    const int q_tokens,
    const int32_t* const tree_remap,
    int* const slots
) {
    int rev[GVT_MAX_Q];
    int depth = 0;
    int cur = query_token;
    uint32_t visited = 0u;

    while (cur >= 0 && cur < q_tokens && depth < q_tokens) {
        const uint32_t bit = 1u << cur;
        if ((visited & bit) != 0u) break;
        visited |= bit;
        rev[depth] = cur;
        ++depth;
        cur = tree_remap[1 + cur];
    }

    for (int i = 0; i < depth; ++i) {
        slots[i] = rev[depth - 1 - i];
    }

    return depth;
}

static void gvt_online_step(
    const int D,
    const float* const key_ptr,
    const float* const val_ptr,
    const float* const query_ptr,
    const float scale,
    float* const max_ptr,
    float* const sum_ptr,
    float* const out_ptr
) {
    float dot = 0.0f;

    for (int i = 0; i < D; ++i) {
        dot += query_ptr[i] * key_ptr[i];
    }

    const float score = dot * scale;
    const float max_old = *max_ptr;
    const float sum_old = *sum_ptr;
    const float max_new = (score > max_old) ? score : max_old;
    const float alpha = (sum_old > 0.0f) ? expf(max_old - max_new) : 0.0f;
    const float weight = expf(score - max_new);

    *sum_ptr = sum_old * alpha + weight;
    *max_ptr = max_new;

    for (int i = 0; i < D; ++i) {
        out_ptr[i] = out_ptr[i] * alpha + weight * val_ptr[i];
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
    if (
        q_tokens <= 0
        || q_tokens > GVT_MAX_Q
        || Q_heads <= 0
        || KV_heads <= 0
        || D <= 0
    ) {
        return;
    }

    if ((Q_heads % KV_heads) != 0 || prefix_len < 0) {
        return;
    }

    if (q == NULL || k_draft == NULL || v_draft == NULL || out == NULL) {
        return;
    }

    if (prefix_len > 0 && (k_prefix == NULL || v_prefix == NULL)) {
        return;
    }

    const int gqa_ratio = Q_heads / KV_heads;
    const float scale = 1.0f / sqrtf((float)D);
    const int tree_mode = (tree_remap == NULL)
        ? 0
        : (tree_remap[0] == GVT_REMAP_PACKED_TAG
            ? 1
            : (tree_remap[0] == GVT_REMAP_PARENT_TAG ? 2 : 0));
    const size_t kv_tok_stride = (size_t)KV_heads * (size_t)D;

    for (int qt = 0; qt < q_tokens; ++qt) {
        int slots[GVT_MAX_Q];
        int seq_sub = qt + 1;
        int base_sub = 0;
        uint32_t remap_packed = 0u;
        int pos_q = prefix_len + qt;

        if (tree_mode == 1) {
            seq_sub = tree_remap[1 + 3 * qt + 0];
            base_sub = tree_remap[1 + 3 * qt + 1];
            remap_packed = (uint32_t)tree_remap[1 + 3 * qt + 2];
            if (seq_sub < 0) seq_sub = 0;
            pos_q = prefix_len + (seq_sub > 0 ? seq_sub - 1 : 0);
        } else if (tree_mode == 2) {
            seq_sub = gvt_decode_parent_chain(qt, q_tokens, tree_remap, slots);
            pos_q = prefix_len + (seq_sub > 0 ? seq_sub - 1 : 0);
        }

        const int prefix_start = gvt_compute_prefix_start(pos_q, prefix_len, window_left);

        for (int qh = 0; qh < Q_heads; ++qh) {
            const int kvh = qh / gqa_ratio;
            const size_t qo_off = ((size_t)qt * (size_t)Q_heads + (size_t)qh) * (size_t)D;
            const float* const query_ptr = q + qo_off;
            float* const out_ptr = out + qo_off;

            for (int i = 0; i < D; ++i) {
                out_ptr[i] = 0.0f;
            }

            float max_score = -1e30f;
            float sum_exp = 0.0f;

            for (int pk = prefix_start; pk < prefix_len; ++pk) {
                const size_t koff = (size_t)pk * kv_tok_stride + (size_t)kvh * (size_t)D;
                gvt_online_step(
                    D,
                    k_prefix + koff,
                    v_prefix + koff,
                    query_ptr,
                    scale,
                    &max_score,
                    &sum_exp,
                    out_ptr
                );
            }

            for (int j = 0; j < seq_sub; ++j) {
                const int pos_k = prefix_len + j;
                if (window_left >= 0 && pos_k < pos_q - window_left) continue;

                int slot = j;
                if (tree_mode == 1) {
                    slot = (j < GVT_PACKED_DEPTH_LIMIT)
                        ? (base_sub + (int)((remap_packed >> (5 * j)) & 0x1Fu))
                        : (base_sub + j);
                } else if (tree_mode == 2) {
                    slot = slots[j];
                }

                if (slot < 0 || slot >= q_tokens) continue;

                const size_t doff = (size_t)slot * kv_tok_stride + (size_t)kvh * (size_t)D;
                gvt_online_step(
                    D,
                    k_draft + doff,
                    v_draft + doff,
                    query_ptr,
                    scale,
                    &max_score,
                    &sum_exp,
                    out_ptr
                );
            }

            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

            for (int i = 0; i < D; ++i) {
                out_ptr[i] *= inv_sum;
            }
        }
    }
}
