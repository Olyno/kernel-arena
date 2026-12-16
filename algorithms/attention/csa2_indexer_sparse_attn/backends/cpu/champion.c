#include <math.h>
#include <stdint.h>
#include <stdlib.h>

void csa2_indexer_sparse_attn_run(
    int q_tokens,
    int q_heads,
    int head_dim,
    int rope_dim,
    int n_kv,
    int top_k,
    float sm_scale,
    const float* q,
    const float* kv,
    const float* attn_sink,
    const float* rope_cos,
    const float* rope_sin,
    const int32_t* topk_idxs,
    float* out
) {
    const int nope_dim = head_dim - rope_dim;
    const int rope_pairs = rope_dim / 2;
    float* acc_o = (float*)malloc((size_t)head_dim * sizeof(float));
    if (!acc_o) return;

    for (int qt = 0; qt < q_tokens; ++qt) {
        const int32_t* idxs = topk_idxs + (size_t)qt * top_k;
        const float* rcos = rope_cos + (size_t)qt * rope_pairs;
        const float* rsin = rope_sin + (size_t)qt * rope_pairs;
        for (int qh = 0; qh < q_heads; ++qh) {
            const float* q_vec = q + ((size_t)qt * q_heads + qh) * head_dim;
            float* o_vec = out + ((size_t)qt * q_heads + qh) * head_dim;
            for (int d = 0; d < head_dim; ++d) acc_o[d] = 0.0f;

            float max_s = -1e30f;
            float sum_exp = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                const int kv_pos = idxs[j];
                if (kv_pos < 0 || kv_pos >= n_kv) continue;
                const float* kv_vec = kv + (size_t)kv_pos * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_vec[d] * kv_vec[d];
                }
                const float sc = dot * sm_scale;
                if (sc > max_s) {
                    const float scale_old = expf(max_s - sc);
                    sum_exp *= scale_old;
                    for (int d = 0; d < head_dim; ++d) acc_o[d] *= scale_old;
                    max_s = sc;
                }
                const float p = expf(sc - max_s);
                sum_exp += p;
                for (int d = 0; d < head_dim; ++d) {
                    acc_o[d] += p * kv_vec[d];
                }
            }

            sum_exp += expf(attn_sink[qh] - max_s);
            const float inv_sum = 1.0f / sum_exp;
            for (int d = 0; d < nope_dim; ++d) {
                o_vec[d] = acc_o[d] * inv_sum;
            }
            for (int p = 0; p < rope_pairs; ++p) {
                const float x0 = acc_o[nope_dim + 2 * p] * inv_sum;
                const float x1 = acc_o[nope_dim + 2 * p + 1] * inv_sum;
                const float c = rcos[p];
                const float s = rsin[p];
                o_vec[nope_dim + 2 * p] = c * x0 + s * x1;
                o_vec[nope_dim + 2 * p + 1] = -s * x0 + c * x1;
            }
        }
    }
    free(acc_o);
}
