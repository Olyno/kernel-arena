/* Deterministic C99 CPU oracle for speculative draft-tree construction:
 *   1. topk_logprobs_run: exact log-softmax over plain pre-softcap logits and
 *      strict (score desc, col asc) selection.
 *   2. markov_lattice_scores_run: pairwise rank-R transition matrix
 *      dot(succ_cb[cand[s, i]], pred_cb[cand[s+1, j]]).
 *   3. markov_draft_tree_build_run: single-pass best-first expansion up to
 *      tree_budget nodes (root=0) with strict (score desc, step asc, cand asc).
 *   4. tree_compact_kv_run: compacts accepted-branch KV rows into [0..L);
 *      safe in place when accept_path is strictly increasing (accept_path[i]>=i).
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

void topk_logprobs_run(
    int n_rows, int K, int topk,
    const float* logits,
    int32_t* out_ids, float* out_lp)
{
    if (n_rows <= 0 || K <= 0 || topk <= 0 || !logits || !out_ids || !out_lp) {
        return;
    }
    const int eff_k = topk < K ? topk : K;
    uint8_t* used = (uint8_t*)malloc((size_t)K);
    if (!used) {
        return;
    }
    for (int r = 0; r < n_rows; ++r) {
        const float* row = logits + (size_t)r * (size_t)K;
        float mx = -FLT_MAX;
        for (int j = 0; j < K; ++j) {
            if (row[j] > mx) {
                mx = row[j];
            }
            used[j] = 0u;
        }
        double sum_exp = 0.0;
        for (int j = 0; j < K; ++j) {
            sum_exp += exp((double)row[j] - (double)mx);
        }
        const double lse = (double)mx + log(sum_exp);
        for (int t = 0; t < eff_k; ++t) {
            float best = -INFINITY;
            int pick = -1;
            for (int j = 0; j < K; ++j) {
                if (!used[j] && row[j] > best) {
                    best = row[j];
                    pick = j;
                }
            }
            const size_t dst = (size_t)r * (size_t)topk + (size_t)t;
            out_ids[dst] = (int32_t)pick;
            out_lp[dst] = pick >= 0 ? (float)((double)row[pick] - lse) : -INFINITY;
            if (pick >= 0) {
                used[pick] = 1u;
            }
        }
        for (int t = eff_k; t < topk; ++t) {
            const size_t dst = (size_t)r * (size_t)topk + (size_t)t;
            out_ids[dst] = -1;
            out_lp[dst] = -INFINITY;
        }
    }
    free(used);
}

void markov_lattice_scores_run(
    int n_steps, int K, int R,
    const int32_t* cand_ids,
    const float* pred_cb, const float* succ_cb,
    float* out_trans)
{
    if (n_steps < 2 || K <= 0 || R <= 0 || !cand_ids || !pred_cb || !succ_cb || !out_trans) {
        return;
    }
    const int n_pairs = n_steps - 1;
    for (int s = 0; s < n_pairs; ++s) {
        const int32_t* left = cand_ids + (size_t)s * (size_t)K;
        const int32_t* right = cand_ids + (size_t)(s + 1) * (size_t)K;
        float* mat = out_trans + (size_t)s * (size_t)K * (size_t)K;
        for (int i = 0; i < K; ++i) {
            const float* sv = succ_cb + (size_t)left[i] * (size_t)R;
            for (int j = 0; j < K; ++j) {
                const float* pv = pred_cb + (size_t)right[j] * (size_t)R;
                double acc = 0.0;
                for (int r = 0; r < R; ++r) {
                    acc += (double)sv[r] * (double)pv[r];
                }
                mat[(size_t)i * (size_t)K + (size_t)j] = (float)acc;
            }
        }
    }
}

void markov_draft_tree_build_run(
    int n_steps, int K, int tree_budget,
    const int32_t* cand_ids,
    const float* step_lp,
    const float* trans_scores,
    int32_t* out_tok,
    int32_t* out_parent,
    int32_t* out_depth,
    float* out_score)
{
    if (tree_budget <= 0 || !out_tok || !out_parent || !out_depth || !out_score) {
        return;
    }
    const int max_n = tree_budget;
    int* node_step = (int*)malloc((size_t)max_n * sizeof(int));
    int* node_cand = (int*)malloc((size_t)max_n * sizeof(int));
    const int edge_cap = max_n * (K > 0 ? K : 1);
    uint8_t* edge_used = (uint8_t*)calloc((size_t)edge_cap, 1u);
    if (!node_step || !node_cand || !edge_used) {
        free(node_step);
        free(node_cand);
        free(edge_used);
        return;
    }

    out_tok[0] = -1;
    out_parent[0] = -1;
    out_depth[0] = 0;
    out_score[0] = 0.0f;
    node_step[0] = -1;
    node_cand[0] = -1;
    int count = 1;

    while (count < max_n) {
        float best_s = -INFINITY;
        int best_p = -1;
        int best_step = 0;
        int best_j = 0;
        for (int p = 0; p < count; ++p) {
            const int s = node_step[p] + 1;
            if (s >= n_steps || K <= 0 || !cand_ids || !step_lp) {
                continue;
            }
            const float pscore = out_score[p];
            const int pi = node_cand[p];
            for (int j = 0; j < K; ++j) {
                const int eid = p * K + j;
                if (edge_used[eid]) {
                    continue;
                }
                const float bonus = (s > 0 && trans_scores)
                    ? trans_scores[((size_t)(s - 1) * (size_t)K + (size_t)pi) * (size_t)K + (size_t)j]
                    : 0.0f;
                const float sc = pscore + step_lp[(size_t)s * (size_t)K + (size_t)j] + bonus;
                const int better =
                    (best_p < 0) ||
                    (sc > best_s) ||
                    (sc == best_s && (s < best_step || (s == best_step && j < best_j)));
                if (better) {
                    best_s = sc;
                    best_p = p;
                    best_step = s;
                    best_j = j;
                }
            }
        }
        if (best_p < 0) {
            break;
        }
        edge_used[best_p * K + best_j] = 1u;
        out_tok[count] = cand_ids[(size_t)best_step * (size_t)K + (size_t)best_j];
        out_parent[count] = (int32_t)best_p;
        out_depth[count] = (int32_t)(best_step + 1);
        out_score[count] = best_s;
        node_step[count] = best_step;
        node_cand[count] = best_j;
        ++count;
    }

    for (int i = count; i < max_n; ++i) {
        out_tok[i] = -1;
        out_parent[i] = -1;
        out_depth[i] = -1;
        out_score[i] = -INFINITY;
    }

    free(node_step);
    free(node_cand);
    free(edge_used);
}

void tree_compact_kv_run(
    int accept_len, int kv_dim,
    const int32_t* accept_path,
    const float* kv_src,
    float* kv_dst)
{
    if (accept_len <= 0 || kv_dim <= 0 || !accept_path || !kv_src || !kv_dst) {
        return;
    }
    for (int i = 0; i < accept_len; ++i) {
        const int src_idx = accept_path[i];
        if (src_idx < 0) {
            continue;
        }
        const float* srow = kv_src + (size_t)src_idx * (size_t)kv_dim;
        float* drow = kv_dst + (size_t)i * (size_t)kv_dim;
        if (drow == srow) {
            continue;
        }
        for (int d = 0; d < kv_dim; ++d) {
            drow[d] = srow[d];
        }
    }
}
