#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* C99 CPU oracle for TreeWY / Twig parallel tree-structured Gated DeltaNet verification.
 *
 * For each head h and tree node u in [0, W) with topological parent p = parent_idx[u]
 * (-1 <= p < u, root/forest when p == -1), solves the exact recurrence
 *   S_u = alpha_u * S_p + beta_u * k_u * (v_u - alpha_u * S_p^T * k_u)^T
 *   out_u = S_u^T * q_u
 * via a single tree-masked unit lower-triangular WY system (I + A) W = B without
 * materializing per-node D x D state snapshots:
 *   g_{a->u} = prod_{x in (a, u]} alpha_x   (g_{u->u} = 1, 0 if a is not ancestor of u)
 *   G_u      = prod_{x in A(u) U {u}} alpha_x
 *   A[u, a]  = beta_u * g_{a->u} * dot(k_u, k_a)   (strict ancestors a in A(u))
 *   B[u]     = beta_u * (v_u - G_u * (S_0^T * k_u))
 *   C[u, a]  = g_{a->u} * dot(q_u, k_a)            (inclusive a in A(u) U {u})
 *   out[u]   = G_u * (S_0^T * q_u) + sum_{a} C[u, a] * W[a]
 */

static int tree_wy_validate_parents(const int w_nodes, const int32_t* parent_idx) {
    if (w_nodes <= 0 || parent_idx == NULL) return 0;

    for (int i = 0; i < w_nodes; ++i) {
        const int32_t par = parent_idx[i];
        if (par < -1 || par >= i) return 0;
    }
    return 1;
}

static float tree_wy_dot(const float* lhs, const float* rhs, const int dim) {
    float acc = 0.0f;
    for (int i = 0; i < dim; ++i) {
        acc += lhs[i] * rhs[i];
    }
    return acc;
}

void tree_wy_gdn_run(
    const int W,
    const int H,
    const int D,
    const float* state0,
    const float* q,
    const float* k,
    const float* v,
    const float* alpha,
    const float* beta,
    const int32_t* parent_idx,
    float* out
) {
    if (
        W <= 0
        || H <= 0
        || D <= 0
        || state0 == NULL
        || q == NULL
        || k == NULL
        || v == NULL
        || alpha == NULL
        || beta == NULL
        || out == NULL
        || !tree_wy_validate_parents(W, parent_idx)
    ) {
        return;
    }

    const size_t ww = (size_t)W * (size_t)W;
    const size_t wd = (size_t)W * (size_t)D;
    float* decay_mat = (float*)calloc(ww, sizeof(float));
    float* mat_a = (float*)calloc(ww, sizeof(float));
    float* mat_c = (float*)calloc(ww, sizeof(float));
    float* root_decay = (float*)malloc((size_t)W * sizeof(float));
    float* delta_w = (float*)malloc(wd * sizeof(float));
    float* qs0 = (float*)malloc(wd * sizeof(float));
    if (!decay_mat || !mat_a || !mat_c || !root_decay || !delta_w || !qs0) {
        free(decay_mat);
        free(mat_a);
        free(mat_c);
        free(root_decay);
        free(delta_w);
        free(qs0);
        return;
    }

    for (int head = 0; head < H; ++head) {
        const float* s0_ptr = state0 + (size_t)head * (size_t)D * (size_t)D;
        memset(decay_mat, 0, ww * sizeof(float));
        memset(mat_a, 0, ww * sizeof(float));
        memset(mat_c, 0, ww * sizeof(float));

        /* 1. Build cumulative tree decay table without dividing by alpha. */
        for (int node = 0; node < W; ++node) {
            const float a_node = alpha[node * H + head];
            decay_mat[(size_t)node * (size_t)W + (size_t)node] = 1.0f;
            float prod = a_node;
            int32_t anc = parent_idx[node];
            while (anc >= 0) {
                decay_mat[(size_t)node * (size_t)W + (size_t)anc] = prod;
                prod *= alpha[anc * H + head];
                anc = parent_idx[anc];
            }
            root_decay[node] = prod;
        }

        /* 2. Build tree-masked Gram matrices A (strict) and C (inclusive). */
        for (int node = 0; node < W; ++node) {
            const float* q_node = q + ((size_t)node * (size_t)H + (size_t)head) * (size_t)D;
            const float* k_node = k + ((size_t)node * (size_t)H + (size_t)head) * (size_t)D;
            const float b_node = beta[node * H + head];

            const float qk_self = tree_wy_dot(q_node, k_node, D);
            mat_c[(size_t)node * (size_t)W + (size_t)node] = qk_self;

            int32_t anc = parent_idx[node];
            while (anc >= 0) {
                const float g_val = decay_mat[(size_t)node * (size_t)W + (size_t)anc];
                const float* k_anc = k + ((size_t)anc * (size_t)H + (size_t)head) * (size_t)D;
                const size_t cell = (size_t)node * (size_t)W + (size_t)anc;
                mat_a[cell] = b_node * g_val * tree_wy_dot(k_node, k_anc, D);
                mat_c[cell] = g_val * tree_wy_dot(q_node, k_anc, D);
                anc = parent_idx[anc];
            }
        }

        /* 3. Form right-hand side B = beta * (v - G * S0^T k) and root readout G * S0^T q. */
        for (int node = 0; node < W; ++node) {
            const float* q_node = q + ((size_t)node * (size_t)H + (size_t)head) * (size_t)D;
            const float* k_node = k + ((size_t)node * (size_t)H + (size_t)head) * (size_t)D;
            const float* v_node = v + ((size_t)node * (size_t)H + (size_t)head) * (size_t)D;
            const float g_root = root_decay[node];
            const float b_node = beta[node * H + head];
            float* w_row = delta_w + (size_t)node * (size_t)D;
            float* qs0_row = qs0 + (size_t)node * (size_t)D;

            for (int col = 0; col < D; ++col) {
                float ks0 = 0.0f;
                float q_acc = 0.0f;
                for (int i = 0; i < D; ++i) {
                    const float sij = s0_ptr[(size_t)i * (size_t)D + (size_t)col];
                    ks0 += k_node[i] * sij;
                    q_acc += q_node[i] * sij;
                }
                w_row[col] = b_node * (v_node[col] - g_root * ks0);
                qs0_row[col] = g_root * q_acc;
            }
        }

        /* 4. Solve single tree-masked unit lower-triangular system (I + A) W = B. */
        for (int node = 0; node < W; ++node) {
            float* w_row = delta_w + (size_t)node * (size_t)D;
            int32_t anc = parent_idx[node];
            while (anc >= 0) {
                const float coef = mat_a[(size_t)node * (size_t)W + (size_t)anc];
                const float* w_anc = delta_w + (size_t)anc * (size_t)D;
                for (int col = 0; col < D; ++col) {
                    w_row[col] -= coef * w_anc[col];
                }
                anc = parent_idx[anc];
            }
        }

        /* 5. Emit outputs out = diag(G) (Q S0) + C W without state snapshots. */
        for (int node = 0; node < W; ++node) {
            const float* qs0_row = qs0 + (size_t)node * (size_t)D;
            float* out_row = out + ((size_t)node * (size_t)H + (size_t)head) * (size_t)D;
            for (int col = 0; col < D; ++col) {
                float acc = qs0_row[col]
                    + mat_c[(size_t)node * (size_t)W + (size_t)node]
                    * delta_w[(size_t)node * (size_t)D + (size_t)col];
                int32_t anc = parent_idx[node];
                while (anc >= 0) {
                    const float c_val = mat_c[(size_t)node * (size_t)W + (size_t)anc];
                    acc += c_val * delta_w[(size_t)anc * (size_t)D + (size_t)col];
                    anc = parent_idx[anc];
                }
                out_row[col] = acc;
            }
        }
    }

    free(decay_mat);
    free(mat_a);
    free(mat_c);
    free(root_decay);
    free(delta_w);
    free(qs0);
}
