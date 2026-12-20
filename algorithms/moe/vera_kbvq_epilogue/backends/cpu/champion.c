#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* C99 Champion: routed-MoE output epilogue oracle.
 *
 * Per token, with active experts e_slot = expert_ids[t, slot], slot < top_k:
 *   1. Optional pre-rotation: xr = butterfly_givens(x[t]) — `rot_stages` butterfly stages
 *      of strictly orthogonal pair rotations (c*a - s*b, s*a + c*b) driven by thetas[].
 *   2. VeRA low-rank correction with shared u [inter, rank], v [hidden, rank] and a tiny
 *      per-expert scaling vector d_e [rank]:
 *      p[t, j] = sum_k v[k, j] * xr[t, k]; q[t, j] = sum_slot d[e_slot, j] * p[t, j];
 *      correction[row] = sum_j u[row, j] * q[t, j].  rank == 0 disables the term entirely.
 *   3. KBVQ per-expert additive output-bias correction sum_slot bias[e_slot, row],
 *      cancelling the additive drift of the summed top-k routed experts.
 *   4. FP4-friendly diagonal output channel gain: out *= mean_slot gain[e_slot, row].
 *   5. Sparse outlier residual: for every stored (expert, row, col, val) COO entry whose
 *      expert is active, out += val * xr[col] (~0.5% high-magnitude weights).
 */

static void butterfly_givens(
    float* xr, int hidden, int rot_stages, const float* thetas
) {
    const int half = hidden / 2;
    for (int s = 0; s < rot_stages; ++s) {
        const int step = hidden >> (s + 1);
        if (step <= 0) break;
        const float* th = thetas + (size_t)s * (size_t)half;
        for (int p = 0; p < half; ++p) {
            const int i = (p / step) * (2 * step) + (p % step);
            const int j = i + step;
            const float c = cosf(th[p]);
            const float sn = sinf(th[p]);
            const float a = xr[i];
            const float b = xr[j];
            xr[i] = c * a - sn * b;
            xr[j] = sn * a + c * b;
        }
    }
}

void vera_kbvq_epilogue_run(
    int num_tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    int rank,
    int nnz,
    int rotate,
    int rot_stages,
    const float* y,
    const float* x,
    const float* u,
    const float* v,
    const float* d,
    const float* bias,
    const float* gain,
    const int32_t* expert_ids,
    const int32_t* ot_expert,
    const int32_t* ot_row,
    const int32_t* ot_col,
    const float* ot_val,
    const float* thetas,
    float* out
) {
    (void)n_experts;
    float* xr = (float*)malloc((size_t)hidden * sizeof(float));
    float* q = (float*)malloc((size_t)(rank > 0 ? rank : 1) * sizeof(float));
    if (!xr || !q) {
        free(xr);
        free(q);
        return;
    }
    const float inv_k = (top_k > 0) ? 1.0f / (float)top_k : 0.0f;

    for (int t = 0; t < num_tokens; ++t) {
        const int32_t* ids = expert_ids + (size_t)t * (size_t)top_k;
        for (int k = 0; k < hidden; ++k) xr[k] = x[(size_t)t * (size_t)hidden + k];
        if (rotate) butterfly_givens(xr, hidden, rot_stages, thetas);

        for (int j = 0; j < rank; ++j) {
            float p = 0.0f;
            for (int k = 0; k < hidden; ++k) {
                p += v[(size_t)k * (size_t)rank + (size_t)j] * xr[k];
            }
            q[j] = 0.0f;
            for (int slot = 0; slot < top_k; ++slot) {
                const int e = ids[slot];
                q[j] += d[(size_t)e * (size_t)rank + (size_t)j] * p;
            }
        }

        float* out_row = out + (size_t)t * (size_t)inter;
        const float* y_row = y + (size_t)t * (size_t)inter;
        for (int r = 0; r < inter; ++r) {
            float acc = y_row[r];
            for (int j = 0; j < rank; ++j) {
                acc += u[(size_t)r * (size_t)rank + (size_t)j] * q[j];
            }
            float gsum = 0.0f;
            for (int slot = 0; slot < top_k; ++slot) {
                const int e = ids[slot];
                acc += bias[(size_t)e * (size_t)inter + (size_t)r];
                gsum += gain[(size_t)e * (size_t)inter + (size_t)r];
            }
            float res = 0.0f;
            for (int m = 0; m < nnz; ++m) {
                if (ot_row[m] != r) continue;
                for (int slot = 0; slot < top_k; ++slot) {
                    if (ot_expert[m] == ids[slot]) {
                        res += ot_val[m] * xr[ot_col[m]];
                        break;
                    }
                }
            }
            out_row[r] = acc * (gsum * inv_k) + res;
        }
    }
    free(xr);
    free(q);
}
