/* Geometry-generic C99 champion & oracle for mlp/cats_maskedfold: CATS+MaskedFold with
 * TEAL gate-first magnitude thresholding for gated SwiGLU MLPs.
 *
 * Intermediate neurons are grouped into fold tiles of `fold_tile` consecutive channels.
 * The gate projection is always evaluated first: g_j = s_gate[j] * dot(q_gate_j, x).
 * A tile is closed when max_j |g_j| over its neurons stays at or below gate_thr (TEAL
 * gate-first magnitude test). Closed tiles never load their W_up rows and their W_down
 * column chunks stay in DRAM: the offline-folded static-mean bias vector static_bias[T]
 * (expected closed-gate contribution sum_j mean(h_j) * s_down[j] * q_down_j) is added to
 * the output instead, which is what skips 30-50% of W_up/W_down tile loads at calibrated
 * thresholds. Open tiles run the full path: u_j = s_up[j] * dot(q_up_j, x),
 * h_j = silu(g_j) * u_j, out[h] += s_down[j] * q_down[h][j] * h_j.
 *
 * Weights follow the INT8 row-scale code w = s * q. The skip decision only inspects gate
 * responses and geometry, never weight bits, so NVFP4 block scales and sub-4-bit trellis
 * payloads stack behind the same (row, scale) geometry without touching this logic.
 * No model-name branches: hidden, inter, fold_tile and the threshold parameterize all.
 *
 * w_down is output-row-major with neurons of one fold tile stored as one contiguous
 * chunk: w_down[h * inter + T * fold_tile + i] -- exactly the byte order the SM121a
 * kernel skips or streams as a tile.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static float cmf_silu(float g) {
    return g / (1.0f + expf(-g));
}

static float cmf_dot_i8f(const int8_t* q, const float* v, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        acc += (float)q[i] * v[i];
    }
    return acc;
}

static int cmf_tile_span(int inter, int fold_tile, int tile) {
    const int base = tile * fold_tile;
    const int rest = inter - base;
    return rest < fold_tile ? rest : fold_tile;
}

void cats_maskedfold_run(
    int tokens,
    int hidden,
    int inter,
    int fold_tile,
    float gate_thr,
    const float* x,
    const int8_t* w_gate,
    const float* s_gate,
    const int8_t* w_up,
    const float* s_up,
    const int8_t* w_down,
    const float* s_down,
    const float* static_bias,
    float* out
) {
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || fold_tile <= 0) return;

    const int n_tiles = (inter + fold_tile - 1) / fold_tile;
    float* hbuf = (float*)malloc((size_t)inter * sizeof(float));
    unsigned char* closed = (unsigned char*)malloc((size_t)n_tiles * sizeof(unsigned char));
    if (!hbuf || !closed) {
        free(hbuf);
        free(closed);
        return;
    }

    for (int t = 0; t < tokens; ++t) {
        const float* x_row = x + (size_t)t * (size_t)hidden;
        float* out_row = out + (size_t)t * (size_t)hidden;

        for (int j = 0; j < inter; ++j) {
            const float g = cmf_dot_i8f(w_gate + (size_t)j * (size_t)hidden, x_row, hidden);
            hbuf[j] = g * s_gate[j];
        }
        for (int T = 0; T < n_tiles; ++T) {
            const int base = T * fold_tile;
            const int len = cmf_tile_span(inter, fold_tile, T);
            float m = 0.0f;
            for (int i = 0; i < len; ++i) {
                const float a = fabsf(hbuf[base + i]);
                if (a > m) m = a;
            }
            closed[T] = (unsigned char)(m <= gate_thr);
        }
        for (int j = 0; j < inter; ++j) {
            if (closed[j / fold_tile]) continue;
            const float u = cmf_dot_i8f(w_up + (size_t)j * (size_t)hidden, x_row, hidden);
            hbuf[j] = cmf_silu(hbuf[j]) * (u * s_up[j]);
        }

        for (int h = 0; h < hidden; ++h) {
            const int8_t* w_row = w_down + (size_t)h * (size_t)inter;
            float total = 0.0f;
            for (int T = 0; T < n_tiles; ++T) {
                if (closed[T]) {
                    total += static_bias[(size_t)T * (size_t)hidden + (size_t)h];
                    continue;
                }
                const int base = T * fold_tile;
                const int len = cmf_tile_span(inter, fold_tile, T);
                for (int i = 0; i < len; ++i) {
                    const int j = base + i;
                    total += (s_down[j] * (float)w_row[j]) * hbuf[j];
                }
            }
            out_row[h] = total;
        }
    }
    free(hbuf);
    free(closed);
}
