#include <math.h>
#include <stddef.h>
#include <stdlib.h>

/* C99 oracle: Fused MicroLoop SwiGLU + Dreamer OASIS softmax1 Depth Attention step. */
void flagship_microloop_run(
    int H,
    int I,
    int P,
    int n_heads,
    const float* x,
    const float* rms_w,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    const float* hist,
    const float* w_q,
    const float* w_k,
    const float* w_v,
    const float* w_o,
    float* out
) {
    if (H <= 0 || I <= 0 || P <= 0 || n_heads <= 0) return;
    float* h_in = (float*)malloc((size_t)H * sizeof(float));
    float* mid = (float*)malloc((size_t)I * sizeof(float));
    float* x1 = (float*)malloc((size_t)H * sizeof(float));
    float* q = (float*)malloc((size_t)H * sizeof(float));
    float* ks = (float*)malloc((size_t)P * (size_t)H * sizeof(float));
    float* vs = (float*)malloc((size_t)P * (size_t)H * sizeof(float));
    float* mixed = (float*)malloc((size_t)H * sizeof(float));
    if (!h_in || !mid || !x1 || !q || !ks || !vs || !mixed) {
        free(h_in); free(mid); free(x1); free(q); free(ks); free(vs); free(mixed);
        return;
    }

    double ss = 0.0;
    for (int j = 0; j < H; ++j) ss += (double)x[j] * (double)x[j];
    float inv = (float)(1.0 / sqrt(ss / (double)H + 1e-6));
    for (int j = 0; j < H; ++j) h_in[j] = x[j] * inv * rms_w[j];

    for (int r = 0; r < I; ++r) {
        double sg = 0.0, su = 0.0;
        const float* wg = w_gate + (size_t)r * H;
        const float* wu = w_up + (size_t)r * H;
        for (int j = 0; j < H; ++j) {
            sg += (double)wg[j] * (double)h_in[j];
            su += (double)wu[j] * (double)h_in[j];
        }
        float g = (float)sg;
        float silu_g = g / (1.0f + expf(-g));
        mid[r] = silu_g * (float)su;
    }

    for (int c = 0; c < H; ++c) {
        double sd = 0.0;
        const float* wd = w_down + (size_t)c * I;
        for (int r = 0; r < I; ++r) sd += (double)wd[r] * (double)mid[r];
        x1[c] = x[c] + 0.25f * (float)sd;
    }

    for (int c = 0; c < H; ++c) {
        double sq = 0.0;
        const float* rq = w_q + (size_t)c * H;
        for (int j = 0; j < H; ++j) sq += (double)rq[j] * (double)x1[j];
        q[c] = (float)sq;
        mixed[c] = 0.0f;
    }

    for (int p = 0; p < P; ++p) {
        const float* hp = hist + (size_t)p * H;
        for (int c = 0; c < H; ++c) {
            double sk = 0.0, sv = 0.0;
            const float* rk = w_k + (size_t)c * H;
            const float* rv = w_v + (size_t)c * H;
            for (int j = 0; j < H; ++j) {
                sk += (double)rk[j] * (double)hp[j];
                sv += (double)rv[j] * (double)hp[j];
            }
            ks[(size_t)p * H + c] = (float)sk;
            vs[(size_t)p * H + c] = (float)sv;
        }
    }

    const int hd = H / n_heads;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)(hd > 0 ? hd : 1));
    double* scores = (double*)malloc((size_t)P * sizeof(double));
    for (int hi = 0; hi < n_heads; ++hi) {
        const int base = hi * hd;
        double max_v = 0.0;
        for (int p = 0; p < P; ++p) {
            double dot = 0.0;
            for (int d = 0; d < hd; ++d) {
                dot += (double)q[base + d] * (double)ks[(size_t)p * H + base + d];
            }
            double sc = dot * (double)inv_sqrt_hd;
            scores[p] = sc;
            if (sc > max_v) max_v = sc;
        }
        double denom = exp(-max_v);
        for (int p = 0; p < P; ++p) denom += exp(scores[p] - max_v);
        double inv_d = (denom > 1e-12) ? (1.0 / denom) : 1e12;
        for (int p = 0; p < P; ++p) {
            float wp = (float)(exp(scores[p] - max_v) * inv_d);
            for (int d = 0; d < hd; ++d) {
                mixed[base + d] += wp * vs[(size_t)p * H + base + d];
            }
        }
    }
    free(scores);

    for (int c = 0; c < H; ++c) {
        double so = 0.0;
        const float* ro = w_o + (size_t)c * H;
        for (int j = 0; j < H; ++j) so += (double)ro[j] * (double)mixed[j];
        out[c] = x1[c] + (float)so;
    }

    free(h_in); free(mid); free(x1); free(q); free(ks); free(vs); free(mixed);
}
