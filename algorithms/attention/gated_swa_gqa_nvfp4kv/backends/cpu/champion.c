#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* Weightless QK-norm, interleaved RoPE/NoPE, GQA causal softmax + sigmoid gate
 * attention with dual-tier KV: float32 ring sliding-window and global unit-scale
 * NVFP4 (E2M1 + group-16 E4M3FN, fixed unit global scale) KV. Geometry-generic. */

static const float E2M1_MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

static float e2m1_decode(uint8_t code) {
    float v = E2M1_MAG[code & 7u];
    return (code & 8u) ? -v : v;
}

static uint8_t e2m1_encode_mag(float y) {
    static const float t[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    for (int c = 0; c < 7; ++c) {
        if (y < t[c]) return (uint8_t)c;
        if (y == t[c]) return (uint8_t)((c & 1) ? c + 1 : c); /* tie -> even mantissa */
    }
    return 7u;                                   /* y > 5.0 saturates to magnitude 6.0 */
}

static float e4m3fn_decode(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    float v = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m * 0.125f, e - 7);
    return (b & 0x80u) ? -v : v;
}

/* E4M3FN round-to-nearest-even encode with finite saturation (448). Double-domain so the
 * CPU oracle and the FP64 reference agree byte-for-byte on group scales. */
static uint8_t e4m3fn_encode(float sf) {
    double s = (double)sf;
    if (s <= 0.0) return 0u;
    int e;
    double m0 = frexp(s, &e);                  /* s = m0 * 2^e, m0 in [0.5,1) */
    const int E = e - 1;                       /* unbiased exponent, 1.m in [1,2) */
    if (E < -6) {                              /* subnormal: 2^-9 grid */
        double r = nearbyint(s / pow(2.0, -9));
        if (r < 0.0) r = 0.0;
        if (r > 7.0) r = 7.0;
        return (uint8_t)r;
    }
    int ef = E + 7;
    int m3 = (int)nearbyint((m0 * 2.0 - 1.0) * 8.0);
    if (m3 == 8) { m3 = 0; ++ef; }
    if (ef > 15 || (ef == 15 && m3 == 7)) return 0x7Eu;   /* satfinite -> 448 */
    return (uint8_t)((ef << 3) | m3);
}

void nvfp4_unit_pack_vec(int D, const float* x, uint8_t* nib, uint8_t* sc) {
    const int groups = D / 16;
    for (int g = 0; g < groups; ++g) {
        const float* xs = x + g * 16;
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const float a = fabsf(xs[i]);
            if (a > amax) amax = a;
        }
        const uint8_t sb = e4m3fn_encode(amax / 6.0f);
        sc[g] = sb;
        const float s = e4m3fn_decode(sb);
        for (int p = 0; p < 8; ++p) {
            uint8_t lo = 0u, hi = 0u;
            for (int q = 0; q < 2; ++q) {
                const float v = xs[p * 2 + q];
                const float r = (s > 0.0f) ? v / s : 0.0f;
                const uint8_t code = e2m1_encode_mag(fabsf(r)) | (uint8_t)((v < 0.0f) ? 8u : 0u);
                if (q == 0) lo = code; else hi = code;
            }
            nib[g * 8 + p] = (uint8_t)(lo | (hi << 4));
        }
    }
}

void nvfp4_unit_unpack_vec(int D, const uint8_t* nib, const uint8_t* sc, float* out) {
    const int groups = D / 16;
    for (int g = 0; g < groups; ++g) {
        const float s = e4m3fn_decode(sc[g]);
        for (int p = 0; p < 8; ++p) {
            const uint8_t b = nib[g * 8 + p];
            out[g * 16 + p * 2] = e2m1_decode(b & 0xFu) * s;
            out[g * 16 + p * 2 + 1] = e2m1_decode(b >> 4) * s;
        }
    }
}

static void norm_rope(const float* src, int D, const float* cos_t, const float* sin_t,
                      int use_rope, float eps, float* dst) {
    float sum = 0.0f;
    for (int d = 0; d < D; ++d) sum += src[d] * src[d];
    const float inv = 1.0f / sqrtf(sum / (float)D + eps);
    for (int d = 0; d < D; ++d) dst[d] = src[d] * inv;
    if (!use_rope) return;
    const int half = D / 2;
    for (int i = 0; i < half; ++i) {
        const float a = dst[2 * i], b = dst[2 * i + 1];
        const float c = cos_t[i], sn = sin_t[i];
        dst[2 * i] = a * c - b * sn;
        dst[2 * i + 1] = a * sn + b * c;
    }
}

static void attn_acc(const float* q, const float* k, const float* v, int D, float scale,
                     float* m_, float* l_, float* acc) {
    float dot = 0.0f;
    for (int d = 0; d < D; ++d) dot += q[d] * k[d];
    const float sc = dot * scale;
    if (sc > *m_) {
        const float corr = expf(*m_ - sc);
        *l_ *= corr;
        for (int d = 0; d < D; ++d) acc[d] *= corr;
        *m_ = sc;
    }
    const float p = expf(sc - *m_);
    *l_ += p;
    for (int d = 0; d < D; ++d) acc[d] += p * v[d];
}

static float attn_scale(float qk_scale_factor, int D) {
    const float f = (qk_scale_factor > 0.0f) ? qk_scale_factor : 1.0f;
    return f / sqrtf((float)D);
}

void gated_swa_gqa_run(
    int M, int H_q, int H_kv, int D, int sliding_window, int use_rope,
    float qk_scale_factor, float eps, int pos_base, int ctx,
    const float* q, const float* k_ring, const float* v_ring,
    const float* k_new, const float* v_new,
    const float* rope_cos, const float* rope_sin, const float* gate_z, float* out) {
    const int gqa = H_q / H_kv;
    const int half = D / 2;
    const float scale = attn_scale(qk_scale_factor, D);
    const int W = (sliding_window > 0) ? sliding_window : 1;
    float* qn = (float*)malloc((size_t)M * H_q * D * sizeof(float));
    float* knr = (float*)malloc((size_t)M * H_kv * D * sizeof(float));
    float* acc = (float*)malloc((size_t)D * sizeof(float));
    if (!qn || !knr || !acc) { free(qn); free(knr); free(acc); return; }

    for (int m = 0; m < M; ++m) {
        const float* ctab = rope_cos + (size_t)m * half;
        const float* stab = rope_sin + (size_t)m * half;
        for (int h = 0; h < H_q; ++h)
            norm_rope(q + ((size_t)m * H_q + h) * D, D, ctab, stab, use_rope, eps, qn + ((size_t)m * H_q + h) * D);
    }
    for (int j = 0; j < M; ++j) {
        const float* ctab = rope_cos + (size_t)j * half;
        const float* stab = rope_sin + (size_t)j * half;
        for (int kvh = 0; kvh < H_kv; ++kvh)
            norm_rope(k_new + ((size_t)j * H_kv + kvh) * D, D, ctab, stab, use_rope, eps, knr + ((size_t)j * H_kv + kvh) * D);
    }

    const int start = (pos_base - ctx > 0) ? (pos_base - ctx) : 0;
    for (int m = 0; m < M; ++m) {
        const int q_pos = pos_base + m;
        int lo = q_pos - W + 1;
        if (lo < 0) lo = 0;
        for (int h = 0; h < H_q; ++h) {
            const int kvh = h / gqa;
            const float* qv = qn + ((size_t)m * H_q + h) * D;
            float* ov = out + ((size_t)m * H_q + h) * D;
            float m_ = -1e30f, l_ = 0.0f;
            for (int d = 0; d < D; ++d) acc[d] = 0.0f;
            for (int r = start; r < pos_base; ++r) {
                if (r < lo) continue;
                const int slot = (sliding_window > 0) ? (r % W) : r;
                const float* kr = k_ring + ((size_t)slot * H_kv + kvh) * D;
                const float* vr = v_ring + ((size_t)slot * H_kv + kvh) * D;
                attn_acc(qv, kr, vr, D, scale, &m_, &l_, acc);
            }
            for (int j = 0; j <= m; ++j) {
                if (pos_base + j < lo) continue;
                const float* kr = knr + ((size_t)j * H_kv + kvh) * D;
                const float* vr = v_new + ((size_t)j * H_kv + kvh) * D;
                attn_acc(qv, kr, vr, D, scale, &m_, &l_, acc);
            }
            const float inv = 1.0f / l_;
            for (int d = 0; d < D; ++d) {
                float o = acc[d] * inv;
                if (gate_z) {
                    const float z = gate_z[((size_t)m * H_q + h) * D + d];
                    o *= 1.0f / (1.0f + expf(-z));
                }
                ov[d] = o;
            }
        }
    }
    free(qn); free(knr); free(acc);
}

void gated_swa_gqa_nvfp4kv_run(
    int M, int H_q, int H_kv, int D, int S, int use_rope,
    float qk_scale_factor, float eps, int pos_base,
    const float* q,
    const uint8_t* k_nib, const uint8_t* k_sc, const uint8_t* v_nib, const uint8_t* v_sc,
    const float* rope_cos, const float* rope_sin, const float* gate_z, float* out) {
    const int gqa = H_q / H_kv;
    const int half = D / 2;
    const int hn = D / 2, hs = D / 16;
    const float scale = attn_scale(qk_scale_factor, D);
    float* qn = (float*)malloc((size_t)M * H_q * D * sizeof(float));
    float* kt = (float*)malloc((size_t)D * sizeof(float));
    float* vt = (float*)malloc((size_t)D * sizeof(float));
    float* acc = (float*)malloc((size_t)D * sizeof(float));
    if (!qn || !kt || !vt || !acc) { free(qn); free(kt); free(vt); free(acc); return; }

    for (int m = 0; m < M; ++m) {
        const float* ctab = rope_cos + (size_t)m * half;
        const float* stab = rope_sin + (size_t)m * half;
        for (int h = 0; h < H_q; ++h)
            norm_rope(q + ((size_t)m * H_q + h) * D, D, ctab, stab, use_rope, eps, qn + ((size_t)m * H_q + h) * D);
    }

    for (int m = 0; m < M; ++m) {
        const int q_pos = (pos_base + m < S - 1) ? (pos_base + m) : (S - 1);
        for (int h = 0; h < H_q; ++h) {
            const int kvh = h / gqa;
            const float* qv = qn + ((size_t)m * H_q + h) * D;
            float* ov = out + ((size_t)m * H_q + h) * D;
            float m_ = -1e30f, l_ = 0.0f;
            for (int d = 0; d < D; ++d) acc[d] = 0.0f;
            for (int p = 0; p <= q_pos; ++p) {
                const size_t row = (size_t)p * H_kv + kvh;
                nvfp4_unit_unpack_vec(D, k_nib + row * hn, k_sc + row * hs, kt);
                nvfp4_unit_unpack_vec(D, v_nib + row * hn, v_sc + row * hs, vt);
                attn_acc(qv, kt, vt, D, scale, &m_, &l_, acc);
            }
            const float inv = 1.0f / l_;
            for (int d = 0; d < D; ++d) {
                float o = acc[d] * inv;
                if (gate_z) {
                    const float z = gate_z[((size_t)m * H_q + h) * D + d];
                    o *= 1.0f / (1.0f + expf(-z));
                }
                ov[d] = o;
            }
        }
    }
    free(qn); free(kt); free(vt); free(acc);
}
