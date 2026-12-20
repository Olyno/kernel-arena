#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const float MOE_E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static float moe_fp4_dot(
    const uint8_t* w_packed,
    const float* scales,
    const float* x,
    int K,
    int group_size
) {
    const int groups = K / group_size;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int k0 = g * group_size;
        float sub = 0.0f;
        for (int p = 0; p < group_size / 2; ++p) {
            const uint8_t b = w_packed[(k0 / 2) + p];
            sub += MOE_E2M1[b & 0x0Fu] * x[k0 + p * 2] + MOE_E2M1[(b >> 4) & 0x0Fu] * x[k0 + p * 2 + 1];
        }
        acc += sub * scales[g];
    }
    return acc;
}

/* C99 Champion: Grouped MoE FP4 SwiGLU FFN. */
void grouped_moe_fp4_run(
    int tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    int group_size,
    const float* x,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* gate_w_fp4,
    const float* gate_scales,
    const uint8_t* up_w_fp4,
    const float* up_scales,
    const uint8_t* down_w_fp4,
    const float* down_scales,
    float* out
) {
    (void)n_experts;
    float* act = (float*)malloc((size_t)inter * sizeof(float));
    if (!act) return;

    const size_t gu_bytes_e = (size_t)inter * (size_t)(hidden / 2);
    const size_t gu_sc_e = (size_t)inter * (size_t)(hidden / group_size);
    const size_t dn_bytes_e = (size_t)hidden * (size_t)(inter / 2);
    const size_t dn_sc_e = (size_t)hidden * (size_t)(inter / group_size);

    for (int t = 0; t < tokens; ++t) {
        const float* xt = x + (size_t)t * hidden;
        float* yt = out + (size_t)t * hidden;
        for (int c = 0; c < hidden; ++c) yt[c] = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            const int ex = expert_ids[t * top_k + k];
            const float wt = expert_weights[t * top_k + k];

            const uint8_t* gw = gate_w_fp4 + (size_t)ex * gu_bytes_e;
            const float* gs = gate_scales + (size_t)ex * gu_sc_e;
            const uint8_t* uw = up_w_fp4 + (size_t)ex * gu_bytes_e;
            const float* us = up_scales + (size_t)ex * gu_sc_e;
            const uint8_t* dw = down_w_fp4 + (size_t)ex * dn_bytes_e;
            const float* ds = down_scales + (size_t)ex * dn_sc_e;

            for (int j = 0; j < inter; ++j) {
                const float g = moe_fp4_dot(gw + (size_t)j * (hidden / 2), gs + (size_t)j * (hidden / group_size), xt, hidden, group_size);
                const float u = moe_fp4_dot(uw + (size_t)j * (hidden / 2), us + (size_t)j * (hidden / group_size), xt, hidden, group_size);
                const float silu = g / (1.0f + expf(-g));
                act[j] = silu * u;
            }
            for (int c = 0; c < hidden; ++c) {
                const float d = moe_fp4_dot(dw + (size_t)c * (inter / 2), ds + (size_t)c * (inter / group_size), act, inter, group_size);
                yt[c] += wt * d;
            }
        }
    }
    free(act);
}

/* ---- Fused SiLU*Mul + group-16 NVFP4 quantization --------------------------------
 * Shared contract with the sm_121a champion and the FP64 reference:
 *   h32   = (float)(((double)g / (1.0 + exp(-(double)g))) * (double)u)
 *   scale2[r] = (float)(amax_row / (6.0 * 448.0)), amax over |h32| in the row
 *   code8 = RNE-F8-E4M3((amax_group / 6.0) / (double)scale2[r])  (saturates at 448)
 *   s_eff = decode_f8_e4m3(code8) * (double)scale2[r]
 *   nibble = 0 when s_eff == 0, else the nearest E2M1 magnitude (midpoint rule:
 *   round up at >= 0.25/0.75/1.25/1.75/2.5/3.5/5.0, clamp to 6.0) with bit 3 set
 *   when signbit(h32). Byte packs the even element in the low nibble, the odd
 *   element in the high nibble. scale2[r] == 0 zeroes the whole row.
 * Requires inter % group_size == 0; malformed geometry leaves outputs untouched.
 * ----------------------------------------------------------------------------- */
static uint8_t moe_fp8_e4m3_code(double v) {
    if (!(v > 0.0)) return 0u;
    if (v >= 464.0) return 0x7Eu;
    int x = 0;
    (void)frexp(v, &x);
    const int E = x - 1;
    double q;
    long mi;
    if (E < -6) {
        q = v * 512.0;
        mi = (long)q;
        const double fr = q - (double)mi;
        if (fr > 0.5 || (fr == 0.5 && (mi & 1L) != 0L)) ++mi;
        if (mi >= 8L) return 0x08u;
        return (uint8_t)mi;
    }
    q = ldexp(v, 3 - E);
    mi = (long)q;
    {
        const double fr = q - (double)mi;
        if (fr > 0.5 || (fr == 0.5 && (mi & 1L) != 0L)) ++mi;
    }
    int e = E;
    if (mi == 16L) { mi = 8L; ++e; }
    const int eb = e + 7;
    if (eb > 15) return 0x7Eu;
    return (uint8_t)((eb << 3) | (int)(mi - 8L));
}

static double moe_fp8_e4m3_val(uint8_t code) {
    const int e = code >> 3;
    const int m = code & 7;
    if (e == 0) return (double)m * 0.001953125;
    return ldexp(1.0 + (double)m / 8.0, e - 7);
}

static uint8_t moe_e2m1_nib(double q, int neg) {
    uint8_t mag;
    if (q >= 5.0) mag = 7u;
    else if (q >= 3.5) mag = 6u;
    else if (q >= 2.5) mag = 5u;
    else if (q >= 1.75) mag = 4u;
    else if (q >= 1.25) mag = 3u;
    else if (q >= 0.75) mag = 2u;
    else if (q >= 0.25) mag = 1u;
    else mag = 0u;
    return (uint8_t)(mag | (neg ? 8 : 0));
}

static float moe_silu_mul_f32(float g, float u) {
    const double gd = (double)g;
    const double ud = (double)u;
    return (float)((gd / (1.0 + exp(-gd))) * ud);
}

void swiglu_nvfp4_quant_run(
    int pairs,
    int inter,
    int group_size,
    const float* gate,
    const float* up,
    uint8_t* q_packed,
    uint8_t* q_scales,
    float* q_scale2
) {
    if (!gate || !up || !q_packed || !q_scales || !q_scale2) return;
    if (pairs <= 0 || inter <= 0 || group_size <= 1 || (inter % group_size) != 0) return;

    const int groups = inter / group_size;
    for (int r = 0; r < pairs; ++r) {
        const float* g_row = gate + (size_t)r * inter;
        const float* u_row = up + (size_t)r * inter;
        uint8_t* pk = q_packed + (size_t)r * (inter / 2);
        uint8_t* sc = q_scales + (size_t)r * groups;

        double amax_row = 0.0;
        for (int j = 0; j < inter; ++j) {
            const double a = (double)fabsf(moe_silu_mul_f32(g_row[j], u_row[j]));
            if (a > amax_row) amax_row = a;
        }
        const float scale2 = (float)(amax_row / (6.0 * 448.0));
        q_scale2[r] = scale2;
        if (scale2 == 0.0f) {
            memset(pk, 0, (size_t)(inter / 2));
            memset(sc, 0, (size_t)groups);
            continue;
        }
        const double s2d = (double)scale2;

        for (int g = 0; g < groups; ++g) {
            const int j0 = g * group_size;
            double amax_g = 0.0;
            for (int p = 0; p < group_size; ++p) {
                const double a = (double)fabsf(moe_silu_mul_f32(g_row[j0 + p], u_row[j0 + p]));
                if (a > amax_g) amax_g = a;
            }
            const uint8_t c8 = moe_fp8_e4m3_code((amax_g / 6.0) / s2d);
            sc[g] = c8;
            const double s_eff = moe_fp8_e4m3_val(c8) * s2d;
            uint8_t* pkb = pk + (size_t)(j0 / 2);
            if (s_eff == 0.0) {
                memset(pkb, 0, (size_t)(group_size / 2));
                continue;
            }
            for (int p = 0; p < group_size / 2; ++p) {
                const float h0 = moe_silu_mul_f32(g_row[j0 + p * 2], u_row[j0 + p * 2]);
                const float h1 = moe_silu_mul_f32(g_row[j0 + p * 2 + 1], u_row[j0 + p * 2 + 1]);
                const uint8_t n0 = moe_e2m1_nib(fabs((double)h0) / s_eff, signbit(h0) != 0);
                const uint8_t n1 = moe_e2m1_nib(fabs((double)h1) / s_eff, signbit(h1) != 0);
                pkb[p] = (uint8_t)(n0 | (uint8_t)(n1 << 4));
            }
        }
    }
}

/* Weighted multi-expert finalize: one coalesced pass folding
 *   out[t,h] = sum_k w[t,k] * expert_out[(t*top_k+k),h] + gate[t] * shared_out[t,h]
 * into a single kernel. shared_out == NULL drops the shared term; shared_gate
 * == NULL means gain 1.0. Accumulates in double and rounds once to float. */
void moe_weighted_finalize_run(
    int tokens,
    int hidden,
    int top_k,
    const float* expert_out,
    const float* expert_weights,
    const float* shared_out,
    const float* shared_gate,
    float* out
) {
    if (!expert_out || !expert_weights || !out) return;
    if (tokens <= 0 || hidden <= 0 || top_k <= 0) return;

    for (int t = 0; t < tokens; ++t) {
        const float sg = shared_gate ? shared_gate[t] : 1.0f;
        for (int c = 0; c < hidden; ++c) {
            double acc = 0.0;
            for (int k = 0; k < top_k; ++k) {
                acc += (double)expert_weights[(size_t)t * top_k + k]
                     * (double)expert_out[((size_t)t * top_k + k) * hidden + c];
            }
            if (shared_out) acc += (double)sg * (double)shared_out[(size_t)t * hidden + c];
            out[(size_t)t * hidden + c] = (float)acc;
        }
    }
}
