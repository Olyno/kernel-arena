#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float e2m1_decode_cpu(uint8_t code) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[code & 0xFu];
}

static float ue8m0_decode_cpu(uint8_t u) {
    if (u == 0u) return ldexpf(1.0f, -127);
    if (u >= 255u) return 0.0f;
    uint32_t bits = ((uint32_t)u) << 23;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

void mxfp4_eaq_moe_gemv_run(
    int num_tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    float swiglu_limit,
    const float* x,
    const uint8_t* w13_nibble,
    const uint8_t* w13_scale,
    const uint8_t* w2_nibble,
    const uint8_t* w2_scale,
    const int32_t* expert_ids,
    const float* expert_wts,
    float* out
) {
    (void)n_experts;
    memset(out, 0, (size_t)num_tokens * (size_t)hidden * sizeof(float));
    float* hbuf = (float*)malloc((size_t)inter * sizeof(float));
    if (!hbuf) return;

    const size_t h_half = (size_t)hidden / 2u;
    const size_t h_blk = (size_t)hidden / 32u;
    const size_t i_half = (size_t)inter / 2u;
    const size_t i_blk = (size_t)inter / 32u;

    for (int t = 0; t < num_tokens; ++t) {
        const float* x_row = x + (size_t)t * hidden;
        float* y_row = out + (size_t)t * hidden;
        for (int s = 0; s < top_k; ++s) {
            const int eid = expert_ids[(size_t)t * top_k + s];
            const float wt = expert_wts[(size_t)t * top_k + s];
            const uint8_t* w1_nib = w13_nibble + (size_t)eid * 2u * inter * h_half;
            const uint8_t* w1_scl = w13_scale + (size_t)eid * 2u * inter * h_blk;
            const uint8_t* w3_nib = w1_nib + (size_t)inter * h_half;
            const uint8_t* w3_scl = w1_scl + (size_t)inter * h_blk;

            for (int r = 0; r < inter; ++r) {
                float gate = 0.0f;
                float up = 0.0f;
                const uint8_t* w1_r = w1_nib + (size_t)r * h_half;
                const uint8_t* s1_r = w1_scl + (size_t)r * h_blk;
                const uint8_t* w3_r = w3_nib + (size_t)r * h_half;
                const uint8_t* s3_r = w3_scl + (size_t)r * h_blk;
                for (int b = 0; b < (int)h_blk; ++b) {
                    const float sc1 = ue8m0_decode_cpu(s1_r[b]);
                    const float sc3 = ue8m0_decode_cpu(s3_r[b]);
                    const int k0 = b * 32;
                    for (int bi = 0; bi < 16; ++bi) {
                        const uint8_t p1 = w1_r[b * 16 + bi];
                        const uint8_t p3 = w3_r[b * 16 + bi];
                        const int k_even = k0 + bi * 2;
                        const int k_odd = k_even + 1;
                        gate += e2m1_decode_cpu(p1 & 0xFu) * sc1 * x_row[k_even];
                        gate += e2m1_decode_cpu((p1 >> 4) & 0xFu) * sc1 * x_row[k_odd];
                        up += e2m1_decode_cpu(p3 & 0xFu) * sc3 * x_row[k_even];
                        up += e2m1_decode_cpu((p3 >> 4) & 0xFu) * sc3 * x_row[k_odd];
                    }
                }
                if (swiglu_limit > 0.0f) {
                    if (up > swiglu_limit) up = swiglu_limit;
                    if (up < -swiglu_limit) up = -swiglu_limit;
                    if (gate > swiglu_limit) gate = swiglu_limit;
                }
                const float sig = 1.0f / (1.0f + expf(-gate));
                hbuf[r] = (gate * sig) * up * wt;
            }

            const uint8_t* w2_nib = w2_nibble + (size_t)eid * hidden * i_half;
            const uint8_t* w2_scl = w2_scale + (size_t)eid * hidden * i_blk;
            for (int r = 0; r < hidden; ++r) {
                float acc = 0.0f;
                const uint8_t* w2_r = w2_nib + (size_t)r * i_half;
                const uint8_t* s2_r = w2_scl + (size_t)r * i_blk;
                for (int b = 0; b < (int)i_blk; ++b) {
                    const float sc2 = ue8m0_decode_cpu(s2_r[b]);
                    const int k0 = b * 32;
                    for (int bi = 0; bi < 16; ++bi) {
                        const uint8_t p2 = w2_r[b * 16 + bi];
                        const int k_even = k0 + bi * 2;
                        acc += e2m1_decode_cpu(p2 & 0xFu) * sc2 * hbuf[k_even];
                        acc += e2m1_decode_cpu((p2 >> 4) & 0xFu) * sc2 * hbuf[k_even + 1];
                    }
                }
                y_row[r] += acc;
            }
        }
    }
    free(hbuf);
}
