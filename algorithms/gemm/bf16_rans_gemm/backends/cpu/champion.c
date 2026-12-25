/* SPDX-License-Identifier: Apache-2.0 */
/* Adapted from the B16R v2 exponent-pair rANS BF16 design by Layr Labs. */
/* C99 CPU oracle & codec for bit-exact BF16 exponent-pair rANS small-M GEMM. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BR_MAGIC 0x52363142u
#define BR_VERSION 2u
#define BR_RANS_M 4096u
#define BR_RANS_L 65536u
#define BR_LUT_OFF 32u
#define BR_META_OFF (BR_LUT_OFF + BR_RANS_M * 4u)
#define BR_ESC_SYM 15u

static uint32_t br_read_u32(const uint8_t* ptr) {
    uint32_t value = 0u;
    memcpy(&value, ptr, sizeof(value));
    return value;
}

static uint16_t br_read_u16(const uint8_t* ptr) {
    uint16_t value = 0u;
    memcpy(&value, ptr, sizeof(value));
    return value;
}

static float br_bf16_to_f32(uint16_t bits) {
    const uint32_t word = ((uint32_t)bits) << 16;
    float value = 0.0f;
    memcpy(&value, &word, sizeof(value));
    return value;
}

static uint16_t br_f32_to_bf16_rne(float value) {
    uint32_t word = 0u;
    memcpy(&word, &value, sizeof(word));
    const uint32_t lsb = (word >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((word + rounding_bias) >> 16);
}

static int br_valid_blob(int N, int K, const uint8_t* blob) {
    if (!blob || N <= 0 || K <= 0 || (K & 1) != 0) return 0;
    const uint32_t magic = br_read_u32(blob + 0);
    const uint32_t ver = br_read_u32(blob + 4);
    const uint32_t bn = br_read_u32(blob + 8);
    const uint32_t bk = br_read_u32(blob + 12);
    const uint32_t base_exp = br_read_u32(blob + 16);
    return magic == BR_MAGIC
        && ver == BR_VERSION
        && bn == (uint32_t)N
        && bk == (uint32_t)K
        && base_exp >= 1u
        && base_exp <= 241u;
}

static uint8_t br_unmap_exp(uint32_t sym4, uint32_t base_exp, const uint8_t* esc_bytes, uint32_t* esc_pos) {
    if (sym4 == 0u) return 0u;
    if (sym4 == BR_ESC_SYM) {
        const uint8_t raw = esc_bytes[*esc_pos];
        ++(*esc_pos);
        return raw;
    }
    return (uint8_t)(base_exp + (sym4 - 1u));
}

int bf16_rans_decode_bf16_cpu(int N, int K, const uint8_t* blob, uint16_t* bf16_out) {
    if (!br_valid_blob(N, K, blob) || !bf16_out) return -1;

    const uint32_t base_exp = br_read_u32(blob + 16);
    const uint32_t sm_off = br_read_u32(blob + 20);
    const uint32_t rans_off = br_read_u32(blob + 24);
    const uint32_t esc_off = br_read_u32(blob + 28);
    const uint8_t* lut_ptr = blob + BR_LUT_OFF;
    const uint8_t* states_ptr = blob + BR_META_OFF;
    const uint8_t* woff_ptr = states_ptr + (size_t)N * 4u;
    const uint8_t* eoff_ptr = woff_ptr + ((size_t)N + 1u) * 4u;
    const uint8_t* sm_plane = blob + sm_off;
    const uint8_t* rans_words = blob + rans_off;
    const uint8_t* esc_bytes = blob + esc_off;
    const int pairs_per_row = K / 2;

    for (int row = 0; row < N; ++row) {
        uint32_t state = br_read_u32(states_ptr + (size_t)row * 4u);
        uint32_t wpos = br_read_u32(woff_ptr + (size_t)row * 4u);
        const uint32_t wend = br_read_u32(woff_ptr + ((size_t)row + 1u) * 4u);
        uint32_t epos = br_read_u32(eoff_ptr + (size_t)row * 4u);
        const uint8_t* sm_row = sm_plane + (size_t)row * (size_t)K;
        uint16_t* dst_row = bf16_out + (size_t)row * (size_t)K;

        for (int p = 0; p < pairs_per_row; ++p) {
            const uint32_t slot = state & (BR_RANS_M - 1u);
            const uint32_t e = br_read_u32(lut_ptr + slot * 4u);
            const uint32_t pair_sym = e & 0xFFu;
            const uint32_t freq = ((e >> 8) & 0xFFFu) + 1u;
            const uint32_t bias = e >> 20;
            state = freq * (state >> 12) + bias;
            if (state < BR_RANS_L && wpos < wend) {
                state = (state << 16) | (uint32_t)br_read_u16(rans_words + (size_t)wpos * 2u);
                ++wpos;
            }
            const uint8_t exp0 = br_unmap_exp(pair_sym & 0x0Fu, base_exp, esc_bytes, &epos);
            const uint8_t exp1 = br_unmap_exp((pair_sym >> 4) & 0x0Fu, base_exp, esc_bytes, &epos);
            const uint8_t sm0 = sm_row[p * 2];
            const uint8_t sm1 = sm_row[p * 2 + 1];
            dst_row[p * 2] = (uint16_t)((((uint32_t)sm0 & 0x80u) << 8) | ((uint32_t)exp0 << 7) | ((uint32_t)sm0 & 0x7Fu));
            dst_row[p * 2 + 1] = (uint16_t)((((uint32_t)sm1 & 0x80u) << 8) | ((uint32_t)exp1 << 7) | ((uint32_t)sm1 & 0x7Fu));
        }
    }
    return 0;
}

void bf16_rans_gemm_run(
    int M,
    int N,
    int K,
    const float* x,
    const uint8_t* blob,
    float* out
) {
    if (M <= 0 || M > 32 || N <= 0 || K <= 0 || (K & 1) != 0) return;
    if (!x || !blob || !out) return;

    const int is_b16r = br_valid_blob(N, K, blob);
    uint16_t* decoded = NULL;
    if (is_b16r) {
        decoded = (uint16_t*)malloc((size_t)N * (size_t)K * sizeof(uint16_t));
        if (!decoded || bf16_rans_decode_bf16_cpu(N, K, blob, decoded) != 0) {
            free(decoded);
            return;
        }
    }

    for (int m = 0; m < M; ++m) {
        const float* x_row = x + (size_t)m * (size_t)K;
        float* o_row = out + (size_t)m * (size_t)N;
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                uint16_t wb = is_b16r
                    ? decoded[(size_t)n * (size_t)K + (size_t)k]
                    : br_read_u16(blob + ((size_t)n * (size_t)K + (size_t)k) * 2u);
                if (!is_b16r && (wb & 0x7F80u) == 0x7F80u) wb = 0u;
                const float x_bf16 = br_bf16_to_f32(br_f32_to_bf16_rne(x_row[k]));
                acc += x_bf16 * br_bf16_to_f32(wb);
            }
            o_row[n] = acc;
        }
    }
    free(decoded);
}
