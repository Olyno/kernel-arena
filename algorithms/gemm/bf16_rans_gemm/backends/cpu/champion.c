/* SPDX-License-Identifier: Apache-2.0 */
/* Adapted from the B16R v2 exponent-pair rANS BF16 design by Layr Labs. */
/* C99 CPU oracle for warp-interleaved multi-state (kNS=4) B16R v2 BF16 GEMM. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BR_MAGIC 0x52363142u
#define BR_VERSION 2u
#define BR_RANS_M 4096u
#define BR_RANS_L 65536u
#define BR_ESC_SYM 15u
#define BR_TILE_N 32
#define BR_STEP_K 32
#define BR_NUM_STATES 4
#define BR_LANES 32
#define BR_HDR_BYTES 48u
#define BR_LUT_OFF BR_HDR_BYTES
#define BR_META_OFF (BR_LUT_OFF + BR_RANS_M * 4u)
#define BR_STREAM_STATE_BYTES (BR_NUM_STATES * BR_LANES * 4u)
#define BR_SUB_SM_BYTES (BR_LANES * 16u)

static size_t br_align16(size_t value) {
    return (value + 15u) & ~(size_t)15u;
}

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

static int br_valid_k_splits(int k_val, uint32_t k_splits) {
    const uint32_t k_steps = (uint32_t)(k_val / BR_STEP_K);
    const int is_pow2 = (k_splits == 1u)
        || (k_splits == 2u)
        || (k_splits == 4u)
        || (k_splits == 8u)
        || (k_splits == 16u);
    return is_pow2 && (k_steps % k_splits) == 0u;
}

static int br_valid_blob(int num_n, int num_k, const uint8_t* blob) {
    if (
        blob == NULL
        || num_n <= 0
        || num_k <= 0
        || (num_n % BR_TILE_N) != 0
        || (num_k % BR_STEP_K) != 0
    ) {
        return 0;
    }

    const uint32_t magic = br_read_u32(blob + 0);
    const uint32_t ver = br_read_u32(blob + 4);
    const uint32_t bn = br_read_u32(blob + 8);
    const uint32_t bk = br_read_u32(blob + 12);
    const uint32_t base_exp = br_read_u32(blob + 16);
    const uint32_t k_splits = br_read_u32(blob + 20);
    const uint32_t tile_n = br_read_u32(blob + 24);
    const uint32_t step_k = br_read_u32(blob + 28);
    const uint32_t sm_off = br_read_u32(blob + 32);
    const uint32_t rans_off = br_read_u32(blob + 36);

    return magic == BR_MAGIC
        && ver == BR_VERSION
        && bn == (uint32_t)num_n
        && bk == (uint32_t)num_k
        && base_exp >= 1u
        && base_exp <= 241u
        && br_valid_k_splits(num_k, k_splits)
        && tile_n == (uint32_t)BR_TILE_N
        && step_k == (uint32_t)BR_STEP_K
        && (sm_off & 15u) == 0u
        && (rans_off & 15u) == 0u;
}

static uint16_t br_pack_bf16(uint8_t sm_byte, uint8_t exp_byte) {
    const uint32_t sign_bit = ((uint32_t)sm_byte & 0x80u) << 8;
    const uint32_t exp_bits = ((uint32_t)exp_byte) << 7;
    const uint32_t mant_bits = (uint32_t)sm_byte & 0x7Fu;
    return (uint16_t)(sign_bit | exp_bits | mant_bits);
}

static uint8_t br_unmap_exp(
    uint32_t sym4,
    uint32_t base_exp,
    const uint8_t* esc_bytes,
    uint32_t* esc_pos
) {
    if (sym4 == 0u) return 0u;

    if (sym4 == BR_ESC_SYM) {
        const uint8_t raw = esc_bytes[*esc_pos];
        ++(*esc_pos);
        return raw;
    }

    return (uint8_t)(base_exp + (sym4 - 1u));
}

int bf16_rans_decode_bf16_cpu(int num_n, int num_k, const uint8_t* blob, uint16_t* bf16_out) {
    if (!br_valid_blob(num_n, num_k, blob) || bf16_out == NULL) return -1;

    const uint32_t base_exp = br_read_u32(blob + 16);
    const uint32_t k_splits = br_read_u32(blob + 20);
    const uint32_t sm_off = br_read_u32(blob + 32);
    const uint32_t rans_off = br_read_u32(blob + 36);
    const uint32_t esc_off = br_read_u32(blob + 40);
    const int n_tiles = num_n / BR_TILE_N;
    const int k_steps_stream = (num_k / BR_STEP_K) / (int)k_splits;
    const size_t num_streams = (size_t)n_tiles * (size_t)k_splits;
    const uint8_t* lut_ptr = blob + BR_LUT_OFF;
    const uint8_t* rans_off_tbl = blob + BR_META_OFF;
    const uint8_t* rans_len_tbl = rans_off_tbl + num_streams * 4u;
    const uint8_t* esc_off_tbl = rans_len_tbl + num_streams * 4u;
    const size_t states_off = br_align16((size_t)BR_META_OFF + num_streams * 12u);
    const uint8_t* states_base = blob + states_off;
    const uint8_t* sm_base = blob + sm_off;
    const uint8_t* rans_base = blob + rans_off;
    const uint8_t* esc_base = blob + esc_off;

    for (int n_tile = 0; n_tile < n_tiles; ++n_tile) {
        for (int ks_id = 0; ks_id < (int)k_splits; ++ks_id) {
            const size_t stream_id = (size_t)n_tile * (size_t)k_splits + (size_t)ks_id;
            const uint8_t* state_ptr = states_base + stream_id * BR_STREAM_STATE_BYTES;
            const uint8_t* stream_rans = rans_base + br_read_u32(rans_off_tbl + stream_id * 4u);
            const uint32_t rans_len = br_read_u32(rans_len_tbl + stream_id * 4u);
            const uint8_t* stream_esc = esc_base + br_read_u32(esc_off_tbl + stream_id * 4u);
            const uint8_t* stream_sm = sm_base + stream_id * (size_t)k_steps_stream * 2u * BR_SUB_SM_BYTES;
            const int row_base = n_tile * BR_TILE_N;
            const int k_stream_base = ks_id * k_steps_stream * BR_STEP_K;
            uint32_t states[BR_NUM_STATES][BR_LANES];
            uint32_t word_pos = 0u;
            uint32_t esc_pos = 0u;

            for (int st = 0; st < BR_NUM_STATES; ++st) {
                for (int lane = 0; lane < BR_LANES; ++lane) {
                    const size_t off = (size_t)(st * BR_LANES + lane) * 4u;
                    states[st][lane] = br_read_u32(state_ptr + off);
                }
            }

            for (int step = 0; step < k_steps_stream; ++step) {
                for (int sub = 0; sub < 2; ++sub) {
                    const size_t sub_off = ((size_t)step * 2u + (size_t)sub) * BR_SUB_SM_BYTES;
                    const uint8_t* sm_sub = stream_sm + sub_off;
                    const int k_sub_base = k_stream_base + step * BR_STEP_K + sub * 16;

                    for (int ab = 0; ab < 2; ++ab) {
                        uint8_t pair_syms[BR_NUM_STATES][BR_LANES];

                        for (int st = 0; st < BR_NUM_STATES; ++st) {
                            for (int lane = 0; lane < BR_LANES; ++lane) {
                                uint32_t state = states[st][lane];
                                const uint32_t slot = state & (BR_RANS_M - 1u);
                                const uint32_t entry = br_read_u32(lut_ptr + slot * 4u);
                                const uint32_t pair_sym = entry & 0xFFu;
                                const uint32_t freq = ((entry >> 8) & 0xFFFu) + 1u;
                                const uint32_t bias = entry >> 20;

                                state = freq * (state >> 12) + bias;
                                if (state < BR_RANS_L && word_pos < rans_len) {
                                    const uint32_t word = br_read_u16(stream_rans + (size_t)word_pos * 2u);
                                    state = (state << 16) | word;
                                    ++word_pos;
                                }

                                states[st][lane] = state;
                                pair_syms[st][lane] = (uint8_t)pair_sym;
                            }
                        }

                        for (int st = 0; st < BR_NUM_STATES; ++st) {
                            uint8_t exp0_lanes[BR_LANES];
                            uint8_t exp1_lanes[BR_LANES];

                            for (int lane = 0; lane < BR_LANES; ++lane) {
                                const uint32_t sym0 = pair_syms[st][lane] & 0x0Fu;
                                exp0_lanes[lane] = br_unmap_exp(sym0, base_exp, stream_esc, &esc_pos);
                            }

                            for (int lane = 0; lane < BR_LANES; ++lane) {
                                const uint32_t sym1 = ((uint32_t)pair_syms[st][lane] >> 4) & 0x0Fu;
                                exp1_lanes[lane] = br_unmap_exp(sym1, base_exp, stream_esc, &esc_pos);
                            }

                            for (int lane = 0; lane < BR_LANES; ++lane) {
                                const int gid = lane >> 2;
                                const int t4 = lane & 3;
                                const int row = row_base + st * 8 + gid;
                                const int col = k_sub_base + t4 * 2 + ab * 8;
                                const size_t sm_idx = (size_t)lane * 16u + (size_t)st * 4u + (size_t)ab * 2u;
                                const uint8_t sm0 = sm_sub[sm_idx];
                                const uint8_t sm1 = sm_sub[sm_idx + 1u];
                                uint16_t* dst = bf16_out + (size_t)row * (size_t)num_k + (size_t)col;

                                dst[0] = br_pack_bf16(sm0, exp0_lanes[lane]);
                                dst[1] = br_pack_bf16(sm1, exp1_lanes[lane]);
                            }
                        }
                    }
                }
            }
        }
    }

    return 0;
}

void bf16_rans_gemm_run(
    int num_m,
    int num_n,
    int num_k,
    const float* input_x,
    const uint8_t* blob,
    float* out
) {
    if (
        num_m <= 0
        || num_m > 32
        || num_n <= 0
        || num_k <= 0
        || (num_k & 1) != 0
    ) {
        return;
    }

    if (input_x == NULL || blob == NULL || out == NULL) return;

    const int is_b16r = br_valid_blob(num_n, num_k, blob);
    uint16_t* decoded = NULL;

    if (is_b16r) {
        const size_t total_elems = (size_t)num_n * (size_t)num_k;
        decoded = (uint16_t*)malloc(total_elems * sizeof(uint16_t));
        if (decoded == NULL || bf16_rans_decode_bf16_cpu(num_n, num_k, blob, decoded) != 0) {
            free(decoded);
            return;
        }
    }

    for (int row_m = 0; row_m < num_m; ++row_m) {
        const float* x_row = input_x + (size_t)row_m * (size_t)num_k;
        float* o_row = out + (size_t)row_m * (size_t)num_n;

        for (int col_n = 0; col_n < num_n; ++col_n) {
            float acc = 0.0f;

            for (int col_k = 0; col_k < num_k; ++col_k) {
                const size_t w_idx = (size_t)col_n * (size_t)num_k + (size_t)col_k;
                uint16_t wb = is_b16r
                    ? decoded[w_idx]
                    : br_read_u16(blob + w_idx * 2u);
                if (!is_b16r && (wb & 0x7F80u) == 0x7F80u) wb = 0u;
                const float x_bf16 = br_bf16_to_f32(br_f32_to_bf16_rne(x_row[col_k]));
                acc += x_bf16 * br_bf16_to_f32(wb);
            }

            o_row[col_n] = acc;
        }
    }

    free(decoded);
}
