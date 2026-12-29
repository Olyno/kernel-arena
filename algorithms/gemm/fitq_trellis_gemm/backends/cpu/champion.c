#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* C99 CPU oracle for FITQ 2.0 LUT-free trellis GEMM (fq2, fq2p5, fq3).
 *
 * Streams are stored in input-major 16x16 tile order: [K/16, N/16, W] uint32.
 * Each tile holds 64 steps (V=4 weights/step, row-major within the 16x16 tile),
 * L=32-bit MSB-first circular coarse windows, and optional 1-bit planar fine
 * words (mode 2 = fq3). Output uses the factored-centre FP32 row-scale chain:
 *   y[m, r] = (sum_k q[r, k] * x[m, k] - centre * sum_k x[m, k]) * (unit * s_row[r])
 */

#define FITQ_MODE_FQ2       0
#define FITQ_MODE_FQ2P5     1
#define FITQ_MODE_FQ3       2
#define FITQ_TILE_DIM       16
#define FITQ_N_STEPS        64
#define FITQ_ROT_MAX_BLOCK  128
#define FITQ_ROT_SCALE_EPS  1e-8f

static const uint32_t FITQ_K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
static const uint32_t FITQ_K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

static int fitq_mode_valid(const int mode) {
    return mode == FITQ_MODE_FQ2 || mode == FITQ_MODE_FQ2P5 || mode == FITQ_MODE_FQ3;
}

static int fitq_words_per_tile(const int mode) {
    return 16 + 4 * mode;
}

static int fitq_coarse_words(const int mode) {
    return (mode == FITQ_MODE_FQ2P5) ? 20 : 16;
}

static int fitq_coarse_bits(const int mode) {
    return (mode == FITQ_MODE_FQ2P5) ? 10 : 8;
}

static float fitq_centre(const int mode) {
    return (mode == FITQ_MODE_FQ3) ? 19.0f : 22.5f;
}

static uint32_t fitq_extract_state(
    const uint32_t *tile,
    const int step,
    const int coarse_words,
    const int coarse_bits
) {
    const int total_bits = coarse_words * 32;
    int start_bit = (step + 1) * coarse_bits - 32;
    if (start_bit < 0) start_bit += total_bits;

    const int word_idx = start_bit >> 5;
    const int bit_off = start_bit & 31;
    const uint32_t hi = tile[word_idx];
    if (bit_off == 0) return hi;

    const int next_idx = (word_idx + 1 == coarse_words) ? 0 : (word_idx + 1);
    const uint32_t lo = tile[next_idx];
    return (hi << bit_off) | (lo >> (32 - bit_off));
}

void fitq_trellis_decode_tile_q(
    const int mode,
    const uint32_t *tile,
    uint8_t *out_q
) {
    if (!fitq_mode_valid(mode) || tile == NULL || out_q == NULL) return;

    const int coarse_words = fitq_coarse_words(mode);
    const int coarse_bits = fitq_coarse_bits(mode);
    const uint32_t *fine = tile + coarse_words;

    for (int i = 0; i < FITQ_N_STEPS; ++i) {
        const uint32_t state = fitq_extract_state(tile, i, coarse_words, coarse_bits);
        const int phase = i & 3;
        const uint32_t prod_a = state * FITQ_K0[phase];
        const uint32_t q2 = prod_a - 15u * ((prod_a >> 4) & 0x0F0F0F0Fu);
        uint32_t packed = q2;

        if (mode == FITQ_MODE_FQ3) {
            const uint32_t fine_bits = (fine[i >> 3] >> (i & 7)) & 0x01010101u;
            packed = q2 + (fine_bits << 3);
        } else {
            const uint32_t prod_b = state * FITQ_K1[phase];
            packed = q2 + (prod_b & 0x0F0F0F0Fu);
        }

        const int base = i * 4;
        out_q[base + 0] = (uint8_t)(packed & 0xFFu);
        out_q[base + 1] = (uint8_t)((packed >> 8) & 0xFFu);
        out_q[base + 2] = (uint8_t)((packed >> 16) & 0xFFu);
        out_q[base + 3] = (uint8_t)((packed >> 24) & 0xFFu);
    }
}

static void fitq_gemm_row_run(
    const int N,
    const int K,
    const int mode,
    const float unit,
    const uint32_t *u_streams,
    const float *s_row,
    const float *x_row,
    float *out_row
) {
    const int n_tiles = N / FITQ_TILE_DIM;
    const int k_tiles = K / FITQ_TILE_DIM;
    const int w_tile = fitq_words_per_tile(mode);
    const float centre = fitq_centre(mode);

    double sum_x = 0.0;
    for (int col = 0; col < K; ++col) {
        sum_x += (double)x_row[col];
    }

    for (int col_base = 0; col_base < N; ++col_base) {
        out_row[col_base] = 0.0f;
    }

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt * FITQ_TILE_DIM;
        for (int nt = 0; nt < n_tiles; ++nt) {
            const size_t tile_off =
                ((size_t)kt * (size_t)n_tiles + (size_t)nt) * (size_t)w_tile;
            uint8_t tile_q[256];
            fitq_trellis_decode_tile_q(mode, u_streams + tile_off, tile_q);

            const int n0 = nt * FITQ_TILE_DIM;
            for (int row = 0; row < FITQ_TILE_DIM; ++row) {
                float acc = out_row[n0 + row];
                const uint8_t *q_row = tile_q + row * FITQ_TILE_DIM;
                for (int col = 0; col < FITQ_TILE_DIM; ++col) {
                    acc = fmaf((float)q_row[col], x_row[k0 + col], acc);
                }
                out_row[n0 + row] = acc;
            }
        }
    }

    for (int row = 0; row < N; ++row) {
        const float centered = out_row[row] - centre * (float)sum_x;
        out_row[row] = centered * (unit * s_row[row]);
    }
}

static int fitq_block_size_valid(const int block_size) {
    return block_size > 0 && (block_size & (block_size - 1)) == 0 && block_size <= FITQ_ROT_MAX_BLOCK;
}

int fitq_effective_block_size(const int K, const int max_block) {
    if (K <= 0 || !fitq_block_size_valid(max_block)) return 0;

    int block = 1;
    while (block * 2 <= max_block && (K % (block * 2)) == 0) {
        block *= 2;
    }
    return block;
}

int fitq_rotate_activations_row(
    const int K,
    const int block_size,
    const float *in_scale,
    const float *signs,
    const float *x_in,
    float *x_out
) {
    if (K <= 0 || !fitq_block_size_valid(block_size) || x_in == NULL || x_out == NULL) return -1;

    const int eff_block = fitq_effective_block_size(K, block_size);
    const float scale_norm = (eff_block >= 2) ? (1.0f / sqrtf((float)eff_block)) : 1.0f;
    for (int base = 0; base < K; base += eff_block) {
        for (int i = 0; i < eff_block; ++i) {
            const int col = base + i;
            float val = x_in[col];
            if (in_scale != NULL) {
                const float raw = in_scale[col];
                const float denom = (raw > FITQ_ROT_SCALE_EPS) ? raw : FITQ_ROT_SCALE_EPS;
                val /= denom;
            }

            if (signs != NULL && eff_block >= 2) {
                val *= signs[col];
            }
            x_out[col] = val;
        }

        if (eff_block < 2) continue;

        for (int stride = 1; stride < eff_block; stride <<= 1) {
            for (int i = 0; i < eff_block; i += stride * 2) {
                for (int off = 0; off < stride; ++off) {
                    const float lhs = x_out[base + i + off];
                    const float rhs = x_out[base + i + off + stride];
                    x_out[base + i + off] = lhs + rhs;
                    x_out[base + i + off + stride] = lhs - rhs;
                }
            }
        }

        for (int i = 0; i < eff_block; ++i) {
            x_out[base + i] *= scale_norm;
        }
    }
    return 0;
}

void fitq_trellis_gemm_run(
    const int M,
    const int N,
    const int K,
    const int mode,
    const float unit,
    const int32_t *streams,
    const float *s_row,
    const float *x,
    float *out
) {
    if (
        M <= 0
        || N <= 0
        || K <= 0
        || (N & 15) != 0
        || (K & 15) != 0
        || !fitq_mode_valid(mode)
    ) {
        return;
    }

    const uint32_t *u_streams = (const uint32_t *)streams;
    for (int i = 0; i < M; ++i) {
        const float *x_row = x + (size_t)i * (size_t)K;
        float *out_row = out + (size_t)i * (size_t)N;
        fitq_gemm_row_run(N, K, mode, unit, u_streams, s_row, x_row, out_row);
    }
}

int fitq_trellis_gemm_rot_run(
    const int M,
    const int N,
    const int K,
    const int mode,
    const float unit,
    const int block_size,
    const int32_t *streams,
    const float *s_row,
    const float *in_scale,
    const float *signs,
    const float *x,
    float *out
) {
    if (
        M <= 0
        || N <= 0
        || K <= 0
        || (N & 15) != 0
        || (K & 15) != 0
        || !fitq_mode_valid(mode)
        || !fitq_block_size_valid(block_size)
        || streams == NULL
        || s_row == NULL
        || x == NULL
        || out == NULL
    ) {
        return -1;
    }

    float *x_rot = (float *)malloc((size_t)K * sizeof(float));
    if (x_rot == NULL) return -1;

    const uint32_t *u_streams = (const uint32_t *)streams;
    for (int i = 0; i < M; ++i) {
        const float *x_row = x + (size_t)i * (size_t)K;
        float *out_row = out + (size_t)i * (size_t)N;
        if (fitq_rotate_activations_row(K, block_size, in_scale, signs, x_row, x_rot) != 0) {
            free(x_rot);
            return -1;
        }
        fitq_gemm_row_run(N, K, mode, unit, u_streams, s_row, x_rot, out_row);
    }

    free(x_rot);
    return 0;
}

#include "fitq_a8_oracle.inc"
