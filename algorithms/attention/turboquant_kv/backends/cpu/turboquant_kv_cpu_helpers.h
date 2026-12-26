/* SPDX-License-Identifier: Apache-2.0 */
/* CPU helper header: Gaussian Lloyd-Max codebooks, RHT/FWHT-32/64/128, and LSB-first bit packing. */
#ifndef TURBOQUANT_KV_CPU_HELPERS_H
#define TURBOQUANT_KV_CPU_HELPERS_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    TQ_MAX_DIM = 256,
    TQ_MODE_2P5 = 0,
    TQ_MODE_3P5 = 2
};

static const float kTqPiHalfSqrt = 1.2533141373f; /* sqrt(pi / 2) */

static const float kTqCb1[2] = { -0.79788456f, 0.79788456f };
static const float kTqCb2[4] = { -1.51041761f, -0.45278003f, 0.45278003f, 1.51041761f };
static const float kTqCb3[8] = {
    -2.15194570f, -1.34390928f, -0.75600528f, -0.24509418f,
    0.24509418f, 0.75600528f, 1.34390928f, 2.15194570f
};
static const float kTqCb4[16] = {
    -2.73258958f, -2.06901723f, -1.61804639f, -1.25623120f,
    -0.94234046f, -0.65675912f, -0.38804830f, -0.12839503f,
    0.12839503f, 0.38804830f, 0.65675912f, 0.94234046f,
    1.25623120f, 1.61804639f, 2.06901723f, 2.73258958f
};

static int tq_valid_dim(const int head_dim) {
    return head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256;
}

static void tq_mode_bits(const int mode, int* const k_lo, int* const k_hi, int* const v_lo, int* const v_hi) {
    if (mode == TQ_MODE_2P5) {
        *k_lo = 2; *k_hi = 1; *v_lo = 3; *v_hi = 2;
        return;
    }

    if (mode == TQ_MODE_3P5) {
        *k_lo = 3; *k_hi = 2; *v_lo = 4; *v_hi = 3;
        return;
    }

    *k_lo = 2; *k_hi = 2; *v_lo = 3; *v_hi = 3;
}

static int tq_packed_bytes(const int head_dim, const int b_lo, const int b_hi) {
    const int half = head_dim / 2;
    return (half * b_lo) / 8 + (half * b_hi) / 8;
}

static const float* tq_codebook(const int bits) {
    if (bits == 1) return kTqCb1;
    if (bits == 2) return kTqCb2;
    if (bits == 3) return kTqCb3;
    return kTqCb4;
}

static int tq_quantize_scalar(const float val, const int bits) {
    const float* const cb = tq_codebook(bits);
    const int levels = 1 << bits;
    int best_idx = 0;
    float best_dist = fabsf(val - cb[0]);

    for (int i = 1; i < levels; ++i) {
        const float dist = fabsf(val - cb[i]);
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = i;
        }
    }

    return best_idx;
}

static float tq_rademacher_sign(const uint32_t seed, const uint32_t stream_id, const int idx) {
    uint32_t hash = seed ^ (stream_id * 0x9E3779B9u) ^ ((uint32_t)idx * 0x85EBCA6Bu);
    hash ^= hash >> 16;
    hash *= 0x7FEB352Du;
    hash ^= hash >> 15;
    hash *= 0x846CA68Bu;
    hash ^= hash >> 16;
    return (hash & 1u) == 0u ? 1.0f : -1.0f;
}

static void tq_fwht_block(float* const vec, const int block_len) {
    for (int stride = 1; stride < block_len; stride <<= 1) {
        for (int base = 0; base < block_len; base += stride * 2) {
            for (int i = 0; i < stride; ++i) {
                const float lhs = vec[base + i];
                const float rhs = vec[base + i + stride];
                vec[base + i] = lhs + rhs;
                vec[base + i + stride] = lhs - rhs;
            }
        }
    }

    const float norm = 1.0f / sqrtf((float)block_len);

    for (int i = 0; i < block_len; ++i) {
        vec[i] *= norm;
    }
}

static void tq_rht_forward(const float* const src, float* const dst, const int head_dim, const uint32_t seed, const uint32_t stream_id) {
    const int block_len = (head_dim >= 128) ? 128 : head_dim;

    for (int i = 0; i < head_dim; ++i) {
        dst[i] = src[i] * tq_rademacher_sign(seed, stream_id, i);
    }

    for (int off = 0; off < head_dim; off += block_len) {
        tq_fwht_block(dst + off, block_len);
    }
}

static void tq_rht_inverse(const float* const src, float* const dst, const int head_dim, const uint32_t seed, const uint32_t stream_id) {
    const int block_len = (head_dim >= 128) ? 128 : head_dim;
    memcpy(dst, src, (size_t)head_dim * sizeof(float));

    for (int off = 0; off < head_dim; off += block_len) {
        tq_fwht_block(dst + off, block_len);
    }

    for (int i = 0; i < head_dim; ++i) {
        dst[i] *= tq_rademacher_sign(seed, stream_id, i);
    }
}

static void tq_write_bits(uint8_t* const dst, const int count, const int bits, const uint8_t* const codes) {
    const int total_bytes = (count * bits) / 8;
    memset(dst, 0, (size_t)total_bytes);

    for (int i = 0; i < count; ++i) {
        const int bit_pos = i * bits;
        const int byte_idx = bit_pos >> 3;
        const int bit_off = bit_pos & 7;
        const uint32_t code = (uint32_t)codes[i];
        dst[byte_idx] |= (uint8_t)(code << bit_off);
        if (bit_off + bits > 8) {
            dst[byte_idx + 1] |= (uint8_t)(code >> (8 - bit_off));
        }
    }
}

static int tq_read_bits(const uint8_t* const src, const int coord, const int bits) {
    const int bit_pos = coord * bits;
    const int byte_idx = bit_pos >> 3;
    const int bit_off = bit_pos & 7;
    uint32_t raw = (uint32_t)src[byte_idx];

    if (bit_off + bits > 8) {
        raw |= (uint32_t)src[byte_idx + 1] << 8;
    }

    return (int)((raw >> bit_off) & ((1u << bits) - 1u));
}

static float tq_vec_norm(const float* const vec, const int head_dim) {
    float sum_sq = 0.0f;

    for (int i = 0; i < head_dim; ++i) {
        sum_sq += vec[i] * vec[i];
    }

    return sqrtf(sum_sq);
}

#endif /* TURBOQUANT_KV_CPU_HELPERS_H */
