/* SPDX-License-Identifier: Apache-2.0 */
/* Shared C99 TCA-TBE v2 codec helpers (header parser, bit-plane math, dtype conversion). */
#ifndef ZIPSERV_TBE_CPU_H
#define ZIPSERV_TBE_CPU_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define ZS_HDR_BYTES 64u
#define ZS_VERSION 2u
#define ZS_TILE_8X8 1u
#define ZS_TILE_16X64 2u
#define ZS_DTYPE_BF16 0u
#define ZS_DTYPE_E4M3 1u
#define ZS_DTYPE_E5M2 2u
#define ZS_MAX_M 64

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t tile_kind;
    uint32_t dtype;
    uint32_t code_width;
    uint32_t tile_rows;
    uint32_t tile_cols;
    uint32_t num_tiles;
    uint32_t words_per_tile;
    uint32_t escape_count;
    uint32_t num_codebook;
    uint64_t cb_packed;
    const uint8_t* bm0;
    const uint8_t* bm1;
    const uint8_t* bm2;
    const uint8_t* sm;
    const uint8_t* esc_offs;
    const uint8_t* escapes;
} ZsView;

static inline uint32_t zs_read_le32(const uint8_t* ptr) {
    return (uint32_t)ptr[0] | ((uint32_t)ptr[1] << 8u)
        | ((uint32_t)ptr[2] << 16u) | ((uint32_t)ptr[3] << 24u);
}

static inline uint64_t zs_read_le64(const uint8_t* ptr) {
    return (uint64_t)zs_read_le32(ptr) | ((uint64_t)zs_read_le32(ptr + 4) << 32u);
}

static inline void zs_write_le32(uint8_t* ptr, const uint32_t value) {
    ptr[0] = (uint8_t)(value & 0xFFu);
    ptr[1] = (uint8_t)((value >> 8u) & 0xFFu);
    ptr[2] = (uint8_t)((value >> 16u) & 0xFFu);
    ptr[3] = (uint8_t)((value >> 24u) & 0xFFu);
}

static inline void zs_write_le64(uint8_t* ptr, const uint64_t value) {
    zs_write_le32(ptr, (uint32_t)(value & 0xFFFFFFFFULL));
    zs_write_le32(ptr + 4, (uint32_t)(value >> 32u));
}

static inline uint32_t zs_popcount64(uint64_t bits) {
    bits = bits - ((bits >> 1u) & 0x5555555555555555ULL);
    bits = (bits & 0x3333333333333333ULL) + ((bits >> 2u) & 0x3333333333333333ULL);
    bits = (bits + (bits >> 4u)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint32_t)((bits * 0x0101010101010101ULL) >> 56u);
}

static inline uint64_t zs_pack_codebook(const uint8_t codebook[8]) {
    uint64_t packed = 0ULL;
    for (uint32_t i = 0u; i < 8u; ++i) packed |= ((uint64_t)codebook[i]) << (i * 8u);
    return packed;
}

static inline size_t zs_sm_bytes_per_word(const uint32_t dtype) {
    if (dtype == ZS_DTYPE_BF16) return 64u;
    if (dtype == ZS_DTYPE_E4M3) return 32u;
    return 24u;
}

static inline size_t zs_escape_bytes(const uint32_t dtype, const uint32_t escape_count) {
    if (dtype == ZS_DTYPE_E4M3) return ((size_t)escape_count + 1u) >> 1u;
    return (size_t)escape_count;
}

static inline int zs_tile_geom(const uint32_t tile_kind, uint32_t* out_h, uint32_t* out_w, uint32_t* out_wpt) {
    if (tile_kind == ZS_TILE_8X8) {
        *out_h = 8u;
        *out_w = 8u;
        *out_wpt = 1u;
        return 1;
    }

    if (tile_kind == ZS_TILE_16X64) {
        *out_h = 16u;
        *out_w = 64u;
        *out_wpt = 16u;
        return 1;
    }

    return 0;
}

static inline int zs_parse(const uint8_t* blob, const size_t blob_bytes, ZsView* out_view) {
    uint32_t tile_h = 0u;
    uint32_t tile_w = 0u;
    uint32_t exp_wpt = 0u;

    if (blob == NULL || out_view == NULL || blob_bytes < ZS_HDR_BYTES) return -1;
    if (blob[0] != 'Z' || blob[1] != 'T' || blob[2] != 'B' || blob[3] != 'E') return -1;

    const uint32_t version = blob[0x04];
    const uint32_t tile_kind = blob[0x05];
    const uint32_t dtype = blob[0x06];
    const uint32_t code_width = blob[0x07];
    const uint32_t rows = zs_read_le32(blob + 0x10);
    const uint32_t cols = zs_read_le32(blob + 0x14);
    const uint32_t tile_rows = zs_read_le32(blob + 0x18);
    const uint32_t tile_cols = zs_read_le32(blob + 0x1C);
    const uint32_t num_tiles = zs_read_le32(blob + 0x20);
    const uint32_t wpt = zs_read_le32(blob + 0x24);
    const uint32_t esc_count = zs_read_le32(blob + 0x28);
    const uint32_t total_bytes = zs_read_le32(blob + 0x2C);
    const uint64_t padded_elems = zs_read_le64(blob + 0x30);
    const uint32_t num_cb = blob[0x38];
    const uint32_t max_cb = (code_width == 2u) ? 3u : 7u;

    if (
        version != ZS_VERSION
        || dtype > ZS_DTYPE_E5M2
        || (code_width != 2u && code_width != 3u)
        || num_cb > max_cb
        || !zs_tile_geom(tile_kind, &tile_h, &tile_w, &exp_wpt)
        || wpt != exp_wpt
    ) {
        return -1;
    }

    for (uint32_t i = 0x39u; i < 0x40u; ++i) {
        if (blob[i] != 0u) return -1;
    }

    const uint32_t exp_tr = (rows == 0u) ? 0u : ((rows - 1u) / tile_h + 1u);
    const uint32_t exp_tc = (cols == 0u) ? 0u : ((cols - 1u) / tile_w + 1u);
    if (tile_rows != exp_tr || tile_cols != exp_tc) return -1;

    const uint64_t nt64 = (uint64_t)tile_rows * (uint64_t)tile_cols;
    const uint64_t total_words = nt64 * (uint64_t)wpt;
    if (nt64 != (uint64_t)num_tiles || padded_elems != total_words * 64ULL) return -1;

    const size_t bm_bytes = (size_t)total_words * 8u;
    const size_t sm_bytes = (size_t)total_words * zs_sm_bytes_per_word(dtype);
    const size_t offs_bytes = ((size_t)num_tiles + 1u) * 4u;
    const size_t esc_bytes = zs_escape_bytes(dtype, esc_count);
    const size_t expected = (size_t)ZS_HDR_BYTES + bm_bytes * code_width + sm_bytes + offs_bytes + esc_bytes;

    if (expected != (size_t)total_bytes || expected > blob_bytes) return -1;

    const uint8_t* ptr = blob + ZS_HDR_BYTES;
    out_view->rows = rows;
    out_view->cols = cols;
    out_view->tile_kind = tile_kind;
    out_view->dtype = dtype;
    out_view->code_width = code_width;
    out_view->tile_rows = tile_rows;
    out_view->tile_cols = tile_cols;
    out_view->num_tiles = num_tiles;
    out_view->words_per_tile = wpt;
    out_view->escape_count = esc_count;
    out_view->num_codebook = num_cb;
    out_view->cb_packed = zs_pack_codebook(blob + 0x08);
    out_view->bm0 = ptr;
    ptr += bm_bytes;
    out_view->bm1 = ptr;
    ptr += bm_bytes;
    out_view->bm2 = (code_width == 3u) ? ptr : NULL;
    if (code_width == 3u) ptr += bm_bytes;
    out_view->sm = ptr;
    ptr += sm_bytes;
    out_view->esc_offs = ptr;
    ptr += offs_bytes;
    out_view->escapes = ptr;
    return 0;
}

static inline uint32_t zs_extract_elem_raw(const uint8_t* raw, const uint32_t dtype, const size_t idx) {
    if (dtype == ZS_DTYPE_BF16) {
        return (uint32_t)raw[idx * 2u] | ((uint32_t)raw[idx * 2u + 1u] << 8u);
    }

    return (uint32_t)raw[idx];
}

static inline uint8_t zs_extract_exp(const uint32_t elem, const uint32_t dtype) {
    if (dtype == ZS_DTYPE_BF16) return (uint8_t)((elem >> 7u) & 0xFFu);
    if (dtype == ZS_DTYPE_E4M3) return (uint8_t)((elem >> 3u) & 0x0Fu);
    return (uint8_t)((elem >> 2u) & 0x1Fu);
}

static inline uint8_t zs_decode_exp_bf(
    const uint64_t w0,
    const uint64_t w1,
    const uint64_t w2,
    const uint32_t bit,
    const uint64_t cb_packed,
    const uint32_t word_esc_base,
    const uint8_t* safe_escapes,
    const uint32_t dtype
) {
    const uint64_t prefix = (1ULL << bit) - 1ULL;
    const uint32_t b0 = (uint32_t)((w0 >> bit) & 1ULL);
    const uint32_t b1 = (uint32_t)((w1 >> bit) & 1ULL);
    const uint32_t b2 = (uint32_t)((w2 >> bit) & 1ULL);
    const uint32_t code = b0 | (b1 << 1u) | (b2 << 2u);
    const uint32_t esc_mask = 0u - (b0 & b1 & b2);
    const uint32_t rank = zs_popcount64((w0 & w1 & w2) & prefix);
    const uint32_t esc_idx = (word_esc_base + rank) & esc_mask;
    const uint8_t cb_exp = (uint8_t)((cb_packed >> (code * 8u)) & 0xFFULL);
    const uint32_t nib_shift = (esc_idx & 1u) << 2u;
    const uint8_t raw_esc = (dtype == ZS_DTYPE_E4M3)
        ? (uint8_t)((safe_escapes[esc_idx >> 1u] >> nib_shift) & 0x0Fu)
        : safe_escapes[esc_idx];

    return (uint8_t)((cb_exp & (uint8_t)(~esc_mask)) | (raw_esc & (uint8_t)esc_mask));
}

static inline uint32_t zs_encode_size_bytes(
    const uint32_t num_tiles,
    const uint64_t total_words,
    const uint32_t dtype,
    const uint32_t code_width,
    const uint32_t esc_count
) {
    const size_t bm_bytes = (size_t)total_words * 8u * code_width;
    const size_t sm_bytes = (size_t)total_words * zs_sm_bytes_per_word(dtype);
    const size_t offs_bytes = ((size_t)num_tiles + 1u) * 4u;
    const size_t esc_bytes = zs_escape_bytes(dtype, esc_count);
    return (uint32_t)((size_t)ZS_HDR_BYTES + bm_bytes + sm_bytes + offs_bytes + esc_bytes);
}

static inline uint32_t zs_build_codebook(
    const uint64_t counts[256],
    const uint32_t max_cb,
    uint8_t codebook[8],
    uint8_t exp_to_code[256]
) {
    uint32_t num_cb = 0u;
    memset(codebook, 0, 8u);
    memset(exp_to_code, 7, 256u);

    for (uint32_t i = 0u; i < max_cb; ++i) {
        uint64_t best_count = 0ULL;
        uint32_t best_exp = 0u;

        for (uint32_t exp_val = 0u; exp_val < 256u; ++exp_val) {
            if (exp_to_code[exp_val] == 7u && counts[exp_val] > best_count) {
                best_count = counts[exp_val];
                best_exp = exp_val;
            }
        }

        if (best_count == 0ULL) break;
        codebook[num_cb] = (uint8_t)best_exp;
        exp_to_code[best_exp] = (uint8_t)num_cb;
        ++num_cb;
    }

    return num_cb;
}

static inline float zs_to_f32(const uint8_t* decoded, const uint32_t dtype, const size_t idx) {
    if (dtype == ZS_DTYPE_BF16) {
        const uint16_t b = (uint16_t)decoded[idx * 2u] | ((uint16_t)decoded[idx * 2u + 1u] << 8u);
        const uint32_t word = ((uint32_t)b & 0x7F80u) == 0x7F80u ? 0u : ((uint32_t)b << 16u);
        float value = 0.0f;
        memcpy(&value, &word, sizeof(value));
        return value;
    }

    const uint8_t b = decoded[idx];
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    if (dtype == ZS_DTYPE_E4M3) {
        const int exp_val = (int)((b >> 3u) & 0x0Fu);
        const int mant = (int)(b & 0x07u);
        if (exp_val == 15 && mant == 7) return 0.0f;
        if (exp_val == 0) return sign * ldexpf((float)mant, -9);
        return sign * ldexpf(1.0f + (float)mant * 0.125f, exp_val - 7);
    }

    const int exp_val = (int)((b >> 2u) & 0x1Fu);
    const int mant = (int)(b & 0x03u);
    if (exp_val == 31) return 0.0f;
    if (exp_val == 0) return sign * ldexpf((float)mant, -16);
    return sign * ldexpf(1.0f + (float)mant * 0.25f, exp_val - 15);
}

#endif  /* ZIPSERV_TBE_CPU_H */
