/* SPDX-License-Identifier: Apache-2.0 */
/* C99 CPU oracle for ZipServ TCA-TBE lossless compressed BF16/FP8 ZipGEMM. */
#include "zipserv_tbe_cpu.h"

#include <stdlib.h>

int zipserv_encode_cpu(
    const uint8_t* weights,
    const uint32_t rows,
    const uint32_t cols,
    const uint32_t dtype,
    const uint32_t tile_kind,
    const uint32_t force_code_width,
    uint8_t* out_buf,
    const size_t out_cap,
    size_t* out_bytes
) {
    uint32_t tile_h = 0u;
    uint32_t tile_w = 0u;
    uint32_t wpt = 0u;

    if (out_bytes == NULL || dtype > ZS_DTYPE_E5M2 || !zs_tile_geom(tile_kind, &tile_h, &tile_w, &wpt)) {
        return -1;
    }

    if (force_code_width != 0u && force_code_width != 2u && force_code_width != 3u) return -1;
    if ((uint64_t)rows * (uint64_t)cols > 0ULL && weights == NULL) return -1;

    uint64_t counts[256];
    const size_t elem_count = (size_t)rows * (size_t)cols;
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0u; i < elem_count; ++i) {
        counts[zs_extract_exp(zs_extract_elem_raw(weights, dtype, i), dtype)]++;
    }

    const uint32_t tile_rows = (rows == 0u) ? 0u : ((rows - 1u) / tile_h + 1u);
    const uint32_t tile_cols = (cols == 0u) ? 0u : ((cols - 1u) / tile_w + 1u);
    const uint32_t num_tiles = tile_rows * tile_cols;
    const uint64_t total_words = (uint64_t)num_tiles * (uint64_t)wpt;
    uint32_t code_width = force_code_width;
    uint8_t codebook[8];
    uint8_t exp_to_code[256];
    uint32_t num_cb = 0u;
    uint32_t esc_count = 0u;

    if (code_width == 0u) {
        uint8_t cb2[8], map2[256], cb3[8], map3[256];
        const uint32_t n2 = zs_build_codebook(counts, 3u, cb2, map2);
        const uint32_t n3 = zs_build_codebook(counts, 7u, cb3, map3);
        uint32_t esc2 = 0u;
        uint32_t esc3 = 0u;

        for (uint32_t e = 0u; e < 256u; ++e) {
            if (map2[e] == 7u) esc2 += (uint32_t)counts[e];
            if (map3[e] == 7u) esc3 += (uint32_t)counts[e];
        }

        const int pick2 = zs_encode_size_bytes(num_tiles, total_words, dtype, 2u, esc2)
            < zs_encode_size_bytes(num_tiles, total_words, dtype, 3u, esc3);
        code_width = pick2 ? 2u : 3u;
        num_cb = pick2 ? n2 : n3;
        esc_count = pick2 ? esc2 : esc3;
        memcpy(codebook, pick2 ? cb2 : cb3, 8u);
        memcpy(exp_to_code, pick2 ? map2 : map3, 256u);
    } else {
        const uint32_t max_cb = (code_width == 2u) ? 3u : 7u;
        num_cb = zs_build_codebook(counts, max_cb, codebook, exp_to_code);
        for (uint32_t e = 0u; e < 256u; ++e) {
            if (exp_to_code[e] == 7u) esc_count += (uint32_t)counts[e];
        }
    }

    const uint32_t total_bytes = zs_encode_size_bytes(num_tiles, total_words, dtype, code_width, esc_count);
    *out_bytes = (size_t)total_bytes;
    if (out_buf == NULL) return 0;
    if (out_cap < (size_t)total_bytes) return -1;

    memset(out_buf, 0, (size_t)total_bytes);
    out_buf[0] = 'Z';
    out_buf[1] = 'T';
    out_buf[2] = 'B';
    out_buf[3] = 'E';
    out_buf[4] = (uint8_t)ZS_VERSION;
    out_buf[5] = (uint8_t)tile_kind;
    out_buf[6] = (uint8_t)dtype;
    out_buf[7] = (uint8_t)code_width;
    memcpy(out_buf + 0x08, codebook, 8u);
    zs_write_le32(out_buf + 0x10, rows);
    zs_write_le32(out_buf + 0x14, cols);
    zs_write_le32(out_buf + 0x18, tile_rows);
    zs_write_le32(out_buf + 0x1C, tile_cols);
    zs_write_le32(out_buf + 0x20, num_tiles);
    zs_write_le32(out_buf + 0x24, wpt);
    zs_write_le32(out_buf + 0x28, esc_count);
    zs_write_le32(out_buf + 0x2C, total_bytes);
    zs_write_le64(out_buf + 0x30, total_words * 64ULL);
    out_buf[0x38] = (uint8_t)num_cb;

    const size_t bm_bytes = (size_t)total_words * 8u;
    const size_t sm_bpw = zs_sm_bytes_per_word(dtype);
    uint8_t* bm0_ptr = out_buf + ZS_HDR_BYTES;
    uint8_t* bm1_ptr = bm0_ptr + bm_bytes;
    uint8_t* bm2_ptr = (code_width == 3u) ? (bm1_ptr + bm_bytes) : NULL;
    uint8_t* sm_ptr = bm0_ptr + bm_bytes * code_width;
    uint8_t* offs_ptr = sm_ptr + (size_t)total_words * sm_bpw;
    uint8_t* esc_ptr = offs_ptr + ((size_t)num_tiles + 1u) * 4u;
    uint32_t esc_cursor = 0u;

    for (uint32_t tr = 0u; tr < tile_rows; ++tr) {
        for (uint32_t tc = 0u; tc < tile_cols; ++tc) {
            const uint32_t tile_idx = tr * tile_cols + tc;
            zs_write_le32(offs_ptr + (size_t)tile_idx * 4u, esc_cursor);

            for (uint32_t word_i = 0u; word_i < wpt; ++word_i) {
                const uint32_t wg = tile_idx * wpt + word_i;
                uint64_t w0 = 0ULL;
                uint64_t w1 = 0ULL;
                uint64_t w2 = 0ULL;
                uint64_t sm0 = 0ULL;
                uint64_t sm1 = 0ULL;
                uint64_t sm2 = 0ULL;
                uint8_t* word_sm = sm_ptr + (size_t)wg * sm_bpw;

                for (uint32_t bit = 0u; bit < 64u; ++bit) {
                    const uint32_t local = word_i * 64u + bit;
                    const uint32_t gr = tr * tile_h + (local / tile_w);
                    const uint32_t gc = tc * tile_w + (local % tile_w);
                    if (gr >= rows || gc >= cols) continue;

                    const uint32_t elem = zs_extract_elem_raw(weights, dtype, (size_t)gr * cols + gc);
                    const uint8_t exp_val = zs_extract_exp(elem, dtype);
                    const uint8_t raw_code = exp_to_code[exp_val];
                    const uint8_t code = (code_width == 2u && raw_code == 7u) ? 3u : raw_code;

                    w0 |= (uint64_t)(code & 1u) << bit;
                    w1 |= (uint64_t)((code >> 1u) & 1u) << bit;
                    w2 |= (uint64_t)((code >> 2u) & 1u) << bit;

                    if (dtype == ZS_DTYPE_BF16) {
                        word_sm[bit] = (uint8_t)(((elem >> 8u) & 0x80u) | (elem & 0x7Fu));
                    } else if (dtype == ZS_DTYPE_E4M3) {
                        const uint8_t sm4 = (uint8_t)(((elem >> 4u) & 0x08u) | (elem & 0x07u));
                        word_sm[bit >> 1u] |= (uint8_t)(sm4 << ((bit & 1u) << 2u));
                    } else {
                        const uint8_t sm3 = (uint8_t)(((elem >> 5u) & 0x04u) | (elem & 0x03u));
                        sm0 |= (uint64_t)(sm3 & 1u) << bit;
                        sm1 |= (uint64_t)((sm3 >> 1u) & 1u) << bit;
                        sm2 |= (uint64_t)((sm3 >> 2u) & 1u) << bit;
                    }

                    if (raw_code == 7u) {
                        if (dtype == ZS_DTYPE_E4M3) {
                            esc_ptr[esc_cursor >> 1u] |= (uint8_t)(exp_val << ((esc_cursor & 1u) << 2u));
                        } else {
                            esc_ptr[esc_cursor] = exp_val;
                        }
                        ++esc_cursor;
                    }
                }

                zs_write_le64(bm0_ptr + (size_t)wg * 8u, w0);
                zs_write_le64(bm1_ptr + (size_t)wg * 8u, w1);
                if (bm2_ptr != NULL) zs_write_le64(bm2_ptr + (size_t)wg * 8u, w2);
                if (dtype == ZS_DTYPE_E5M2) {
                    zs_write_le64(word_sm, sm0);
                    zs_write_le64(word_sm + 8, sm1);
                    zs_write_le64(word_sm + 16, sm2);
                }
            }
        }
    }

    zs_write_le32(offs_ptr + (size_t)num_tiles * 4u, esc_cursor);
    return 0;
}

int zipserv_decode_cpu(
    const uint8_t* blob,
    const size_t blob_bytes,
    uint8_t* out_weights,
    const uint32_t expected_rows,
    const uint32_t expected_cols
) {
    ZsView view;
    uint32_t tile_h = 0u;
    uint32_t tile_w = 0u;
    uint32_t exp_wpt = 0u;

    if (zs_parse(blob, blob_bytes, &view) != 0) return -1;
    if (view.rows != expected_rows || view.cols != expected_cols) return -1;
    if (view.num_tiles == 0u) return 0;
    if (out_weights == NULL) return -1;
    (void)zs_tile_geom(view.tile_kind, &tile_h, &tile_w, &exp_wpt);

    const uint8_t dummy_zero = 0u;
    const uint8_t* safe_esc = (view.escape_count > 0u) ? view.escapes : &dummy_zero;
    const size_t sm_bpw = zs_sm_bytes_per_word(view.dtype);

    for (uint32_t tr = 0u; tr < view.tile_rows; ++tr) {
        for (uint32_t tc = 0u; tc < view.tile_cols; ++tc) {
            const uint32_t tile_idx = tr * view.tile_cols + tc;
            uint32_t word_base = zs_read_le32(view.esc_offs + (size_t)tile_idx * 4u);
            const uint32_t esc_end = zs_read_le32(view.esc_offs + (size_t)(tile_idx + 1u) * 4u);
            if (esc_end < word_base || esc_end > view.escape_count) return -1;

            for (uint32_t word_i = 0u; word_i < view.words_per_tile; ++word_i) {
                const uint32_t wg = tile_idx * view.words_per_tile + word_i;
                const uint64_t w0 = zs_read_le64(view.bm0 + (size_t)wg * 8u);
                const uint64_t w1 = zs_read_le64(view.bm1 + (size_t)wg * 8u);
                const uint64_t w2 = (view.code_width == 3u)
                    ? zs_read_le64(view.bm2 + (size_t)wg * 8u)
                    : (w0 & w1);
                const uint8_t* word_sm = view.sm + (size_t)wg * sm_bpw;
                const uint64_t sm0 = (view.dtype == ZS_DTYPE_E5M2) ? zs_read_le64(word_sm) : 0ULL;
                const uint64_t sm1 = (view.dtype == ZS_DTYPE_E5M2) ? zs_read_le64(word_sm + 8) : 0ULL;
                const uint64_t sm2 = (view.dtype == ZS_DTYPE_E5M2) ? zs_read_le64(word_sm + 16) : 0ULL;

                for (uint32_t bit = 0u; bit < 64u; ++bit) {
                    const uint32_t local = word_i * 64u + bit;
                    const uint32_t gr = tr * tile_h + (local / tile_w);
                    const uint32_t gc = tc * tile_w + (local % tile_w);
                    if (gr >= view.rows || gc >= view.cols) continue;

                    const uint8_t exp_val = zs_decode_exp_bf(
                        w0, w1, w2, bit, view.cb_packed, word_base, safe_esc, view.dtype
                    );
                    const size_t dst = (size_t)gr * view.cols + gc;

                    if (view.dtype == ZS_DTYPE_BF16) {
                        const uint8_t sb = word_sm[bit];
                        const uint16_t bits = (uint16_t)(((uint16_t)(sb & 0x80u) << 8u)
                            | ((uint16_t)exp_val << 7u) | (uint16_t)(sb & 0x7Fu));
                        out_weights[dst * 2u] = (uint8_t)(bits & 0xFFu);
                        out_weights[dst * 2u + 1u] = (uint8_t)(bits >> 8u);
                    } else if (view.dtype == ZS_DTYPE_E4M3) {
                        const uint8_t sm4 = (uint8_t)((word_sm[bit >> 1u] >> ((bit & 1u) << 2u)) & 0x0Fu);
                        out_weights[dst] = (uint8_t)(((sm4 & 0x08u) << 4u) | (exp_val << 3u) | (sm4 & 0x07u));
                    } else {
                        const uint32_t m0 = (uint32_t)((sm0 >> bit) & 1ULL);
                        const uint32_t m1 = (uint32_t)((sm1 >> bit) & 1ULL);
                        const uint32_t s_bit = (uint32_t)((sm2 >> bit) & 1ULL);
                        out_weights[dst] = (uint8_t)((s_bit << 7u) | ((uint32_t)exp_val << 2u) | (m1 << 1u) | m0);
                    }
                }

                word_base += zs_popcount64(w0 & w1 & w2);
            }

            if (word_base != esc_end) return -1;
        }
    }

    return 0;
}

void zipserv_gemm_run(
    const int num_m,
    const int num_n,
    const int num_k,
    const float* input_x,
    const uint8_t* blob,
    float* out
) {
    if (num_m <= 0 || num_m > ZS_MAX_M || num_n <= 0 || num_k <= 0) return;
    if (input_x == NULL || blob == NULL || out == NULL) return;

    const size_t max_probe = (size_t)ZS_HDR_BYTES + (size_t)num_n * (size_t)num_k * 2u;
    ZsView view;
    const int is_ztbe = (zs_parse(blob, max_probe, &view) == 0
        && view.rows == (uint32_t)num_n && view.cols == (uint32_t)num_k);
    const uint32_t dtype = is_ztbe ? view.dtype : ZS_DTYPE_BF16;
    const uint8_t* weights = blob;
    uint8_t* decoded = NULL;

    if (is_ztbe) {
        const size_t elem_bytes = (dtype == ZS_DTYPE_BF16) ? 2u : 1u;
        const size_t dec_bytes = (size_t)num_n * (size_t)num_k * elem_bytes;
        decoded = (uint8_t*)malloc(dec_bytes);
        if (decoded == NULL || zipserv_decode_cpu(blob, max_probe, decoded, (uint32_t)num_n, (uint32_t)num_k) != 0) {
            free(decoded);
            return;
        }
        weights = decoded;
    }

    for (int row_m = 0; row_m < num_m; ++row_m) {
        const float* x_row = input_x + (size_t)row_m * (size_t)num_k;
        float* o_row = out + (size_t)row_m * (size_t)num_n;

        for (int col_n = 0; col_n < num_n; ++col_n) {
            const size_t w_base = (size_t)col_n * (size_t)num_k;
            float acc = 0.0f;
            for (int col_k = 0; col_k < num_k; ++col_k) {
                acc += x_row[col_k] * zs_to_f32(weights, dtype, w_base + (size_t)col_k);
            }
            o_row[col_n] = acc;
        }
    }

    free(decoded);
}
