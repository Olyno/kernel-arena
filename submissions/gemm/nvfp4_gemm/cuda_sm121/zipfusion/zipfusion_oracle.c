/* zipfusion_oracle.c — Pure C99 lossless ZipFusion-NVFP4 encoder, decoder,
 * and reference GEMM oracle (zero heap allocation leaks, exact bit round-trip). */
#include "zipfusion_codec.h"
#include <stdlib.h>
#include <string.h>

static void zf_norm_freqs(const uint64_t counts[16], uint16_t freq[16], uint16_t cum[16]) {
    uint64_t total = 0u;
    for (int s = 0; s < 16; ++s) total += counts[s];
    if (total == 0u) {
        for (int s = 0; s < 16; ++s) { freq[s] = (uint16_t)(ZF_RANS_M / 16u); cum[s] = (uint16_t)((uint32_t)s * (ZF_RANS_M / 16u)); }
        return;
    }
    int sum = 0;
    double rem[16];
    for (int s = 0; s < 16; ++s) {
        if (counts[s] == 0u) { freq[s] = 0u; rem[s] = -1.0; continue; }
        double exact = ((double)counts[s] * (double)ZF_RANS_M) / (double)total;
        int floored = (int)exact;
        if (floored < 1) floored = 1;
        freq[s] = (uint16_t)floored;
        rem[s] = exact - (double)floored;
        sum += floored;
    }
    while (sum < (int)ZF_RANS_M) {
        int best = 0;
        for (int s = 1; s < 16; ++s) if (counts[s] > 0u && rem[s] > rem[best]) best = s;
        freq[best] = (uint16_t)(freq[best] + 1u); rem[best] -= 1.0; ++sum;
    }
    while (sum > (int)ZF_RANS_M) {
        int best = -1;
        for (int s = 0; s < 16; ++s) if (freq[s] > 1u && (best < 0 || freq[s] > freq[best])) best = s;
        if (best < 0) break;
        freq[best] = (uint16_t)(freq[best] - 1u); --sum;
    }
    uint16_t run = 0u;
    for (int s = 0; s < 16; ++s) { cum[s] = run; run = (uint16_t)(run + freq[s]); }
}

static size_t zf_rans_encode_chunk(
    const uint8_t *syms,
    int count,
    const uint16_t freq[16],
    const uint16_t cum[16],
    uint8_t *tmp_rev,
    size_t tmp_cap,
    uint8_t *dst
) {
    uint32_t state = ZF_RANS_L;
    size_t rlen = 0u;
    for (int i = count - 1; i >= 0; --i) {
        uint8_t s = (uint8_t)(syms[i] & 0x0Fu);
        uint32_t f = (uint32_t)freq[s];
        uint32_t c = (uint32_t)cum[s];
        uint32_t xmax = ZF_RANS_XMAX_MUL * f;
        while (state >= xmax) {
            if (rlen >= tmp_cap) return 0u;
            tmp_rev[rlen++] = (uint8_t)(state & 0xFFu);
            state >>= 8;
        }
        state = ((state / f) << ZF_RANS_BITS) + (state % f) + c;
    }

    if (rlen + 4u > tmp_cap) return 0u;
    dst[0] = (uint8_t)((state >> 24) & 0xFFu); dst[1] = (uint8_t)((state >> 16) & 0xFFu);
    dst[2] = (uint8_t)((state >> 8) & 0xFFu); dst[3] = (uint8_t)(state & 0xFFu);
    for (size_t i = 0u; i < rlen; ++i) dst[4u + i] = tmp_rev[rlen - 1u - i];
    return 4u + rlen;
}

static void zf_rans_decode_chunk(
    const uint8_t *src,
    size_t len,
    int count,
    const uint16_t freq[16],
    const uint16_t cum[16],
    const uint8_t sym_lut[ZF_RANS_M],
    uint8_t *out_syms
) {
    uint32_t state = zf_rans_read_u32_be(src);
    size_t pos = 4u;
    for (int i = 0; i < count; ++i) {
        uint32_t slot = state & ZF_RANS_MASK;
        uint8_t s = sym_lut[slot];
        out_syms[i] = s;
        state = (uint32_t)freq[s] * (state >> ZF_RANS_BITS) + (slot - (uint32_t)cum[s]);
        uint32_t b0 = (pos < len) ? (uint32_t)src[pos] : 0u;
        uint32_t n0 = (state < ZF_RANS_L) ? 1u : 0u;
        state = n0 ? ((state << 8) | b0) : state;
        pos += n0;
        uint32_t b1 = (pos < len) ? (uint32_t)src[pos] : 0u;
        uint32_t n1 = (state < ZF_RANS_L) ? 1u : 0u;
        state = n1 ? ((state << 8) | b1) : state;
        pos += n1;
    }
}

static uint8_t zf_find_mode_byte(const uint8_t *scales, int ng) {
    uint16_t hist[256];
    memset(hist, 0, sizeof(hist));
    uint8_t best = (ng > 0) ? scales[0] : 0u;
    uint16_t best_cnt = 0u;
    for (int g = 0; g < ng; ++g) {
        uint8_t v = scales[g];
        hist[v] = (uint16_t)(hist[v] + 1u);
        if (hist[v] > best_cnt) {
            best_cnt = hist[v];
            best = v;
        }
    }
    return best;
}

static size_t zf_encode_scales(const uint8_t *scales, int ng, uint8_t *base_out, uint8_t *mode_out, uint8_t *dst) {
    uint8_t base = zf_find_mode_byte(scales, ng);
    int esc2 = 0;
    int esc4 = 0;
    int all_eq = 1;
    for (int g = 0; g < ng; ++g) {
        int d = (int)scales[g] - (int)base;
        if (d != 0) all_eq = 0;
        if (d < -1 || d > 1) ++esc2;
        if (d < -7 || d > 7) ++esc4;
    }

    *base_out = base;
    if (all_eq) {
        *mode_out = (uint8_t)ZF_SC_CONST;
        return 0u;
    }

    size_t sz_raw = (size_t)ng;
    size_t hdr2 = (size_t)(ng + 3) / 4u;
    size_t hdr4 = (size_t)(ng + 1) / 2u;
    size_t sz2 = hdr2 + (size_t)esc2;
    size_t sz4 = hdr4 + (size_t)esc4;

    if (sz2 <= sz4 && sz2 < sz_raw) {
        *mode_out = (uint8_t)ZF_SC_DELTA2;
        memset(dst, 0, hdr2);
        size_t tail = hdr2;
        for (int g = 0; g < ng; ++g) {
            int d = (int)scales[g] - (int)base;
            uint8_t code = (d >= -1 && d <= 1) ? (uint8_t)(d + 1) : 3u;
            dst[g >> 2] |= (uint8_t)(code << ((g & 3) * 2));
            if (code == 3u) dst[tail++] = scales[g];
        }
        return tail;
    }

    if (sz4 < sz_raw) {
        *mode_out = (uint8_t)ZF_SC_DELTA4;
        memset(dst, 0, hdr4);
        size_t tail = hdr4;
        for (int g = 0; g < ng; ++g) {
            int d = (int)scales[g] - (int)base;
            uint8_t code = (d >= -7 && d <= 7) ? (uint8_t)(d + 7) : 15u;
            dst[g >> 1] |= (uint8_t)(code << ((g & 1) * 4));
            if (code == 15u) dst[tail++] = scales[g];
        }
        return tail;
    }

    *mode_out = (uint8_t)ZF_SC_RAW;
    memcpy(dst, scales, sz_raw);
    return sz_raw;
}

static int zf_decode_scales(const uint8_t *src, size_t sc_cap, int ng, uint8_t base, uint8_t mode, uint8_t *out) {
    if (mode == ZF_SC_CONST) { memset(out, base, (size_t)ng); return 0; }
    if (mode == ZF_SC_RAW) { if (sc_cap < (size_t)ng) return -1; memcpy(out, src, (size_t)ng); return 0; }
    if (mode == ZF_SC_DELTA2) {
        size_t tail = (size_t)(ng + 3) / 4u;
        if (sc_cap < tail) return -1;
        for (int g = 0; g < ng; ++g) {
            uint8_t code = (uint8_t)((src[g >> 2] >> ((g & 3) * 2)) & 3u);
            if (code == 3u) { if (tail >= sc_cap) return -1; out[g] = src[tail++]; }
            else out[g] = (uint8_t)((int)base + (int)code - 1);
        }
        return 0;
    }
    size_t tail = (size_t)(ng + 1) / 2u;
    if (sc_cap < tail) return -1;
    for (int g = 0; g < ng; ++g) {
        uint8_t code = (uint8_t)((src[g >> 1] >> ((g & 1) * 4)) & 15u);
        if (code == 15u) { if (tail >= sc_cap) return -1; out[g] = src[tail++]; }
        else out[g] = (uint8_t)((int)base + (int)code - 7);
    }
    return 0;
}

size_t zipfusion_max_encoded_bytes(int N, int K, int group_size) {
    int ck = zf_pick_chunk_k(K, group_size);
    if (N <= 0 || ck <= 0 || (K & 1) != 0) return 0u;
    int cpr = K / ck;
    size_t table_b = zf_align128((size_t)N * (size_t)cpr * sizeof(ZipFusionChunkDesc));
    size_t raw_b = (size_t)N * ((size_t)(K >> 1) + (size_t)(K / group_size));
    return sizeof(ZipFusionHeader) + table_b + zf_align128(raw_b + (size_t)N * (size_t)cpr * 16u);
}

int zipfusion_encode_nvfp4(
    int N, int K, int group_size, float scale2,
    const uint8_t *w_packed, const uint8_t *w_scales,
    uint8_t *out_buf, size_t out_cap, size_t *out_bytes
) {
    int ck = zf_pick_chunk_k(K, group_size);
    if (N <= 0 || ck <= 0 || (K & 1) != 0 || !w_packed || !w_scales || !out_buf || !out_bytes) return -1;
    if ((K % ck) != 0 || (ck >> 1) > 65535) return -1;
    int cpr = K / ck;
    int total_chunks = N * cpr;
    size_t table_b = zf_align128((size_t)total_chunks * sizeof(ZipFusionChunkDesc));
    if (out_cap < sizeof(ZipFusionHeader) + table_b) return -2;

    uint64_t counts[16];
    memset(counts, 0, sizeof(counts));
    size_t nib_bytes_all = (size_t)N * (size_t)(K >> 1);
    for (size_t i = 0u; i < nib_bytes_all; ++i) {
        counts[w_packed[i] & 0x0Fu]++;
        counts[(w_packed[i] >> 4) & 0x0Fu]++;
    }

    uint16_t freq[16], cum[16];
    zf_norm_freqs(counts, freq, cum);

    uint8_t *syms = (uint8_t *)malloc((size_t)ck);
    size_t tmp_cap = (size_t)ck + 64u;
    uint8_t *tmp_rev = (uint8_t *)malloc(tmp_cap);
    uint8_t *tmp_enc = (uint8_t *)malloc(tmp_cap);
    if (!syms || !tmp_rev || !tmp_enc) {
        free(syms); free(tmp_rev); free(tmp_enc);
        return -3;
    }

    memset(out_buf, 0, sizeof(ZipFusionHeader) + table_b);
    ZipFusionChunkDesc *descs = (ZipFusionChunkDesc *)(out_buf + sizeof(ZipFusionHeader));
    uint8_t *payload = out_buf + sizeof(ZipFusionHeader) + table_b;
    size_t pay_cap = out_cap - (sizeof(ZipFusionHeader) + table_b);
    size_t pay_off = 0u;
    int ng_chunk = ck / group_size;
    int ng_row = K / group_size;
    int raw_nib_b = ck >> 1;

    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < cpr; ++c) {
            int cid = r * cpr + c;
            int k0 = c * ck;
            const uint8_t *wp = w_packed + (size_t)r * (size_t)(K >> 1) + (size_t)(k0 >> 1);
            const uint8_t *ws = w_scales + (size_t)r * (size_t)ng_row + (size_t)(k0 / group_size);
            for (int i = 0; i < raw_nib_b; ++i) {
                syms[i * 2] = (uint8_t)(wp[i] & 0x0Fu);
                syms[i * 2 + 1] = (uint8_t)((wp[i] >> 4) & 0x0Fu);
            }

            size_t enc_n = zf_rans_encode_chunk(syms, ck, freq, cum, tmp_rev, tmp_cap, tmp_enc);
            uint8_t bypass = (enc_n == 0u || enc_n >= (size_t)raw_nib_b) ? 1u : 0u;
            size_t nib_b = bypass ? (size_t)raw_nib_b : enc_n;
            if (pay_off + nib_b + (size_t)ng_chunk > pay_cap) {
                free(syms); free(tmp_rev); free(tmp_enc);
                return -2;
            }
            if (bypass) memcpy(payload + pay_off, wp, nib_b);
            else memcpy(payload + pay_off, tmp_enc, nib_b);

            uint8_t base_sc = 0u, sc_mode = 0u;
            size_t sc_b = zf_encode_scales(ws, ng_chunk, &base_sc, &sc_mode, payload + pay_off + nib_b);
            descs[cid].off = (uint32_t)pay_off;
            descs[cid].nib_bytes = (uint16_t)nib_b;
            descs[cid].base_scale = base_sc;
            descs[cid].flags = (uint8_t)((sc_mode & 3u) | (bypass << 2));
            pay_off += nib_b + sc_b;
        }
    }

    free(syms); free(tmp_rev); free(tmp_enc);
    ZipFusionHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = ZF_MAGIC; hdr.version = ZF_VERSION; hdr.rows_n = N; hdr.cols_k = K;
    hdr.group_size = group_size; hdr.chunk_k = ck; hdr.chunks_per_row = cpr;
    hdr.total_chunks = total_chunks; hdr.table_bytes = (uint32_t)table_b;
    hdr.payload_bytes = (uint32_t)pay_off; hdr.scale2 = scale2;
    memcpy(hdr.nib_freq, freq, sizeof(freq));
    memcpy(hdr.nib_cum, cum, sizeof(cum));
    memcpy(out_buf, &hdr, sizeof(hdr));
    *out_bytes = sizeof(ZipFusionHeader) + table_b + pay_off;
    return 0;
}

int zipfusion_decode_nvfp4(const uint8_t *buf, size_t buf_bytes, uint8_t *w_packed, uint8_t *w_scales) {
    if (!buf || !w_packed || !w_scales || buf_bytes < sizeof(ZipFusionHeader)) return -1;
    ZipFusionHeader hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (zf_validate_header(&hdr, buf_bytes) != 0) return -1;

    uint8_t sym_lut[ZF_RANS_M];
    zf_build_sym_lut(hdr.nib_freq, sym_lut);
    const ZipFusionChunkDesc *descs = (const ZipFusionChunkDesc *)(buf + sizeof(ZipFusionHeader));
    const uint8_t *payload = buf + sizeof(ZipFusionHeader) + hdr.table_bytes;
    int ng_chunk = hdr.chunk_k / hdr.group_size, ng_row = hdr.cols_k / hdr.group_size, raw_nib_b = hdr.chunk_k >> 1;
    uint8_t *syms = (uint8_t *)malloc((size_t)hdr.chunk_k);
    if (!syms) return -3;
    int rc = 0;
    for (int r = 0; rc == 0 && r < hdr.rows_n; ++r) {
        for (int c = 0; rc == 0 && c < hdr.chunks_per_row; ++c) {
            int cid = r * hdr.chunks_per_row + c;
            ZipFusionChunkDesc cd = descs[cid];
            uint8_t sc_mode = (uint8_t)(cd.flags & 3u), bypass = (uint8_t)((cd.flags >> 2) & 1u);
            if ((size_t)cd.off > (size_t)hdr.payload_bytes || (size_t)cd.nib_bytes > (size_t)hdr.payload_bytes - (size_t)cd.off) { rc = -1; break; }
            if (bypass ? (cd.nib_bytes != raw_nib_b) : (cd.nib_bytes < 4u)) { rc = -1; break; }
            size_t sc_off = (size_t)cd.off + (size_t)cd.nib_bytes;
            size_t sc_cap = (size_t)hdr.payload_bytes - sc_off;
            int k0 = c * hdr.chunk_k;
            uint8_t *wp = w_packed + (size_t)r * (size_t)(hdr.cols_k >> 1) + (size_t)(k0 >> 1);
            uint8_t *ws = w_scales + (size_t)r * (size_t)ng_row + (size_t)(k0 / hdr.group_size);
            if (bypass) {
                memcpy(wp, payload + cd.off, (size_t)raw_nib_b);
            } else {
                zf_rans_decode_chunk(payload + cd.off, (size_t)cd.nib_bytes, hdr.chunk_k, hdr.nib_freq, hdr.nib_cum, sym_lut, syms);
                for (int i = 0; i < raw_nib_b; ++i) wp[i] = (uint8_t)((syms[i * 2] & 0x0Fu) | ((syms[i * 2 + 1] & 0x0Fu) << 4));
            }
            if (zf_decode_scales(payload + sc_off, sc_cap, ng_chunk, cd.base_scale, sc_mode, ws) != 0) rc = -1;
        }
    }
    free(syms);
    return rc;
}

double zipfusion_effective_bpw(size_t encoded_bytes, int N, int K) {
    if (N <= 0 || K <= 0) return 0.0;
    return ((double)encoded_bytes * 8.0) / ((double)N * (double)K);
}

int zipfusion_gemm_ref(int M, int N, int K, const float *a, const uint8_t *zf_buf, size_t zf_bytes, float *out) {
    if (M <= 0 || N <= 0 || K <= 0 || !a || !zf_buf || !out || zf_bytes < sizeof(ZipFusionHeader)) return -1;
    ZipFusionHeader hdr;
    memcpy(&hdr, zf_buf, sizeof(hdr));
    if (zf_validate_header(&hdr, zf_bytes) != 0 || hdr.rows_n != N || hdr.cols_k != K) return -1;
    size_t wp_b = (size_t)N * (size_t)(K >> 1);
    size_t ws_b = (size_t)N * (size_t)(K / hdr.group_size);
    uint8_t *wp = (uint8_t *)malloc(wp_b);
    uint8_t *ws = (uint8_t *)malloc(ws_b);
    if (!wp || !ws) { free(wp); free(ws); return -3; }
    int rc = zipfusion_decode_nvfp4(zf_buf, zf_bytes, wp, ws);
    if (rc == 0) {
        int ng = K / hdr.group_size;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                const uint8_t *wpr = wp + (size_t)n * (size_t)(K >> 1);
                const uint8_t *wsr = ws + (size_t)n * (size_t)ng;
                for (int g = 0; g < ng; ++g) {
                    float sc = zf_e4m3_to_f32(wsr[g]) * hdr.scale2;
                    int kbase = g * hdr.group_size;
                    float gsum = 0.0f;
                    for (int i = 0; i < hdr.group_size; i += 2) {
                        uint8_t pb = wpr[(kbase + i) >> 1];
                        gsum += zf_e2m1_to_f32(pb & 0x0Fu) * a[(size_t)m * (size_t)K + kbase + i];
                        gsum += zf_e2m1_to_f32((pb >> 4) & 0x0Fu) * a[(size_t)m * (size_t)K + kbase + i + 1];
                    }
                    acc += sc * gsum;
                }
                out[(size_t)m * (size_t)N + n] = acc;
            }
        }
    }
    free(wp); free(ws);
    return rc;
}
