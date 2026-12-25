/* SPDX-License-Identifier: Apache-2.0 */
/* Adapted from the TMA4 super-block rANS NVFP4 block-scale design by Layr Labs. */
/* C99 CPU oracle & codec for geometry-parameterized super-block rANS NVFP4 small-M GEMM. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SR_MAGIC 0x53524134u
#define SR_VERSION 1u
#define SR_TILE_N 128
#define SR_TILE_K 128
#define SR_GROUP 16
#define SR_SB_STAGES 4
#define SR_GROUPS_PER_TILE (SR_TILE_K / SR_GROUP)
#define SR_STAGE_SYMS (SR_TILE_N * SR_GROUPS_PER_TILE)
#define SR_LANES 32
#define SR_RANS_M 1024u
#define SR_RANS_L 65536u
#define SR_LUT_OFF 32u
#define SR_OFF_TABLE_OFF (SR_LUT_OFF + SR_RANS_M * 4u)
#define SR_SB_HDR_BYTES 256u
#define SR_SB_CAP_BYTES 6144u

static const float SR_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static uint32_t sr_read_u32(const uint8_t* ptr) {
    uint32_t value = 0u;
    memcpy(&value, ptr, sizeof(value));
    return value;
}

static uint16_t sr_read_u16(const uint8_t* ptr) {
    uint16_t value = 0u;
    memcpy(&value, ptr, sizeof(value));
    return value;
}

static void sr_write_u32(uint8_t* ptr, uint32_t value) {
    memcpy(ptr, &value, sizeof(value));
}

static void sr_write_u16(uint8_t* ptr, uint16_t value) {
    memcpy(ptr, &value, sizeof(value));
}

static size_t sr_align16(size_t value) {
    return (value + 15u) & ~((size_t)15u);
}

static int sr_valid_blob(int N, int K, const uint8_t* blob) {
    if (!blob || N <= 0 || K <= 0 || (N % SR_TILE_N) != 0 || (K % SR_TILE_K) != 0) return 0;
    const int n_tiles = N / SR_TILE_N;
    const int k_tiles = K / SR_TILE_K;
    const int n_sbs_row = (k_tiles + SR_SB_STAGES - 1) / SR_SB_STAGES;
    const uint32_t total_sbs = (uint32_t)(n_tiles * n_sbs_row);
    return sr_read_u32(blob) == SR_MAGIC
        && sr_read_u32(blob + 4) == SR_VERSION
        && sr_read_u32(blob + 8) == (uint32_t)N
        && sr_read_u32(blob + 12) == (uint32_t)K
        && sr_read_u32(blob + 28) == total_sbs;
}

size_t srans_nvfp4_max_blob_bytes(int N, int K) {
    if (N <= 0 || K <= 0 || (N % SR_TILE_N) != 0 || (K % SR_TILE_K) != 0) return 0u;
    const size_t n_tiles = (size_t)(N / SR_TILE_N);
    const size_t k_tiles = (size_t)(K / SR_TILE_K);
    const size_t n_sbs_row = (k_tiles + SR_SB_STAGES - 1u) / SR_SB_STAGES;
    const size_t total_sbs = n_tiles * n_sbs_row;
    const size_t meta_end = sr_align16(SR_OFF_TABLE_OFF + (total_sbs + 1u) * 4u);
    return meta_end + total_sbs * SR_SB_CAP_BYTES;
}

int srans_nvfp4_encode_cpu(
    int N,
    int K,
    const uint8_t* scale_idx,
    const uint32_t* freqs,
    uint8_t* blob_out,
    size_t blob_cap,
    size_t* blob_bytes_out
) {
    if (!scale_idx || !freqs || !blob_out || !blob_bytes_out) return -1;
    if (N <= 0 || K <= 0 || (N % SR_TILE_N) != 0 || (K % SR_TILE_K) != 0) return -2;

    uint32_t cum[65];
    cum[0] = 0u;
    for (int s = 0; s < 64; ++s) {
        cum[s + 1] = cum[s] + freqs[s];
    }
    if (cum[64] != SR_RANS_M) return -3;

    const int n_tiles = N / SR_TILE_N;
    const int k_tiles = K / SR_TILE_K;
    const int n_sbs_row = (k_tiles + SR_SB_STAGES - 1) / SR_SB_STAGES;
    const uint32_t total_sbs = (uint32_t)(n_tiles * n_sbs_row);
    const size_t meta_end = sr_align16(SR_OFF_TABLE_OFF + ((size_t)total_sbs + 1u) * 4u);
    if (blob_cap < meta_end) return -4;

    memset(blob_out, 0, meta_end);
    sr_write_u32(blob_out + 0, SR_MAGIC);
    sr_write_u32(blob_out + 4, SR_VERSION);
    sr_write_u32(blob_out + 8, (uint32_t)N);
    sr_write_u32(blob_out + 12, (uint32_t)K);
    sr_write_u32(blob_out + 16, SR_TILE_N);
    sr_write_u32(blob_out + 20, SR_TILE_K);
    sr_write_u32(blob_out + 24, (uint32_t)n_sbs_row);
    sr_write_u32(blob_out + 28, total_sbs);

    for (uint32_t s = 0u; s < 64u; ++s) {
        for (uint32_t slot = cum[s]; slot < cum[s + 1]; ++slot) {
            const uint32_t entry = (s & 63u) | ((freqs[s] & 0x7FFu) << 6) | ((slot - cum[s]) << 17);
            sr_write_u32(blob_out + SR_LUT_OFF + slot * 4u, entry);
        }
    }

    const int groups_per_row = K / SR_GROUP;
    const int max_syms_per_lane = (SR_SB_STAGES * SR_STAGE_SYMS) / SR_LANES;
    uint16_t* lane_buf = (uint16_t*)malloc((size_t)SR_LANES * (size_t)max_syms_per_lane * sizeof(uint16_t));
    if (!lane_buf) return -5;

    size_t cursor = 0u;
    uint32_t sb_idx = 0u;
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int sb = 0; sb < n_sbs_row; ++sb, ++sb_idx) {
            const int kt0 = sb * SR_SB_STAGES;
            const int stages = (k_tiles - kt0 < SR_SB_STAGES) ? (k_tiles - kt0) : SR_SB_STAGES;
            const int syms_per_lane = (stages * SR_STAGE_SYMS) / SR_LANES;
            uint32_t states[SR_LANES];
            uint16_t wc[SR_LANES];
            uint16_t lane_off[SR_LANES];
            uint16_t total_words = 0u;

            for (int lane = 0; lane < SR_LANES; ++lane) {
                uint32_t state = SR_RANS_L;
                int out_cnt = 0;
                uint16_t* rev = lane_buf + (size_t)lane * (size_t)max_syms_per_lane;
                for (int i = syms_per_lane - 1; i >= 0; --i) {
                    const int st = i / (SR_STAGE_SYMS / SR_LANES);
                    const int local = (i % (SR_STAGE_SYMS / SR_LANES)) * SR_LANES + lane;
                    const int row_l = local / SR_GROUPS_PER_TILE;
                    const int grp_l = local % SR_GROUPS_PER_TILE;
                    const int row = nt * SR_TILE_N + row_l;
                    const int grp = (kt0 + st) * SR_GROUPS_PER_TILE + grp_l;
                    const uint8_t sym = scale_idx[(size_t)row * (size_t)groups_per_row + (size_t)grp];
                    if (sym >= 64u || freqs[sym] == 0u) {
                        free(lane_buf);
                        return -6;
                    }
                    const uint32_t freq = freqs[sym];
                    const uint32_t x_max = ((SR_RANS_L >> 10) << 16) * freq;
                    while (state >= x_max) {
                        rev[out_cnt++] = (uint16_t)(state & 0xFFFFu);
                        state >>= 16;
                    }
                    state = ((state / freq) << 10) + (state % freq) + cum[sym];
                }
                states[lane] = state;
                wc[lane] = (uint16_t)out_cnt;
                lane_off[lane] = total_words;
                total_words = (uint16_t)(total_words + out_cnt);
            }

            const size_t sb_bytes = sr_align16(SR_SB_HDR_BYTES + (size_t)total_words * 2u);
            if (sb_bytes > SR_SB_CAP_BYTES || meta_end + cursor + sb_bytes > blob_cap) {
                free(lane_buf);
                return -7;
            }
            sr_write_u32(blob_out + SR_OFF_TABLE_OFF + (size_t)sb_idx * 4u, (uint32_t)cursor);
            uint8_t* dst = blob_out + meta_end + cursor;
            memset(dst, 0, sb_bytes);
            for (int lane = 0; lane < SR_LANES; ++lane) {
                sr_write_u32(dst + (size_t)lane * 4u, states[lane]);
                sr_write_u16(dst + 128u + (size_t)lane * 2u, lane_off[lane]);
                sr_write_u16(dst + 192u + (size_t)lane * 2u, wc[lane]);
                const uint16_t* rev = lane_buf + (size_t)lane * (size_t)max_syms_per_lane;
                for (int w = 0; w < (int)wc[lane]; ++w) {
                    const uint16_t word = rev[(int)wc[lane] - 1 - w];
                    sr_write_u16(dst + SR_SB_HDR_BYTES + ((size_t)lane_off[lane] + (size_t)w) * 2u, word);
                }
            }
            cursor += sb_bytes;
        }
    }
    sr_write_u32(blob_out + SR_OFF_TABLE_OFF + (size_t)total_sbs * 4u, (uint32_t)cursor);
    *blob_bytes_out = meta_end + cursor;
    free(lane_buf);
    return 0;
}

static void sr_decode_sb(
    const uint8_t* lut_ptr,
    const uint8_t* sb_ptr,
    int stages,
    uint8_t* out_tile
) {
    const int syms_per_lane = (stages * SR_STAGE_SYMS) / SR_LANES;
    for (int lane = 0; lane < SR_LANES; ++lane) {
        uint32_t state = sr_read_u32(sb_ptr + (size_t)lane * 4u);
        const uint16_t off = sr_read_u16(sb_ptr + 128u + (size_t)lane * 2u);
        const uint16_t wc = sr_read_u16(sb_ptr + 192u + (size_t)lane * 2u);
        uint16_t pos = 0u;
        for (int i = 0; i < syms_per_lane; ++i) {
            const uint32_t slot = state & (SR_RANS_M - 1u);
            const uint32_t e = sr_read_u32(lut_ptr + slot * 4u);
            const uint32_t sym = e & 63u;
            const uint32_t freq = (e >> 6) & 0x7FFu;
            const uint32_t bias = e >> 17;
            state = freq * (state >> 10) + bias;
            if (state < SR_RANS_L && pos < wc) {
                state = (state << 16) | (uint32_t)sr_read_u16(sb_ptr + SR_SB_HDR_BYTES + ((size_t)off + pos) * 2u);
                ++pos;
            }
            const int st = i / (SR_STAGE_SYMS / SR_LANES);
            const int local = (i % (SR_STAGE_SYMS / SR_LANES)) * SR_LANES + lane;
            out_tile[st * SR_STAGE_SYMS + local] = (uint8_t)sym;
        }
    }
}

int srans_nvfp4_decode_scales_cpu(
    int N,
    int K,
    const uint8_t* blob,
    size_t blob_bytes,
    uint8_t* scale_idx_out
) {
    if (!sr_valid_blob(N, K, blob) || !scale_idx_out) return -1;
    const int n_tiles = N / SR_TILE_N;
    const int k_tiles = K / SR_TILE_K;
    const int n_sbs_row = (k_tiles + SR_SB_STAGES - 1) / SR_SB_STAGES;
    const size_t total_sbs = (size_t)n_tiles * (size_t)n_sbs_row;
    const size_t meta_end = sr_align16(SR_OFF_TABLE_OFF + (total_sbs + 1u) * 4u);
    const int groups_per_row = K / SR_GROUP;
    uint8_t* sb_tile = (uint8_t*)malloc(SR_SB_STAGES * SR_STAGE_SYMS);
    if (!sb_tile) return -2;

    size_t sb_idx = 0u;
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int sb = 0; sb < n_sbs_row; ++sb, ++sb_idx) {
            const uint32_t start = sr_read_u32(blob + SR_OFF_TABLE_OFF + sb_idx * 4u);
            const uint32_t end = sr_read_u32(blob + SR_OFF_TABLE_OFF + (sb_idx + 1u) * 4u);
            if (end < start || meta_end + end > blob_bytes) {
                free(sb_tile);
                return -3;
            }
            const int kt0 = sb * SR_SB_STAGES;
            const int stages = (k_tiles - kt0 < SR_SB_STAGES) ? (k_tiles - kt0) : SR_SB_STAGES;
            sr_decode_sb(blob + SR_LUT_OFF, blob + meta_end + start, stages, sb_tile);
            for (int st = 0; st < stages; ++st) {
                for (int r = 0; r < SR_TILE_N; ++r) {
                    const int row = nt * SR_TILE_N + r;
                    const int grp0 = (kt0 + st) * SR_GROUPS_PER_TILE;
                    memcpy(
                        scale_idx_out + (size_t)row * (size_t)groups_per_row + (size_t)grp0,
                        sb_tile + st * SR_STAGE_SYMS + r * SR_GROUPS_PER_TILE,
                        SR_GROUPS_PER_TILE
                    );
                }
            }
        }
    }
    free(sb_tile);
    return 0;
}

void srans_nvfp4_gemm_run(
    int M,
    int N,
    int K,
    int group_size,
    const float* x,
    const uint8_t* w_packed,
    const uint8_t* srans_blob,
    const float* palette,
    float* out
) {
    if (M <= 0 || M > 32 || N <= 0 || K <= 0 || group_size != SR_GROUP) return;
    if (!x || !w_packed || !srans_blob || !palette || !out) return;

    const int half_k = K / 2;
    const int groups_per_row = K / SR_GROUP;
    const int is_rans = sr_valid_blob(N, K, srans_blob);
    uint8_t* decoded = NULL;
    if (is_rans) {
        const size_t total_sbs = (size_t)(N / SR_TILE_N) * (size_t)((K / SR_TILE_K + SR_SB_STAGES - 1) / SR_SB_STAGES);
        const size_t meta_end = sr_align16(SR_OFF_TABLE_OFF + (total_sbs + 1u) * 4u);
        const uint32_t data_bytes = sr_read_u32(srans_blob + SR_OFF_TABLE_OFF + total_sbs * 4u);
        decoded = (uint8_t*)malloc((size_t)N * (size_t)groups_per_row);
        if (!decoded || srans_nvfp4_decode_scales_cpu(N, K, srans_blob, meta_end + data_bytes, decoded) != 0) {
            free(decoded);
            return;
        }
    }

    const uint8_t* scale_idx = is_rans ? decoded : srans_blob;
    for (int m = 0; m < M; ++m) {
        const float* x_row = x + (size_t)m * (size_t)K;
        float* o_row = out + (size_t)m * (size_t)N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* w_row = w_packed + (size_t)n * (size_t)half_k;
            const uint8_t* s_row = scale_idx + (size_t)n * (size_t)groups_per_row;
            float acc = 0.0f;
            for (int g = 0; g < groups_per_row; ++g) {
                const float sc = palette[s_row[g] & 63u];
                const int k0 = g * SR_GROUP;
                float g_acc = 0.0f;
                for (int p = 0; p < SR_GROUP / 2; ++p) {
                    const uint8_t b = w_row[(k0 / 2) + p];
                    const float w0 = SR_E2M1_LUT[b & 0x0Fu];
                    const float w1 = SR_E2M1_LUT[(b >> 4) & 0x0Fu];
                    g_acc += w0 * x_row[k0 + p * 2] + w1 * x_row[k0 + p * 2 + 1];
                }
                acc += g_acc * sc;
            }
            o_row[n] = acc;
        }
    }
    free(decoded);
}
