/* SPDX-License-Identifier: Apache-2.0 */
/* Adapted from the TMA4 super-block rANS NVFP4 block-scale design by Layr Labs. */
/* C99 CPU oracle & codec for v1 TMA4 and v2 warp-interleaved kNS=4 rANS NVFP4 GEMM. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SR_MAGIC 0x53524134u
#define SR_VERSION 1u
#define SR2_VERSION 2u
#define SR3_VERSION 3u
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

#define SR2_TILE_N 32
#define SR2_NUM_STATES 4
#define SR2_RING_PAD_BYTES 1024u
#define SR2_HDR_BYTES 48u
#define SR2_LUT_OFF SR2_HDR_BYTES
#define SR2_META_OFF (SR2_LUT_OFF + SR_RANS_M * 4u)
#define SR2_STATE_BYTES (SR2_NUM_STATES * SR_LANES * 4u)

#define SR3_TILE_N 32
#define SR3_WARPS 4
#define SR3_ROWS_PER_WARP 8
#define SR3_MAX_SYMS 128
#define SR3_FLAG_PAL_U8 1u
#define SR3_PAL_OFF 64u
#define SR3_HDR_BYTES 192u
#define SR3_LUT_OFF SR3_HDR_BYTES
#define SR3_META_OFF (SR3_LUT_OFF + SR_RANS_M * 4u)
#define SR3_WARP_STATE_BYTES (SR_LANES * 4u)
#define SR3_PAD_BYTES 1024u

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

static int sr_valid_blob_v1(int N, int K, const uint8_t* blob) {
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

static int sr_valid_blob_v2(int N, int K, const uint8_t* blob) {
    if (!blob || N <= 0 || K <= 0 || (N % SR2_TILE_N) != 0 || (K % SR_TILE_K) != 0) return 0;
    const uint32_t k_splits = sr_read_u32(blob + 16);
    const uint32_t k_tiles = (uint32_t)(K / SR_TILE_K);
    return sr_read_u32(blob) == SR_MAGIC
        && sr_read_u32(blob + 4) == SR2_VERSION
        && sr_read_u32(blob + 8) == (uint32_t)N
        && sr_read_u32(blob + 12) == (uint32_t)K
        && k_splits >= 1u
        && k_splits <= 16u
        && (k_tiles % k_splits) == 0u
        && sr_read_u32(blob + 20) == (uint32_t)SR2_TILE_N
        && sr_read_u32(blob + 24) == (uint32_t)SR_TILE_K;
}

static int sr_valid_blob_v3(int N, int K, const uint8_t* blob) {
    if (!blob || N <= 0 || K <= 0 || (N % SR3_TILE_N) != 0 || (K % SR_TILE_K) != 0) return 0;
    const uint32_t k_splits = sr_read_u32(blob + 16);
    const uint32_t k_tiles = (uint32_t)(K / SR_TILE_K);
    return sr_read_u32(blob) == SR_MAGIC
        && sr_read_u32(blob + 4) == SR3_VERSION
        && sr_read_u32(blob + 8) == (uint32_t)N
        && sr_read_u32(blob + 12) == (uint32_t)K
        && k_splits >= 1u
        && k_splits <= 16u
        && (k_tiles % k_splits) == 0u
        && sr_read_u32(blob + 20) == (uint32_t)SR3_TILE_N
        && sr_read_u32(blob + 24) == (uint32_t)SR_TILE_K;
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

size_t srans_nvfp4_v2_max_blob_bytes(int N, int K, int k_splits) {
    if (N <= 0 || K <= 0 || k_splits <= 0 || (N % SR2_TILE_N) != 0 || (K % (SR_TILE_K * k_splits)) != 0) return 0u;
    const size_t num_streams = (size_t)(N / SR2_TILE_N) * (size_t)k_splits;
    const size_t states_off = sr_align16(SR2_META_OFF + num_streams * 8u);
    const size_t rans_off = sr_align16(states_off + num_streams * SR2_STATE_BYTES);
    const size_t max_words = (size_t)SR2_TILE_N * (size_t)(K / SR_GROUP / k_splits);
    return rans_off + num_streams * sr_align16(max_words * 2u) + SR2_RING_PAD_BYTES;
}

size_t srans_nvfp4_v3_max_blob_bytes(int N, int K, int k_splits) {
    if (N <= 0 || K <= 0 || k_splits <= 0 || (N % SR3_TILE_N) != 0 || (K % (SR_TILE_K * k_splits)) != 0) return 0u;
    const size_t num_sub = (size_t)(N / SR3_ROWS_PER_WARP) * (size_t)k_splits;
    const size_t states_off = sr_align16(SR3_META_OFF + num_sub * 8u);
    const size_t rans_off = sr_align16(states_off + num_sub * SR3_WARP_STATE_BYTES);
    const size_t max_words = (size_t)SR3_ROWS_PER_WARP * (size_t)(K / SR_GROUP / k_splits) * 2u;
    return rans_off + num_sub * sr_align16(max_words * 2u) + SR3_PAD_BYTES;
}

int srans_nvfp4_encode_cpu(
    int N, int K, const uint8_t* scale_idx, const uint32_t* freqs,
    uint8_t* blob_out, size_t blob_cap, size_t* blob_bytes_out
) {
    if (!scale_idx || !freqs || !blob_out || !blob_bytes_out) return -1;
    if (N <= 0 || K <= 0 || (N % SR_TILE_N) != 0 || (K % SR_TILE_K) != 0) return -2;

    uint32_t cum[65];
    cum[0] = 0u;
    for (int s = 0; s < 64; ++s) cum[s + 1] = cum[s] + freqs[s];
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
                    const int row = nt * SR_TILE_N + local / SR_GROUPS_PER_TILE;
                    const int grp = (kt0 + st) * SR_GROUPS_PER_TILE + local % SR_GROUPS_PER_TILE;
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
                    sr_write_u16(dst + SR_SB_HDR_BYTES + ((size_t)lane_off[lane] + (size_t)w) * 2u, rev[(int)wc[lane] - 1 - w]);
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

int srans_nvfp4_v2_encode_cpu(
    int N, int K, int k_splits, const uint8_t* scale_idx, const uint32_t* freqs,
    uint8_t* blob_out, size_t blob_cap, size_t* blob_bytes_out
) {
    if (!scale_idx || !freqs || !blob_out || !blob_bytes_out) return -1;
    if (N <= 0 || K <= 0 || k_splits <= 0 || k_splits > 16 || (N % SR2_TILE_N) != 0 || (K % (SR_TILE_K * k_splits)) != 0) return -2;

    uint32_t cum[65];
    cum[0] = 0u;
    for (int s = 0; s < 64; ++s) cum[s + 1] = cum[s] + freqs[s];
    if (cum[64] != SR_RANS_M) return -3;

    const int n_tiles = N / SR2_TILE_N;
    const int k_tiles_stream = (K / SR_TILE_K) / k_splits;
    const int groups_per_row = K / SR_GROUP;
    const size_t num_streams = (size_t)n_tiles * (size_t)k_splits;
    const size_t states_off = sr_align16(SR2_META_OFF + num_streams * 8u);
    const size_t rans_off = sr_align16(states_off + num_streams * SR2_STATE_BYTES);
    if (blob_cap < rans_off + SR2_RING_PAD_BYTES) return -4;

    memset(blob_out, 0, rans_off);
    sr_write_u32(blob_out + 0, SR_MAGIC);
    sr_write_u32(blob_out + 4, SR2_VERSION);
    sr_write_u32(blob_out + 8, (uint32_t)N);
    sr_write_u32(blob_out + 12, (uint32_t)K);
    sr_write_u32(blob_out + 16, (uint32_t)k_splits);
    sr_write_u32(blob_out + 20, SR2_TILE_N);
    sr_write_u32(blob_out + 24, SR_TILE_K);
    sr_write_u32(blob_out + 28, (uint32_t)rans_off);

    for (uint32_t s = 0u; s < 64u; ++s) {
        for (uint32_t slot = cum[s]; slot < cum[s + 1]; ++slot) {
            sr_write_u32(blob_out + SR2_LUT_OFF + slot * 4u,
                         (s & 63u) | ((freqs[s] & 0x7FFu) << 6) | ((slot - cum[s]) << 17));
        }
    }

    const size_t max_words = (size_t)k_tiles_stream * 2u * SR2_NUM_STATES * SR_LANES * 2u;
    uint16_t* rev = (uint16_t*)malloc(max_words * sizeof(uint16_t));
    if (!rev) return -5;

    size_t cursor = 0u;
    for (int nt = 0; nt < n_tiles; ++nt) {
        const int row_base = nt * SR2_TILE_N;
        for (int ks = 0; ks < k_splits; ++ks) {
            const size_t sid = (size_t)nt * (size_t)k_splits + (size_t)ks;
            const int g_stream_base = ks * k_tiles_stream * SR_GROUPS_PER_TILE;
            uint32_t states[SR2_NUM_STATES][SR_LANES];
            for (int st = 0; st < SR2_NUM_STATES; ++st) {
                for (int lane = 0; lane < SR_LANES; ++lane) states[st][lane] = SR_RANS_L;
            }

            size_t rev_cnt = 0u;
            for (int kt = k_tiles_stream - 1; kt >= 0; --kt) {
                for (int ch = 1; ch >= 0; --ch) {
                    const int g_base = g_stream_base + kt * 8 + ch * 4;
                    for (int st = SR2_NUM_STATES - 1; st >= 0; --st) {
                        for (int lane = SR_LANES - 1; lane >= 0; --lane) {
                            const int row = row_base + st * 8 + (lane >> 2);
                            const int grp = g_base + (lane & 3);
                            const uint8_t sym = scale_idx[(size_t)row * (size_t)groups_per_row + (size_t)grp];
                            if (sym >= 64u || freqs[sym] == 0u) {
                                free(rev);
                                return -6;
                            }
                            const uint32_t freq = freqs[sym];
                            const uint32_t x_max = ((SR_RANS_L >> 10) << 16) * freq;
                            uint32_t state = states[st][lane];
                            while (state >= x_max) {
                                rev[rev_cnt++] = (uint16_t)(state & 0xFFFFu);
                                state >>= 16;
                            }
                            states[st][lane] = ((state / freq) << 10) + (state % freq) + cum[sym];
                        }
                    }
                }
            }

            const size_t stream_bytes = sr_align16(rev_cnt * 2u);
            if (rans_off + cursor + stream_bytes + SR2_RING_PAD_BYTES > blob_cap) {
                free(rev);
                return -7;
            }
            sr_write_u32(blob_out + SR2_META_OFF + sid * 4u, (uint32_t)cursor);
            sr_write_u32(blob_out + SR2_META_OFF + num_streams * 4u + sid * 4u, (uint32_t)rev_cnt);
            uint8_t* sp = blob_out + states_off + sid * SR2_STATE_BYTES;
            for (int st = 0; st < SR2_NUM_STATES; ++st) {
                for (int lane = 0; lane < SR_LANES; ++lane) {
                    sr_write_u32(sp + (size_t)(st * SR_LANES + lane) * 4u, states[st][lane]);
                }
            }
            uint8_t* dst = blob_out + rans_off + cursor;
            memset(dst, 0, stream_bytes);
            for (size_t w = 0u; w < rev_cnt; ++w) {
                sr_write_u16(dst + w * 2u, rev[rev_cnt - 1u - w]);
            }
            cursor += stream_bytes;
        }
    }
    memset(blob_out + rans_off + cursor, 0, SR2_RING_PAD_BYTES);
    *blob_bytes_out = rans_off + cursor + SR2_RING_PAD_BYTES;
    free(rev);
    return 0;
}

int srans_nvfp4_v3_encode_cpu(
    int N, int K, int k_splits, const uint8_t* scale_idx, const uint32_t* freqs,
    const uint8_t* pal_ue4m3, uint8_t* blob_out, size_t blob_cap, size_t* blob_bytes_out
) {
    if (!scale_idx || !freqs || !blob_out || !blob_bytes_out) return -1;
    if (N <= 0 || K <= 0 || k_splits <= 0 || k_splits > 16 || (N % SR3_TILE_N) != 0 || (K % (SR_TILE_K * k_splits)) != 0) return -2;

    uint32_t cum[SR3_MAX_SYMS + 1];
    cum[0] = 0u;
    for (int s = 0; s < SR3_MAX_SYMS; ++s) cum[s + 1] = cum[s] + freqs[s];
    if (cum[SR3_MAX_SYMS] != SR_RANS_M) return -3;

    const int n_warps_tot = N / SR3_ROWS_PER_WARP;
    const int k_steps_stream = (K / SR_TILE_K) / k_splits;
    const int groups_per_row = K / SR_GROUP;
    const size_t num_sub = (size_t)n_warps_tot * (size_t)k_splits;
    const size_t states_off = sr_align16(SR3_META_OFF + num_sub * 8u);
    const size_t rans_off = sr_align16(states_off + num_sub * SR3_WARP_STATE_BYTES);
    if (blob_cap < rans_off + SR3_PAD_BYTES) return -4;

    memset(blob_out, 0, rans_off);
    sr_write_u32(blob_out + 0, SR_MAGIC);
    sr_write_u32(blob_out + 4, SR3_VERSION);
    sr_write_u32(blob_out + 8, (uint32_t)N);
    sr_write_u32(blob_out + 12, (uint32_t)K);
    sr_write_u32(blob_out + 16, (uint32_t)k_splits);
    sr_write_u32(blob_out + 20, SR3_TILE_N);
    sr_write_u32(blob_out + 24, SR_TILE_K);
    sr_write_u32(blob_out + 28, (uint32_t)rans_off);
    if (pal_ue4m3) {
        sr_write_u32(blob_out + 32, SR3_FLAG_PAL_U8);
        for (int s = 0; s < SR3_MAX_SYMS; ++s) {
            const uint8_t v = pal_ue4m3[s] & 0x7Fu;
            blob_out[SR3_PAL_OFF + s] = (v == 0x7Fu) ? 0u : v;
        }
    }

    for (uint32_t s = 0u; s < (uint32_t)SR3_MAX_SYMS; ++s) {
        for (uint32_t slot = cum[s]; slot < cum[s + 1]; ++slot) {
            sr_write_u32(blob_out + SR3_LUT_OFF + slot * 4u,
                         (s & 0x7Fu) | ((freqs[s] & 0x7FFu) << 7) | ((slot - cum[s]) << 18));
        }
    }

    const size_t max_words = (size_t)k_steps_stream * 2u * SR_LANES * 2u;
    uint16_t* rev = (uint16_t*)malloc(max_words * sizeof(uint16_t));
    if (!rev) return -5;

    size_t cursor = 0u;
    for (int nw = 0; nw < n_warps_tot; ++nw) {
        const int row_base = nw * SR3_ROWS_PER_WARP;
        for (int ks = 0; ks < k_splits; ++ks) {
            const size_t sub_id = (size_t)nw * (size_t)k_splits + (size_t)ks;
            const int g_stream_base = ks * k_steps_stream * SR_GROUPS_PER_TILE;
            uint32_t states[SR_LANES];
            for (int lane = 0; lane < SR_LANES; ++lane) states[lane] = SR_RANS_L;

            size_t rev_cnt = 0u;
            for (int step = k_steps_stream - 1; step >= 0; --step) {
                for (int kh = 1; kh >= 0; --kh) {
                    const int g_base = g_stream_base + step * 8 + kh * 4;
                    for (int lane = SR_LANES - 1; lane >= 0; --lane) {
                        const int row = row_base + (lane >> 2);
                        const int grp = g_base + (lane & 3);
                        const uint8_t sym = scale_idx[(size_t)row * (size_t)groups_per_row + (size_t)grp];
                        if (sym >= (uint8_t)SR3_MAX_SYMS || freqs[sym] == 0u) {
                            free(rev);
                            return -6;
                        }
                        const uint32_t freq = freqs[sym];
                        const uint32_t x_max = ((SR_RANS_L >> 10) << 16) * freq;
                        uint32_t state = states[lane];
                        while (state >= x_max) {
                            rev[rev_cnt++] = (uint16_t)(state & 0xFFFFu);
                            state >>= 16;
                        }
                        states[lane] = ((state / freq) << 10) + (state % freq) + cum[sym];
                    }
                }
            }

            const size_t stream_bytes = sr_align16(rev_cnt * 2u);
            if (rans_off + cursor + stream_bytes + SR3_PAD_BYTES > blob_cap) {
                free(rev);
                return -7;
            }
            sr_write_u32(blob_out + SR3_META_OFF + sub_id * 4u, (uint32_t)cursor);
            sr_write_u32(blob_out + SR3_META_OFF + num_sub * 4u + sub_id * 4u, (uint32_t)rev_cnt);
            uint8_t* sp = blob_out + states_off + sub_id * SR3_WARP_STATE_BYTES;
            for (int lane = 0; lane < SR_LANES; ++lane) {
                sr_write_u32(sp + (size_t)lane * 4u, states[lane]);
            }
            uint8_t* dst = blob_out + rans_off + cursor;
            memset(dst, 0, stream_bytes);
            for (size_t w = 0u; w < rev_cnt; ++w) {
                sr_write_u16(dst + w * 2u, rev[rev_cnt - 1u - w]);
            }
            cursor += stream_bytes;
        }
    }
    memset(blob_out + rans_off + cursor, 0, SR3_PAD_BYTES);
    *blob_bytes_out = rans_off + cursor + SR3_PAD_BYTES;
    free(rev);
    return 0;
}

static void sr_decode_sb(const uint8_t* lut_ptr, const uint8_t* sb_ptr, int stages, uint8_t* out_tile) {
    const int syms_per_lane = (stages * SR_STAGE_SYMS) / SR_LANES;
    for (int lane = 0; lane < SR_LANES; ++lane) {
        uint32_t state = sr_read_u32(sb_ptr + (size_t)lane * 4u);
        const uint16_t off = sr_read_u16(sb_ptr + 128u + (size_t)lane * 2u);
        const uint16_t wc = sr_read_u16(sb_ptr + 192u + (size_t)lane * 2u);
        uint16_t pos = 0u;
        for (int i = 0; i < syms_per_lane; ++i) {
            const uint32_t e = sr_read_u32(lut_ptr + (state & (SR_RANS_M - 1u)) * 4u);
            const uint32_t sym = e & 63u;
            state = ((e >> 6) & 0x7FFu) * (state >> 10) + (e >> 17);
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

int srans_nvfp4_decode_scales_cpu(int N, int K, const uint8_t* blob, size_t blob_bytes, uint8_t* scale_idx_out) {
    if (!sr_valid_blob_v1(N, K, blob) || !scale_idx_out) return -1;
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
                    memcpy(scale_idx_out + (size_t)row * (size_t)groups_per_row + (size_t)grp0,
                           sb_tile + st * SR_STAGE_SYMS + r * SR_GROUPS_PER_TILE, SR_GROUPS_PER_TILE);
                }
            }
        }
    }
    free(sb_tile);
    return 0;
}

int srans_nvfp4_v2_decode_scales_cpu(int N, int K, const uint8_t* blob, size_t blob_bytes, uint8_t* scale_idx_out) {
    if (!sr_valid_blob_v2(N, K, blob) || !scale_idx_out) return -1;
    const uint32_t k_splits = sr_read_u32(blob + 16);
    const uint32_t rans_off = sr_read_u32(blob + 28);
    const int n_tiles = N / SR2_TILE_N;
    const int k_tiles_stream = (K / SR_TILE_K) / (int)k_splits;
    const int groups_per_row = K / SR_GROUP;
    const size_t num_streams = (size_t)n_tiles * (size_t)k_splits;
    const size_t states_off = sr_align16(SR2_META_OFF + num_streams * 8u);
    const uint8_t* lut_ptr = blob + SR2_LUT_OFF;

    for (int nt = 0; nt < n_tiles; ++nt) {
        const int row_base = nt * SR2_TILE_N;
        for (int ks = 0; ks < (int)k_splits; ++ks) {
            const size_t sid = (size_t)nt * (size_t)k_splits + (size_t)ks;
            const uint32_t stream_off = sr_read_u32(blob + SR2_META_OFF + sid * 4u);
            const uint32_t word_len = sr_read_u32(blob + SR2_META_OFF + num_streams * 4u + sid * 4u);
            if ((size_t)rans_off + stream_off + (size_t)word_len * 2u > blob_bytes) return -2;

            const uint8_t* sp = blob + states_off + sid * SR2_STATE_BYTES;
            const uint8_t* words = blob + rans_off + stream_off;
            uint32_t states[SR2_NUM_STATES][SR_LANES];
            for (int st = 0; st < SR2_NUM_STATES; ++st) {
                for (int lane = 0; lane < SR_LANES; ++lane) {
                    states[st][lane] = sr_read_u32(sp + (size_t)(st * SR_LANES + lane) * 4u);
                }
            }

            uint32_t pos = 0u;
            const int g_stream_base = ks * k_tiles_stream * SR_GROUPS_PER_TILE;
            for (int kt = 0; kt < k_tiles_stream; ++kt) {
                for (int ch = 0; ch < 2; ++ch) {
                    const int g_base = g_stream_base + kt * 8 + ch * 4;
                    for (int st = 0; st < SR2_NUM_STATES; ++st) {
                        for (int lane = 0; lane < SR_LANES; ++lane) {
                            uint32_t state = states[st][lane];
                            const uint32_t e = sr_read_u32(lut_ptr + (state & (SR_RANS_M - 1u)) * 4u);
                            const uint32_t sym = e & 63u;
                            state = ((e >> 6) & 0x7FFu) * (state >> 10) + (e >> 17);
                            if (state < SR_RANS_L && pos < word_len) {
                                state = (state << 16) | (uint32_t)sr_read_u16(words + (size_t)pos * 2u);
                                ++pos;
                            }
                            states[st][lane] = state;
                            const int row = row_base + st * 8 + (lane >> 2);
                            const int grp = g_base + (lane & 3);
                            scale_idx_out[(size_t)row * (size_t)groups_per_row + (size_t)grp] = (uint8_t)sym;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

int srans_nvfp4_v3_decode_scales_cpu(int N, int K, const uint8_t* blob, size_t blob_bytes, uint8_t* scale_idx_out) {
    if (!sr_valid_blob_v3(N, K, blob) || !scale_idx_out) return -1;
    const uint32_t k_splits = sr_read_u32(blob + 16);
    const uint32_t rans_off = sr_read_u32(blob + 28);
    const int n_warps_tot = N / SR3_ROWS_PER_WARP;
    const int k_steps_stream = (K / SR_TILE_K) / (int)k_splits;
    const int groups_per_row = K / SR_GROUP;
    const size_t num_sub = (size_t)n_warps_tot * (size_t)k_splits;
    const size_t states_off = sr_align16(SR3_META_OFF + num_sub * 8u);
    const uint8_t* lut_ptr = blob + SR3_LUT_OFF;

    for (int nw = 0; nw < n_warps_tot; ++nw) {
        const int row_base = nw * SR3_ROWS_PER_WARP;
        for (int ks = 0; ks < (int)k_splits; ++ks) {
            const size_t sub_id = (size_t)nw * (size_t)k_splits + (size_t)ks;
            const uint32_t stream_off = sr_read_u32(blob + SR3_META_OFF + sub_id * 4u);
            const uint32_t word_len = sr_read_u32(blob + SR3_META_OFF + num_sub * 4u + sub_id * 4u);
            if ((size_t)rans_off + stream_off + (size_t)word_len * 2u > blob_bytes) return -2;

            const uint8_t* sp = blob + states_off + sub_id * SR3_WARP_STATE_BYTES;
            const uint8_t* words = blob + rans_off + stream_off;
            uint32_t states[SR_LANES];
            for (int lane = 0; lane < SR_LANES; ++lane) {
                states[lane] = sr_read_u32(sp + (size_t)lane * 4u);
            }
            uint32_t pos = 0u;
            const int g_stream_base = ks * k_steps_stream * SR_GROUPS_PER_TILE;
            for (int step = 0; step < k_steps_stream; ++step) {
                for (int kh = 0; kh < 2; ++kh) {
                    const int g_base = g_stream_base + step * 8 + kh * 4;
                    for (int lane = 0; lane < SR_LANES; ++lane) {
                        uint32_t state = states[lane];
                        const uint32_t e = sr_read_u32(lut_ptr + (state & (SR_RANS_M - 1u)) * 4u);
                        const uint32_t sym = e & 0x7Fu;
                        state = ((e >> 7) & 0x7FFu) * (state >> 10) + (e >> 18);
                        if (state < SR_RANS_L && pos < word_len) {
                            state = (state << 16) | (uint32_t)sr_read_u16(words + (size_t)pos * 2u);
                            ++pos;
                        }
                        states[lane] = state;
                        const int row = row_base + (lane >> 2);
                        const int grp = g_base + (lane & 3);
                        scale_idx_out[(size_t)row * (size_t)groups_per_row + (size_t)grp] = (uint8_t)sym;
                    }
                }
            }
        }
    }
    return 0;
}

static uint8_t* sr_decode_any(int N, int K, const uint8_t* blob) {
    const int groups_per_row = K / SR_GROUP;
    const int is_v1 = sr_valid_blob_v1(N, K, blob);
    const int is_v2 = !is_v1 && sr_valid_blob_v2(N, K, blob);
    const int is_v3 = !is_v1 && !is_v2 && sr_valid_blob_v3(N, K, blob);
    if (!is_v1 && !is_v2 && !is_v3) return NULL;

    uint8_t* decoded = (uint8_t*)malloc((size_t)N * (size_t)groups_per_row);
    if (!decoded) return NULL;

    if (is_v1) {
        const size_t total_sbs = (size_t)(N / SR_TILE_N) * (size_t)((K / SR_TILE_K + SR_SB_STAGES - 1) / SR_SB_STAGES);
        const size_t meta_end = sr_align16(SR_OFF_TABLE_OFF + (total_sbs + 1u) * 4u);
        const uint32_t data_bytes = sr_read_u32(blob + SR_OFF_TABLE_OFF + total_sbs * 4u);
        if (srans_nvfp4_decode_scales_cpu(N, K, blob, meta_end + data_bytes, decoded) != 0) {
            free(decoded);
            return NULL;
        }
        return decoded;
    }

    const uint32_t k_splits = sr_read_u32(blob + 16);
    const uint32_t rans_off = sr_read_u32(blob + 28);
    if (is_v3) {
        const size_t num_sub = (size_t)(N / SR3_ROWS_PER_WARP) * (size_t)k_splits;
        const uint32_t last_off = sr_read_u32(blob + SR3_META_OFF + (num_sub - 1u) * 4u);
        const uint32_t last_len = sr_read_u32(blob + SR3_META_OFF + num_sub * 4u + (num_sub - 1u) * 4u);
        const size_t total_b = (size_t)rans_off + last_off + (size_t)last_len * 2u;
        if (srans_nvfp4_v3_decode_scales_cpu(N, K, blob, total_b, decoded) != 0) {
            free(decoded);
            return NULL;
        }
        return decoded;
    }
    const size_t num_streams = (size_t)(N / SR2_TILE_N) * (size_t)k_splits;
    const uint32_t last_off = sr_read_u32(blob + SR2_META_OFF + (num_streams - 1u) * 4u);
    const uint32_t last_len = sr_read_u32(blob + SR2_META_OFF + num_streams * 4u + (num_streams - 1u) * 4u);
    if (srans_nvfp4_v2_decode_scales_cpu(N, K, blob, (size_t)rans_off + last_off + (size_t)last_len * 2u, decoded) != 0) {
        free(decoded);
        return NULL;
    }
    return decoded;
}

#define SR4_VERSION 4u
#define SR4_TILE_U4 136

int srans_nvfp4_p4e_encode_cpu(
    int N, int K, const uint8_t* raw_scales,
    uint32_t* pal4_out, uint32_t* n4_tiles_out, uint32_t* esc_off_out,
    uint8_t* esc_bytes_out, size_t esc_cap, size_t* esc_len_out
) {
    if (!raw_scales || !pal4_out || !n4_tiles_out || !esc_off_out || !esc_bytes_out || !esc_len_out) return -1;
    if (N <= 0 || K <= 0 || (K & 127) != 0) return -2;

    uint64_t cnt[128];
    memset(cnt, 0, sizeof(cnt));
    const int groups = K >> 4;
    const size_t n_sc = (size_t)N * (size_t)groups;
    for (size_t i = 0u; i < n_sc; ++i) {
        uint8_t b = raw_scales[i] & 0x7Fu;
        if (b == 0x7Fu) b = 0u;
        cnt[b]++;
    }

    uint8_t order[128];
    for (int i = 0; i < 128; ++i) order[i] = (uint8_t)i;
    for (int i = 0; i < 15; ++i) {
        int best = i;
        for (int j = i + 1; j < 128; ++j) {
            if (cnt[order[j]] > cnt[order[best]]) best = j;
        }
        const uint8_t tmp = order[i];
        order[i] = order[best];
        order[best] = tmp;
    }

    uint8_t b2n[128];
    uint8_t pal_b[16];
    memset(b2n, 15, sizeof(b2n));
    memset(pal_b, 0, sizeof(pal_b));
    for (int i = 0; i < 15; ++i) {
        pal_b[i] = order[i];
        b2n[order[i]] = (uint8_t)i;
    }
    memcpy(pal4_out, pal_b, sizeof(pal_b));

    const int k_steps = K >> 7;
    size_t esc_pos = 0u;
    for (int gn = 0; gn < N; ++gn) {
        esc_off_out[gn] = (uint32_t)esc_pos;
        const int nb = gn >> 5;
        const int loc = gn & 31;
        for (int s = 0; s < k_steps; ++s) {
            uint32_t word = 0u;
            const uint8_t* sp = raw_scales + (size_t)gn * (size_t)groups + (size_t)s * 8u;
            for (int j = 0; j < 8; ++j) {
                uint8_t b = sp[j] & 0x7Fu;
                if (b == 0x7Fu) b = 0u;
                const uint8_t nib = b2n[b];
                word |= (uint32_t)nib << (j * 4);
                if (nib == 15u) {
                    if (esc_pos >= esc_cap) return -3;
                    esc_bytes_out[esc_pos++] = b;
                }
            }
            n4_tiles_out[((size_t)nb * (size_t)k_steps + (size_t)s) * 32u + (size_t)loc] = word;
        }
    }
    *esc_len_out = esc_pos;
    return 0;
}

int srans_nvfp4_p4e_decode_scales_cpu(
    int N, int K, const uint32_t* pal4, const uint32_t* n4_tiles,
    const uint32_t* esc_off, const uint8_t* esc_bytes, uint8_t* raw_scales_out
) {
    if (!pal4 || !n4_tiles || !esc_off || !esc_bytes || !raw_scales_out) return -1;
    if (N <= 0 || K <= 0 || (K & 127) != 0) return -2;

    uint8_t pal_b[16];
    memcpy(pal_b, pal4, sizeof(pal_b));
    const int k_steps = K >> 7;
    const int groups = K >> 4;
    for (int gn = 0; gn < N; ++gn) {
        uint32_t ep = esc_off[gn];
        const int nb = gn >> 5;
        const int loc = gn & 31;
        for (int s = 0; s < k_steps; ++s) {
            const uint32_t word = n4_tiles[((size_t)nb * (size_t)k_steps + (size_t)s) * 32u + (size_t)loc];
            uint8_t* dst = raw_scales_out + (size_t)gn * (size_t)groups + (size_t)s * 8u;
            for (int j = 0; j < 8; ++j) {
                const uint8_t nib = (uint8_t)((word >> (j * 4)) & 0xFu);
                dst[j] = (nib == 15u) ? esc_bytes[ep++] : pal_b[nib];
            }
        }
    }
    return 0;
}

int srans_nvfp4_p4e_warp_encode_cpu(
    int N, int K, const uint8_t* raw_scales,
    uint32_t* pal_w8_out, uint32_t* n4_tiles_out, uint32_t* esc_off_w8_out,
    uint8_t* esc_bytes_out, size_t esc_cap, size_t* esc_len_out
) {
    if (!raw_scales || !pal_w8_out || !n4_tiles_out || !esc_off_w8_out || !esc_bytes_out || !esc_len_out) return -1;
    if (N <= 0 || K <= 0 || (K & 127) != 0) return -2;

    const int k_steps = K >> 7;
    const int groups = K >> 4;
    const int nb_cnt = (N + 31) / 32;
    const int n_warps = nb_cnt * 4;
    size_t esc_pos = 0u;
    for (int wr = 0; wr < n_warps; ++wr) {
        const int nb = wr >> 2;
        const int warp = wr & 3;
        const int r0 = wr * 8;
        const int r1 = (r0 + 8 < N) ? (r0 + 8) : N;
        uint64_t cnt[128];
        memset(cnt, 0, sizeof(cnt));
        for (int gn = r0; gn < r1; ++gn) {
            const uint8_t* rp = raw_scales + (size_t)gn * (size_t)groups;
            for (int g = 0; g < groups; ++g) {
                uint8_t b = rp[g] & 0x7Fu;
                if (b == 0x7Fu) b = 0u;
                cnt[b]++;
            }
        }
        uint8_t order[128];
        for (int i = 0; i < 128; ++i) order[i] = (uint8_t)i;
        for (int i = 0; i < 15; ++i) {
            int best = i;
            for (int j = i + 1; j < 128; ++j) {
                if (cnt[order[j]] > cnt[order[best]]) best = j;
            }
            const uint8_t tmp = order[i];
            order[i] = order[best];
            order[best] = tmp;
        }
        uint8_t b2n[128];
        uint8_t pal_b[16];
        memset(b2n, 15, sizeof(b2n));
        memset(pal_b, 0, sizeof(pal_b));
        for (int i = 0; i < 15; ++i) {
            pal_b[i] = order[i];
            b2n[order[i]] = (uint8_t)i;
        }
        memcpy(pal_w8_out + (size_t)wr * 4u, pal_b, sizeof(pal_b));
        esc_off_w8_out[wr] = (uint32_t)esc_pos;
        for (int s = 0; s < k_steps; ++s) {
            for (int gid = 0; gid < 8; ++gid) {
                const int gn = r0 + gid;
                uint32_t word = 0u;
                if (gn < N) {
                    const uint8_t* sp = raw_scales + (size_t)gn * (size_t)groups + (size_t)s * 8u;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t b = sp[j] & 0x7Fu;
                        if (b == 0x7Fu) b = 0u;
                        const uint8_t nib = b2n[b];
                        word |= (uint32_t)nib << (j * 4);
                        if (nib == 15u) {
                            if (esc_pos >= esc_cap) return -3;
                            esc_bytes_out[esc_pos++] = b;
                        }
                    }
                }
                n4_tiles_out[((size_t)nb * (size_t)k_steps + (size_t)s) * 32u + (size_t)(warp * 8 + gid)] = word;
            }
        }
    }
    *esc_len_out = esc_pos;
    return 0;
}

int srans_nvfp4_p4e_warp_decode_scales_cpu(
    int N, int K, const uint32_t* pal_w8, const uint32_t* n4_tiles,
    const uint32_t* esc_off_w8, const uint8_t* esc_bytes, uint8_t* raw_scales_out
) {
    if (!pal_w8 || !n4_tiles || !esc_off_w8 || !esc_bytes || !raw_scales_out) return -1;
    if (N <= 0 || K <= 0 || (K & 127) != 0) return -2;

    const int k_steps = K >> 7;
    const int groups = K >> 4;
    const int nb_cnt = (N + 31) / 32;
    const int n_warps = nb_cnt * 4;
    for (int wr = 0; wr < n_warps; ++wr) {
        const int nb = wr >> 2;
        const int warp = wr & 3;
        const int r0 = wr * 8;
        uint8_t pal_b[16];
        memcpy(pal_b, pal_w8 + (size_t)wr * 4u, sizeof(pal_b));
        uint32_t ep = esc_off_w8[wr];
        for (int s = 0; s < k_steps; ++s) {
            for (int gid = 0; gid < 8; ++gid) {
                const int gn = r0 + gid;
                const uint32_t word = n4_tiles[((size_t)nb * (size_t)k_steps + (size_t)s) * 32u + (size_t)(warp * 8 + gid)];
                if (gn >= N) continue;
                uint8_t* dst = raw_scales_out + (size_t)gn * (size_t)groups + (size_t)s * 8u;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t nib = (uint8_t)((word >> (j * 4)) & 0xFu);
                    dst[j] = (nib == 15u) ? esc_bytes[ep++] : pal_b[nib];
                }
            }
        }
    }
    return 0;
}

void srans_nvfp4_gemm_run(
    int M, int N, int K, int group_size,
    const float* x, const uint8_t* w_packed, const uint8_t* srans_blob,
    const float* palette, float* out
) {
    if (M <= 0 || M > 32 || N <= 0 || K <= 0 || group_size != SR_GROUP) return;
    if (!x || !w_packed || !srans_blob || !palette || !out) return;

    const int half_k = K / 2;
    const int groups_per_row = K / SR_GROUP;
    uint8_t* decoded = sr_decode_any(N, K, srans_blob);
    const uint8_t* scale_idx = decoded ? decoded : srans_blob;

    for (int m = 0; m < M; ++m) {
        const float* x_row = x + (size_t)m * (size_t)K;
        float* o_row = out + (size_t)m * (size_t)N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* w_row = w_packed + (size_t)n * (size_t)half_k;
            const uint8_t* s_row = scale_idx + (size_t)n * (size_t)groups_per_row;
            float acc = 0.0f;
            for (int g = 0; g < groups_per_row; ++g) {
                const float sc = palette[s_row[g] & 0x7Fu];
                const int k0 = g * SR_GROUP;
                float g_acc = 0.0f;
                for (int p = 0; p < SR_GROUP / 2; ++p) {
                    const uint8_t b = w_row[(k0 / 2) + p];
                    g_acc += SR_E2M1_LUT[b & 0x0Fu] * x_row[k0 + p * 2] + SR_E2M1_LUT[(b >> 4) & 0x0Fu] * x_row[k0 + p * 2 + 1];
                }
                acc += g_acc * sc;
            }
            o_row[n] = acc;
        }
    }
    free(decoded);
}

void srans_nvfp4_swiglu_run(
    int M, int N, int K, int group_size,
    const float* x, const uint8_t* w_packed, const uint8_t* srans_blob,
    const float* palette, float* out
) {
    if (M <= 0 || M > 32 || N <= 0 || (N & 1) != 0 || K <= 0 || group_size != SR_GROUP) return;
    if (!x || !w_packed || !srans_blob || !palette || !out) return;

    const int half_n = N / 2;
    const int half_k = K / 2;
    const int groups_per_row = K / SR_GROUP;
    uint8_t* decoded = sr_decode_any(N, K, srans_blob);
    const uint8_t* scale_idx = decoded ? decoded : srans_blob;

    for (int m = 0; m < M; ++m) {
        const float* x_row = x + (size_t)m * (size_t)K;
        float* o_row = out + (size_t)m * (size_t)half_n;
        for (int n = 0; n < half_n; ++n) {
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            const uint8_t* wg = w_packed + (size_t)n * (size_t)half_k;
            const uint8_t* wu = wg + (size_t)half_n * (size_t)half_k;
            const uint8_t* sg = scale_idx + (size_t)n * (size_t)groups_per_row;
            const uint8_t* su = sg + (size_t)half_n * (size_t)groups_per_row;
            for (int g = 0; g < groups_per_row; ++g) {
                const int k0 = g * SR_GROUP;
                float gg = 0.0f, gu = 0.0f;
                for (int p = 0; p < SR_GROUP / 2; ++p) {
                    const uint8_t bg = wg[(k0 / 2) + p];
                    const uint8_t bu = wu[(k0 / 2) + p];
                    const float x0 = x_row[k0 + p * 2];
                    const float x1 = x_row[k0 + p * 2 + 1];
                    gg += SR_E2M1_LUT[bg & 0x0Fu] * x0 + SR_E2M1_LUT[(bg >> 4) & 0x0Fu] * x1;
                    gu += SR_E2M1_LUT[bu & 0x0Fu] * x0 + SR_E2M1_LUT[(bu >> 4) & 0x0Fu] * x1;
                }
                acc_g += gg * palette[sg[g] & 0x7Fu];
                acc_u += gu * palette[su[g] & 0x7Fu];
            }
            o_row[n] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        }
    }
    free(decoded);
}
