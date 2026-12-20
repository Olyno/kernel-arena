#include <stddef.h>
#include <stdint.h>

/*
 * Symmetric BW16 (RM(1,4)) fixed-rate 1.600-bpw MoE GEMV — C99 reference.
 *
 * Weight layout per row: K must be a multiple of 160 (n_tiles = K / 160).
 * Each tile encodes 10 contiguous 16-weight groups in 32 bytes (2 x 16B halves):
 *   first 16B  (u0[0..3]): b0[0..7] packed as 8 x uint16
 *   second 16B (u1[0..3]):
 *     u1[0]: b0[8] | (b0[9] << 16)
 *     u1[1]: 6 x 5-bit RM(1,4) indices m5[0..5] (bits 0..29)
 *     u1[2]: 4 x 5-bit m5[6..9] (bits 0..19) | s2[11:0] (bits 20..31)
 *     u1[3]: s2[43:12] (44 sign bits total per tile)
 *
 * When K is a multiple of 5120 (32 tiles), tiles are interleaved as SoA
 * (all first-16B words of a 32-tile group, then all second-16B words) to match
 * the coalesced GPU layout; smaller multiples of 160 use tile stride 32.
 * Within one SoA group of 32 tiles the first halves live at uint4 words
 * [blk*64, blk*64+32) and the second halves at [blk*64+32, blk*64+64), i.e.
 * byte offsets (blk*64+sub)*16 and (blk*64+32+sub)*16 (cuda_sm121: rp + blk*64).
 *
 * Entry points:
 *   sym_bw16_gemv_run          — base fixed-rate GEMV (stable arena ABI).
 *   sym_bw16_gemv_sparse_run   — base GEMV with a per-row CSR sparse-outlier
 *                                correction fused into the row accumulator
 *                                (zero extra global pass over `out`).
 *   sym_bw16_topk6_sparse_run  — TOPK=6 grouped-expert dispatch with routing
 *                                weights fused into the output accumulation,
 *                                each expert row carrying the same CSR epilogue.
 */

#define SYM_BW16_TOPK 6

static inline uint32_t rm14_mask16_cpu(uint32_t m) {
    uint32_t c = (0u - ((m >> 4) & 1u)) & 0xFFFFu;
    c ^= (0u - (m & 1u)) & 0xAAAAu;
    c ^= (0u - ((m >> 1) & 1u)) & 0xCCCCu;
    c ^= (0u - ((m >> 2) & 1u)) & 0xF0F0u;
    c ^= (0u - ((m >> 3) & 1u)) & 0xFF00u;
    return c;
}

static inline uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint32_t get_b0_cpu(const uint32_t u0[4], uint32_t u1_0, int j) {
    if (j < 8) {
        uint32_t w = u0[j >> 1];
        return (j & 1) ? (w >> 16) : (w & 0xFFFFu);
    }
    return (j == 8) ? (u1_0 & 0xFFFFu) : (u1_0 >> 16);
}

static inline uint32_t get_m5_cpu(uint32_t u1_1, uint32_t u1_2, int j) {
    if (j < 6) return (u1_1 >> (j * 5)) & 0x1Fu;
    return (u1_2 >> ((j - 6) * 5)) & 0x1Fu;
}

/* Decodes one weight row and returns sum(c=1 groups) + 2 * sum(c=0 groups). */
static double sym_bw16_row_dot(
    int n_tiles,
    const uint8_t* row_ptr,
    const float* x
) {
    double acc1 = 0.0;
    double acc2 = 0.0;

    for (int t = 0; t < n_tiles; ++t) {
        const int blk = t >> 5;
        const int sub = t & 31;
        const int grp_tiles = (blk + 1) * 32 <= n_tiles ? 32 : (n_tiles - blk * 32);
        const uint8_t* p0;
        const uint8_t* p1;
        if (grp_tiles == 32) {
            p0 = row_ptr + (size_t)(blk * 64 + sub) * 16u;
            p1 = row_ptr + (size_t)(blk * 64 + 32 + sub) * 16u;
        } else {
            p0 = row_ptr + (size_t)t * 32u;
            p1 = p0 + 16u;
        }

        uint32_t u0[4] = {
            read_u32_le(p0 + 0),
            read_u32_le(p0 + 4),
            read_u32_le(p0 + 8),
            read_u32_le(p0 + 12)
        };
        uint32_t u1_0 = read_u32_le(p1 + 0);
        uint32_t u1_1 = read_u32_le(p1 + 4);
        uint32_t u1_2 = read_u32_le(p1 + 8);
        uint32_t u1_3 = read_u32_le(p1 + 12);
        uint64_t s2 = ((uint64_t)u1_3 << 12) | (uint64_t)(u1_2 >> 20);
        uint32_t pos = 0u;

        const float* xt = x + (size_t)t * 160u;
        for (int j = 0; j < 10; ++j) {
            uint32_t b0 = get_b0_cpu(u0, u1_0, j);
            uint32_t c16 = rm14_mask16_cpu(get_m5_cpu(u1_1, u1_2, j));
            const float* xg = xt + j * 16;
            for (int i = 0; i < 16; ++i) {
                if ((c16 >> i) & 1u) {
                    acc1 += ((b0 >> i) & 1u) ? (double)xg[i] : -(double)xg[i];
                } else if ((b0 >> i) & 1u) {
                    uint32_t bit = (pos < 44u) ? (uint32_t)((s2 >> pos) & 1ULL) : 0u;
                    pos++;
                    acc2 += bit ? (double)xg[i] : -(double)xg[i];
                }
            }
        }
    }
    return acc1 + 2.0 * acc2;
}

/* CSR sparse-outlier correction dot for row r: sum val[j] * x[col_idx[j]]. */
static double sym_bw16_csr_dot(
    int r,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const float* val,
    const float* x
) {
    double s = 0.0;
    const int32_t j0 = row_ptr[r];
    const int32_t j1 = row_ptr[r + 1];
    for (int32_t j = j0; j < j1; ++j) {
        s += (double)val[j] * (double)x[col_idx[j]];
    }
    return s;
}

void sym_bw16_gemv_run(
    int N,
    int K,
    const float* x,
    const uint8_t* w_packed,
    const float* row_scale,
    float* out
) {
    if (N <= 0 || K <= 0 || (K % 160) != 0) return;
    const int n_tiles = K / 160;
    const size_t row_bytes = (size_t)n_tiles * 32u;

    for (int r = 0; r < N; ++r) {
        const double acc = sym_bw16_row_dot(
            n_tiles, w_packed + (size_t)r * row_bytes, x);
        out[r] = (float)acc * row_scale[r];
    }
}

void sym_bw16_gemv_sparse_run(
    int N,
    int K,
    const float* x,
    const uint8_t* w_packed,
    const float* row_scale,
    float* out,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const float* val
) {
    if (N <= 0 || K <= 0 || (K % 160) != 0) return;
    const int n_tiles = K / 160;
    const size_t row_bytes = (size_t)n_tiles * 32u;

    for (int r = 0; r < N; ++r) {
        const double acc = sym_bw16_row_dot(
            n_tiles, w_packed + (size_t)r * row_bytes, x)
            + sym_bw16_csr_dot(r, row_ptr, col_idx, val, x);
        out[r] = (float)acc * row_scale[r];
    }
}

/*
 * Grouped-expert dispatch: token t activates expert rows expert_row[t*6+k]
 * (k in 0..5) and folds each (quantized row dot + CSR outlier correction)
 * scaled by row_scale with its routing weight route_weight[t*6+k] into the
 * single output value out[t]. One write per token, no intermediate buffers.
 */
void sym_bw16_topk6_sparse_run(
    int T,
    int K,
    const float* x,
    const uint8_t* w_packed,
    const float* row_scale,
    float* out,
    const int32_t* expert_row,
    const float* route_weight,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const float* val
) {
    if (T <= 0 || K <= 0 || (K % 160) != 0) return;
    const int n_tiles = K / 160;
    const size_t row_bytes = (size_t)n_tiles * 32u;

    for (int t = 0; t < T; ++t) {
        double acc = 0.0;
        for (int k = 0; k < SYM_BW16_TOPK; ++k) {
            const int r = expert_row[t * SYM_BW16_TOPK + k];
            const double dot = sym_bw16_row_dot(
                n_tiles, w_packed + (size_t)r * row_bytes, x)
                + sym_bw16_csr_dot(r, row_ptr, col_idx, val, x);
            const float contrib = (float)dot * row_scale[r];
            acc += (double)(route_weight[t * SYM_BW16_TOPK + k] * contrib);
        }
        out[t] = (float)acc;
    }
}
