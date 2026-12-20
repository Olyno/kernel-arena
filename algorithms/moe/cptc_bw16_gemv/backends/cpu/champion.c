/* Geometry-generic C99 champion & oracle for moe/cptc_bw16_gemv.
 *
 * Two codebook families decode one expert weight row of a routed MoE GEMV:
 *
 * mode 0 -- CPTC 2.0 bpw (Computed-Permutation Trellis Coding):
 *   Per tile of 16 weights, one LSB-first u32 word drawn from the row payload at
 *   byte offset r*(hidden/4) + tile*4; each weight consumes a 2-bit branch label.
 * mode 1 -- CPTC 1.5 bpw:
 *   Per tile of 16 weights (8 pairs), three payload bytes at r*(hidden*3/16) + tile*3
 *   form an LSB-first 24-bit word; pair p spends 2 bits on weight 2p and 1 bit on 2p+1.
 *
 *   Trellis state s in [0,16) seeds deterministically from geometry:
 *   s_in = (row*13 + tile*7 + 3) & 15 (no per-row serial dependency).
 *   Per weight, exactly two integer multiplies derive the codebook index:
 *   u = (s*45) & 63 (odd multiplier -> bijective permutation of Z/64),
 *   v = (b*53) & 63 (odd multiplier -> branch spread),
 *   idx = u ^ v selects one entry of a 64-byte shaped int8 codebook;
 *   the next state folds u, v with pure XOR/shift: s = ((u>>2) ^ (v<<1)) & 15.
 *   Weight value = code * ue8m0(scale_row) / 128.
 *
 * mode 2 -- BW16 (RM(1,4) 16D Barnes-Wall lattice coset quantizer):
 *   Per block of 16 weights, an LSB-first u32 coordinate word at r*(hidden*5/16) + blk*5
 *   (2 bits per coordinate) plus one header byte holding the 5-bit RM(1,4) message m.
 *   The lattice parity bit is generated purely with XOR/parity -- zero LUT:
 *   t_j = parity(m & j) ^ ((m >> 4) & 1), n_j = (q_j << 1) | t_j,
 *   weight = (n_j - 3.5) * 0.25 * ue8m0(scale_block).
 *
 * The payload buffer is sized for the widest format (BW16, 5/16 byte per weight), so
 * narrower formats may over-read their window into the slack without touching the tail.
 * Geometry is parameterized by (hidden, rows) only; hidden must be a multiple of 16.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

/* 64-entry symmetric companded (gamma = 1.5) int8 codebook: 64 bytes exactly. */
static const int8_t kCptcLut64[64] = {
    -124, -118, -112, -107, -101, -96, -90, -85,
     -80,  -75,  -70,  -65,  -60,  -56,  -51,  -47,
     -43,  -39,  -35,  -31,  -27,  -24,  -21,  -17,
     -14,  -12,   -9,   -7,   -5,   -3,   -1,    0,
       0,    1,    3,    5,    7,    9,   12,   14,
      17,   21,   24,   27,   31,   35,   39,   43,
      47,   51,   56,   60,   65,   70,   75,   80,
      85,   90,   96,  101,  107,  112,  118,  124
};

static float cptc_ue8m0(uint8_t u) {
    if (u == 0u) return ldexpf(1.0f, -127);
    if (u >= 255u) return 0.0f;
    uint32_t bits = ((uint32_t)u) << 23;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint32_t cptc_load32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t cptc_load24(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}

static uint32_t cptc_parity4(uint32_t v) {
    v ^= v >> 2;
    v ^= v >> 1;
    return v & 1u;
}

static float cptc_trellis_dot(
    int row, int hidden, int wide,
    const uint8_t* row_payload, const float* x_row
) {
    const int tiles = hidden / 16;
    float acc = 0.0f;
    for (int tile = 0; tile < tiles; ++tile) {
        const uint8_t* wp = row_payload + (uint32_t)tile * (wide ? 4u : 3u);
        const uint32_t word = wide ? cptc_load32(wp) : cptc_load24(wp);
        uint32_t s = ((uint32_t)row * 13u + (uint32_t)tile * 7u + 3u) & 15u;
        const float* xv = x_row + (uint32_t)tile * 16u;
        for (int j = 0; j < 16; ++j) {
            const int pair = j >> 1;
            uint32_t b;
            if (wide || (j & 1) == 0) {
                const uint32_t off = wide ? (uint32_t)j * 2u : (uint32_t)pair * 3u;
                b = (word >> off) & 3u;
            } else {
                b = (word >> ((uint32_t)pair * 3u + 2u)) & 1u;
            }
            const uint32_t u = (s * 45u) & 63u;   /* IMUL 1: state permutation */
            const uint32_t v = (b * 53u) & 63u;   /* IMUL 2: branch spread     */
            acc = fmaf((float)kCptcLut64[(u ^ v) & 63u], xv[j], acc);
            s = ((u >> 2) ^ (v << 1)) & 15u;
        }
    }
    return acc;
}

static float bw16_block_dot(
    const uint8_t* blk_payload, const float* x_blk
) {
    const uint32_t word = cptc_load32(blk_payload);
    const uint32_t m = blk_payload[4] & 31u;
    float acc = 0.0f;
    for (int j = 0; j < 16; ++j) {
        const uint32_t q = (word >> (2u * (uint32_t)j)) & 3u;
        const uint32_t t = cptc_parity4(m & (uint32_t)j) ^ ((m >> 4) & 1u);
        const float n = (float)((q << 1) | t) - 3.5f;
        acc = fmaf(n, x_blk[j], acc);
    }
    return acc;
}

void cptc_bw16_gemv_run(
    int num_tokens,
    int hidden,
    int rows,
    int mode,
    const float* x,
    const uint8_t* payload,
    const uint8_t* scales,
    float* out
) {
    const uint32_t p_stride = (uint32_t)hidden * 5u / 16u;  /* union-sized row stride */
    const uint32_t s_per_row = (uint32_t)hidden / 16u;

    for (int t = 0; t < num_tokens; ++t) {
        const float* x_row = x + (size_t)t * (size_t)hidden;
        for (int r = 0; r < rows; ++r) {
            float acc;
            float post;
            if (mode == 2) {
                const uint8_t* rp = payload + (uint32_t)r * p_stride;
                acc = 0.0f;
                for (int blk = 0; blk < hidden / 16; ++blk) {
                    acc = fmaf(cptc_ue8m0(scales[(uint32_t)r * s_per_row + (uint32_t)blk]) * 0.25f,
                               bw16_block_dot(rp + (uint32_t)blk * 5u, x_row + (size_t)blk * 16u),
                               acc);
                }
                out[(size_t)t * (size_t)rows + (size_t)r] = acc;
                continue;
            }
            post = cptc_ue8m0(scales[r]) * (1.0f / 128.0f);
            acc = cptc_trellis_dot(r, hidden, mode == 0 ? 1 : 0,
                                   payload + (uint32_t)r * (uint32_t)hidden * (mode == 0 ? 1u : 3u) / (mode == 0 ? 4u : 16u),
                                   x_row);
            out[(size_t)t * (size_t)rows + (size_t)r] = acc * post;
        }
    }
}
