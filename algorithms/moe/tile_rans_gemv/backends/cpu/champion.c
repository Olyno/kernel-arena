/*
 * Tile-rANS MoE GEMV — CPU C99 oracle for tile_rans_gemv.
 *
 * out[r] = row_scale[r] * sum_k lut[symbol(r, k)] * x[k], where the weight row is
 * stored as K/128 independent tile blocks of 128B-aligned 32-lane rANS tiles:
 * each tile covers one 128-column segment; lane l owns columns base+{0,32,64,96}+l
 * (decode order j = 0..3) with a 12-bit frequency-precision rANS state (M = 4096,
 * 16 symbols, cdf[0] = 0, cdf[16] = 4096, non-decreasing for valid producers).
 *
 * Tile block layout at word base B (word = uint32), B = tile_offsets[tile] reduced
 * modulo the stream capacity so that every caller-provided offset decodes in bounds:
 *   [B, B+32)      uint32 initial rANS state, one per lane
 *   [B+32, B+96)   uint16 renorm planes: plane j (j = 0..2) entry l is the 16-bit
 *                  chunk lane l pulls after its j-th decoded symbol; plane j = 3
 *                  is reserved padding and never read.
 * Per-symbol inverse step (bitwise-identical on every backend):
 *   slot  = state & 4095
 *   s     = smallest s in [0,16) with slot < cdf[s+1], else 15
 *   state = (uint32)(cdf[s+1]-cdf[s]) * (state >> 12) + (uint32)(slot - cdf[s])
 *   if (state < 2^16 && more symbols remain) state = (state << 16) | renorm[j][lane]
 *
 * The symbol search is a bounded linear scan, so even a corrupt (non-monotonic)
 * CDF decodes to a well-defined finite result instead of reading out of bounds;
 * the arena harness exercises the ABI with randomized tables. Each CDF entry is
 * passed as a 32-bit word (matching the arena ABI) and consumed as uint16.
 */
#include <stdint.h>

#define TILE_WORDS 96u /* 384 B per tile block, 128B-aligned word offsets (mult of 32) */
#define RANS_PRECISION_BITS 12u
#define RANS_SCALE (1u << RANS_PRECISION_BITS)
#define RANS_RENORM_BITS 16u
#define RANS_RENORM_LO (1u << RANS_RENORM_BITS)

/* Symbol for a 12-bit slot: first s with slot < cdf[s+1], clamped to [0,15].
 * For a valid non-decreasing CDF this is the exact rANS symbol lookup. */
static int tile_rans_symbol(const uint32_t *cdf, unsigned slot)
{
    int s = 0;
    while (s < 15 && slot >= (unsigned)(uint16_t)cdf[s + 1]) {
        ++s;
    }
    return s;
}

/* Advance one lane's rANS state by one decoded symbol and renormalize once
 * (pulling a uint16 from plane `plane`) when the state drops below 2^16. */
static uint32_t tile_rans_step(
    const uint32_t *cdf, const uint16_t *renorm_plane, uint32_t state, int lane, unsigned *symbol_out
)
{
    const unsigned slot = state & (RANS_SCALE - 1u);
    const int s = tile_rans_symbol(cdf, slot);
    const uint16_t lo = (uint16_t)cdf[s];
    const uint16_t hi = (uint16_t)cdf[s + 1];
    const uint32_t freq = (uint32_t)((int)hi - (int)lo);
    uint32_t next = freq * (state >> RANS_PRECISION_BITS) + (uint32_t)((int)slot - (int)lo);
    if (next < RANS_RENORM_LO && renorm_plane != 0) {
        next = (next << RANS_RENORM_BITS) | (uint32_t)renorm_plane[lane];
    }
    *symbol_out = (unsigned)s;
    return next;
}

void tile_rans_gemv_run(
    int N,
    int K,
    const float *x,
    const uint32_t *stream_words,
    const uint32_t *tile_offsets,
    const uint32_t *cdf,
    const float *lut,
    const float *row_scale,
    float *out
)
{
    if (N <= 0 || K < 128 || (K & 127) != 0) {
        return;
    }
    const uint32_t tpr = (uint32_t)K >> 7; /* tiles (column segments) per row */
    const uint32_t ntiles = (uint32_t)N * tpr;
    const uint32_t offset_wrap = (ntiles - 1u) * TILE_WORDS + 1u;
    for (int r = 0; r < N; ++r) {
        float total = 0.0f;
        for (uint32_t t = 0; t < tpr; ++t) {
            const uint32_t tile = (uint32_t)r * tpr + t;
            const uint32_t base = tile_offsets[tile] % offset_wrap;
            const uint32_t *states = stream_words + base;
            const uint16_t *renorm = (const uint16_t *)(stream_words + base + 32u);
            const uint32_t col0 = t << 7; /* tile-local column origin */
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t state = states[lane];
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    unsigned symbol = 0;
                    const uint16_t *plane = (j < 3) ? (renorm + ((uint32_t)j << 5)) : (const uint16_t *)0;
                    state = tile_rans_step(cdf, plane, state, lane, &symbol);
                    acc += lut[symbol] * x[col0 + ((uint32_t)j << 5) + (uint32_t)lane];
                }
                total += acc;
            }
        }
        out[r] = total * row_scale[r];
    }
}
