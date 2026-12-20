/* Geometry-generic C99 champion & oracle for quantization/mxs2_scale_pack.
 *
 * Bit-exact UE8M0 scale-stream roundtrip (DS41 MX 2-bit delta scheme).
 * A tile is 8 UE8M0 scale bytes e[0..7]; the packer emits a fixed 10-byte record:
 *   byte 0      base exponent = min(e), or the reserved escape sentinel 0xFF
 *   byte 1      four 2-bit pair deltas: d_j = e[2j] - base, packed d0 | d1<<2 | d2<<4 | d3<<6
 *   bytes 2..9  raw copy of the tile (consulted only on the escape path)
 *
 * A tile is compressible iff its exponent span max-min <= 3, every pair agrees
 * (e[2j] == e[2j+1]), and the base is not 0xFF; compressible tiles are fully
 * described by the 2-byte header (2 bits per scale), the tail stays unread.
 * Anything wider (span > 3), any unequal pair, or base == 0xFF takes the raw
 * escape, which reproduces the tile byte-for-byte. Unpack maps each recovered
 * exponent e to its power-of-two value: e == 0 -> 2^-127, e >= 255 -> 0, else
 * the IEEE-754 bit pattern e << 23 -- identical to the MX UE8M0 convention.
 *
 * Packed records are self-synchronizing at a fixed stride, so pack+unpack run
 * as one fused pass; the oracle defines ground truth for every backend.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MXS2_TILE_SCALES 8
#define MXS2_RECORD_BYTES 10
#define MXS2_ESCAPE_BYTE 0xFFu
#define MXS2_MAX_SPAN 3u

static float mxs2_ue8m0(uint8_t u) {
    if (u == 0u) return ldexpf(1.0f, -127);
    if (u >= 255u) return 0.0f;
    uint32_t bits = ((uint32_t)u) << 23;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* Pack one 8-scale tile into one 10-byte record at `rec`. Returns 1 when the
 * compressed 2-byte header carries the full tile, 0 when the raw escape was used. */
int mxs2_pack_tile(const uint8_t* scales, uint8_t* rec) {
    uint8_t lo = scales[0];
    uint8_t hi = scales[0];
    for (int i = 1; i < MXS2_TILE_SCALES; ++i) {
        if (scales[i] < lo) lo = scales[i];
        if (scales[i] > hi) hi = scales[i];
    }
    int pairs_equal = 1;
    for (int j = 0; j < 4; ++j) {
        if (scales[2 * j] != scales[2 * j + 1]) pairs_equal = 0;
    }
    rec[2] = scales[0]; rec[3] = scales[1]; rec[4] = scales[2]; rec[5] = scales[3];
    rec[6] = scales[4]; rec[7] = scales[5]; rec[8] = scales[6]; rec[9] = scales[7];

    const uint32_t span = (uint32_t)hi - (uint32_t)lo;
    if (span <= MXS2_MAX_SPAN && pairs_equal && lo != MXS2_ESCAPE_BYTE) {
        uint32_t deltas = 0;
        for (int j = 3; j >= 0; --j) {
            deltas = (deltas << 2) | (((uint32_t)scales[2 * j] - (uint32_t)lo) & 3u);
        }
        rec[0] = lo;
        rec[1] = (uint8_t)deltas;
        return 1;
    }
    rec[0] = MXS2_ESCAPE_BYTE;
    rec[1] = 0u;
    return 0;
}

/* Reconstruct the 8 scale values from one 10-byte record as power-of-two floats. */
void mxs2_unpack_tile(const uint8_t* rec, float* out) {
    if (rec[0] == MXS2_ESCAPE_BYTE) {
        for (int i = 0; i < MXS2_TILE_SCALES; ++i) out[i] = mxs2_ue8m0(rec[2 + i]);
        return;
    }
    for (int j = 0; j < 4; ++j) {
        const uint8_t e = (uint8_t)(rec[0] + ((rec[1] >> (2 * j)) & 3u));
        out[2 * j] = mxs2_ue8m0(e);
        out[2 * j + 1] = out[2 * j];
    }
}

void mxs2_scale_pack_run(int tiles, const uint8_t* scales, float* out) {
    uint8_t rec[MXS2_RECORD_BYTES];
    for (int t = 0; t < tiles; ++t) {
        mxs2_pack_tile(scales + (size_t)t * MXS2_TILE_SCALES, rec);
        mxs2_unpack_tile(rec, out + (size_t)t * MXS2_TILE_SCALES);
    }
}
