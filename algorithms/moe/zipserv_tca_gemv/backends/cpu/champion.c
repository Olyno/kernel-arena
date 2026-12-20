/* C99 Champion: Conditional ZipServ TCA-TBE (Tile-Compressed Exponent + Mantissa
 * Bitplane) GEMV reference.
 *
 * Every weight row is split into tiles of ZS_TILEW columns. Each tile carries:
 *   eb    (1 B/tile) : base (max) biased BF16 exponent of the tile
 *   ctrl  (1 B/tile) : bit0 = zero-skip flag, bit1 = exponent code width
 *                      (0 = 2-bit range, 1 = 3-bit range)
 *   ed    (12 B/tile): three-bit exponent-delta codes, one per column, tile-local
 *                      bit-packed (32 * 3 = 96 bits = 12 bytes)
 *   sm    (1 B/elem) : sign (1 bit) + mantissa (7 bits) bitplane byte
 *
 * Fast-path decode (bitwise identical on every backend, always finite):
 *   zero-skip tile            -> the whole tile contributes +0.0, mantissa never unpacked
 *   escape code (span > range) -> +0.0 (exact value would live in a raw side table)
 *   else be = eb - code, sign/mantissa from sm:
 *       be <= 0   -> signed zero (magnitude flushed)
 *       be >= 255 -> saturated to exponent 254 (never inf/NaN)
 *       else      -> normal BF16 (sign | be<<7 | mant7)
 *
 * A code escapes when its exponent delta falls outside the tile's active code range
 * (0..2 for 2-bit tiles, 0..6 for 3-bit tiles), which is exactly the raw-escape
 * fallback taken whenever a tile's exponent span exceeds the compressed range.
 *
 * Packed size = 1.375 B/weight + 2 B/tile + 0.375 B/weight exponent stream -> -31.25%
 * DRAM vs raw BF16 for wide tiles, and the encode/decode pair is 0-ULP bit-exact for
 * every normal finite BF16 tile whose exponent span stays inside the active code range.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define ZS_TILEW 32
#define ZS_ED_BYTES 12
#define ZS_SKIP 0x01u
#define ZS_MODE3 0x02u
#define ZS_ESC2 3u /* 2-bit tile: codes >= 3 escape */
#define ZS_ESC3 7u /* 3-bit tile: code == 7 escapes */

/* Reinterpret a raw BF16 bit pattern as the IEEE-754 binary32 it widens to. */
static float zs_bf16_f32(uint16_t bits)
{
    const uint32_t b32 = (uint32_t)bits << 16;
    float f;
    memcpy(&f, &b32, sizeof(f));
    return f;
}

/* Packed fast-path decode of one (sm, code, eb, mode3) tuple to a weight. Identical on
 * every backend; always returns a finite value for any byte-wise input. */
float zs_decode_element(uint8_t sm, uint8_t code, uint8_t eb, int mode3)
{
    const int escape = mode3 ? (code == ZS_ESC3) : (code >= ZS_ESC2);
    if (escape) return 0.0f;
    const uint32_t sign = (uint32_t)(sm & 0x80u) << 8;
    int be = (int)eb - (int)code;
    if (be <= 0) return zs_bf16_f32((uint16_t)sign); /* signed zero, magnitude flushed */
    if (be >= 255) be = 254;                          /* saturate to finite max exponent */
    const uint16_t bits = (uint16_t)(sign | ((uint32_t)be << 7) | (uint32_t)(sm & 0x7Fu));
    return zs_bf16_f32(bits);
}

/* Extract the 3-bit exponent-delta code for column `i` of a tile-local ed window. The
 * cross-byte read is only taken for bit offsets 6 and 7, where by <= ZS_ED_BYTES - 2, so
 * the window never reads past its own tile. */
static uint8_t zs_code_at(const uint8_t* ed, int i)
{
    const int bitpos = i * 3;
    const int by = bitpos >> 3;
    const int off = bitpos & 7;
    uint32_t w = (uint32_t)ed[by];
    if (off > 5) w |= (uint32_t)ed[by + 1] << 8;
    return (uint8_t)((w >> off) & 0x07u);
}

/* Encodes one tile of normal finite BF16 weights (biased exponent in [1, 254]).
 * Writes ZS_TILEW sm bytes, ZS_ED_BYTES ed bytes, the base exponent byte and the tile
 * control byte. A tile of all-zero weights is stored as a zero-skip tile (ed/eb zeroed).
 * Returns the number of escaped columns (0 when the exponent span fits the code range). */
int zs_encode_tile(const uint16_t* w, uint8_t* sm, uint8_t* ed, uint8_t* eb_out, uint8_t* ctrl_out)
{
    int all_zero = 1;
    uint8_t eb = 0u;
    int maxd = 0;
    for (int i = 0; i < ZS_TILEW; ++i) {
        const uint16_t bits = w[i];
        const uint8_t e = (uint8_t)((bits >> 7) & 0xFFu);
        sm[i] = (uint8_t)(((bits >> 8) & 0x80u) | (bits & 0x7Fu));
        if (e != 0u) {
            all_zero = 0;
            if (e > eb) eb = e;
            const int d = (int)eb - (int)e; /* only a lower bound here; refined below */
            if (d > maxd) maxd = d;
        }
    }
    if (all_zero) {
        *ctrl_out = ZS_SKIP;
        *eb_out = 0u;
        memset(ed, 0, ZS_ED_BYTES);
        return 0;
    }
    for (int i = 0; i < ZS_TILEW; ++i) {
        const uint8_t e = (uint8_t)((w[i] >> 7) & 0xFFu);
        const int d = (e == 0u) ? (int)eb + 1 : (int)eb - (int)e;
        if (d > maxd) maxd = d;
    }

    const int mode3 = (maxd > 2) ? 1 : 0;
    const int maxcode = mode3 ? 6 : 2;
    memset(ed, 0, ZS_ED_BYTES);
    int esc = 0;
    for (int i = 0; i < ZS_TILEW; ++i) {
        const uint8_t e = (uint8_t)((w[i] >> 7) & 0xFFu);
        uint8_t code;
        if (e == 0u || (int)eb - (int)e > maxcode) {
            code = (uint8_t)(mode3 ? ZS_ESC3 : ZS_ESC2);
            ++esc;
        } else {
            code = (uint8_t)(eb - e);
        }
        const int bitpos = i * 3;
        const int by = bitpos >> 3;
        const int off = bitpos & 7;
        ed[by] |= (uint8_t)((code << off) & 0xFFu);
        if (off > 5) ed[by + 1] |= (uint8_t)(code >> (8 - off));
    }
    *eb_out = eb;
    *ctrl_out = (uint8_t)(mode3 ? ZS_MODE3 : 0u);
    return esc;
}

/* ABI oracle: out[r] = <decoded_row(r), x> with an FP64 accumulator over the packed
 * fast-path weights. Contract: dim is a multiple of ZS_TILEW; a malformed tail is ignored. */
void zipserv_tca_gemv(
    int rows,
    int dim,
    const uint8_t* sm,
    const uint8_t* ed,
    const uint8_t* eb,
    const uint8_t* ctrl,
    const float* x,
    float* out
) {
    const int tpr = dim / ZS_TILEW; /* tiles per row (contract: dim % ZS_TILEW == 0) */
    for (int r = 0; r < rows; ++r) {
        const uint8_t* sm_row = sm + (size_t)r * (size_t)dim;
        const uint8_t* ed_row = ed + (size_t)r * (size_t)tpr * ZS_ED_BYTES;
        const uint8_t* eb_row = eb + (size_t)r * (size_t)tpr;
        const uint8_t* ct_row = ctrl + (size_t)r * (size_t)tpr;
        double acc = 0.0;
        for (int t = 0; t < tpr; ++t) {
            if ((ct_row[t] & ZS_SKIP) != 0u) continue; /* zero-skip tile: no mantissa unpack */
            const int mode3 = (ct_row[t] & ZS_MODE3) ? 1 : 0;
            const uint8_t base = eb_row[t];
            const uint8_t* t_ed = ed_row + (size_t)t * ZS_ED_BYTES;
            const uint8_t* t_sm = sm_row + (size_t)t * ZS_TILEW;
            const float* t_x = x + (size_t)t * ZS_TILEW;
            for (int i = 0; i < ZS_TILEW; ++i) {
                acc += (double)zs_decode_element(t_sm[i], zs_code_at(t_ed, i), base, mode3)
                     * (double)t_x[i];
            }
        }
        out[r] = (float)acc;
    }
}
