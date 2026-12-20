/* C99 Champion: C12 lossless 12-bit BF16 codec + packed GEMV reference.
 *
 * C12 splits every BF16 weight of a row into:
 *   eb  (1 B/row)   : max biased exponent of the row (per-row reference byte)
 *   m8  (1 B/elem)  : sign (1 bit) + mantissa (7 bits) of the weight
 *   e4  (1/2 B/elem): 4-bit exponent delta, nibble-packed; low nibble = column 2j,
 *                     high nibble = column 2j+1 of byte j
 * Encoding maps exponent e = eb - d (0 <= d <= 14) to nibble (14 - d). A weight whose
 * exponent delta falls outside [0, 14] escapes to a CSR side table (full BF16 bits) and
 * keeps the never-encoded sentinel nibble 15 in the packed stream.
 * Packed size = 1.5 B/weight + 1 B/row -> -25% DRAM vs raw BF16, and the encode/decode
 * pair (including the CSR table) is 0-ULP bit-exact on every finite BF16 input.
 *
 * Packed fast-path decode rules (used by the arena GEMV, identical on every backend):
 *   nibble 15 (escape)          -> +0.0f (exact value lives in the CSR table)
 *   eb + nibble - 14 in [1,254] -> normal BF16 (m8 sign/mantissa)
 *   <= 0                        -> signed zero (sign from m8, magnitude flushed)
 *   >= 255                      -> exponent saturated to 254 (finite max)
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define C12_SENTINEL 15u
#define C12_EB_BIAS 14u

/* Max biased exponent over a row of BF16 bit patterns; this byte is the row reference eb. */
uint8_t c12_row_eb(const uint16_t* w, int dim)
{
    uint8_t eb = 0u;
    for (int j = 0; j < dim; ++j) {
        const uint8_t e = (uint8_t)((w[j] >> 7) & 0xFFu);
        if (e > eb) eb = e;
    }
    return eb;
}

/* Encodes one BF16 row. esc_col / esc_bits may be NULL only if the caller has proven the
 * row escape-free; capacity is dim (worst case). Returns the number of escaped columns. */
int c12_encode_row(
    const uint16_t* w,
    int dim,
    uint8_t eb,
    uint8_t* m8,
    uint8_t* e4,
    uint32_t* esc_col,
    uint16_t* esc_bits
) {
    int esc = 0;
    for (int j = 0; j < dim; ++j) {
        const uint16_t bits = w[j];
        const uint8_t e = (uint8_t)((bits >> 7) & 0xFFu);
        m8[j] = (uint8_t)(((bits >> 8) & 0x80u) | (bits & 0x7Fu));

        uint8_t nib = C12_SENTINEL;
        const int d = (int)eb - (int)e; /* e > eb is impossible for a correctly chosen eb */
        if (d >= 0 && d <= (int)C12_EB_BIAS) {
            nib = (uint8_t)(C12_EB_BIAS - (unsigned)d);
        } else if (esc_col != NULL && esc_bits != NULL) {
            esc_col[esc] = (uint32_t)j;
            esc_bits[esc] = bits;
            ++esc;
        }

        if ((j & 1) == 0) {
            e4[j >> 1] = nib;
        } else {
            e4[j >> 1] |= (uint8_t)(nib << 4);
        }
    }
    return esc;
}

/* Packed fast-path decode of one (m8, e4, eb) triple to raw BF16 bits (no CSR knowledge).
 * Bitwise identical to the CUDA device helper in backends/cuda_sm121/champion.cu. */
uint16_t c12_decode_bits_packed(uint8_t m8, uint8_t nib, uint8_t eb)
{
    if (nib == C12_SENTINEL) return 0u; /* escaped value lives in the CSR table */
    const uint32_t sign = (uint32_t)(m8 & 0x80u) << 8;
    int be = (int)eb + (int)nib - (int)C12_EB_BIAS;
    if (be <= 0) return (uint16_t)sign;                   /* signed zero, magnitude flushed */
    if (be > 254) be = 254;                              /* saturate to finite max exponent */
    return (uint16_t)(sign | ((uint32_t)be << 7) | (uint32_t)(m8 & 0x7Fu));
}

/* Exact decoder for encoder-produced nibbles (no clamp needed: eb - 14 <= e <= eb <= 255
 * is guaranteed whenever the input eb was the true row max exponent). */
uint16_t c12_decode_bits_full(uint8_t m8, uint8_t nib, uint8_t eb)
{
    if (nib == C12_SENTINEL) return 0u; /* caller overwrites from CSR table */
    const uint32_t be = (uint32_t)((int)eb + (int)nib - (int)C12_EB_BIAS);
    return (uint16_t)(((uint32_t)(m8 & 0x80u) << 8) | (be << 7) | (uint32_t)(m8 & 0x7Fu));
}

static float c12_f32(uint16_t bf16_bits)
{
    const uint32_t b32 = (uint32_t)bf16_bits << 16;
    float f;
    memcpy(&f, &b32, sizeof(f));
    return f;
}

/* Lossless row decode: packed stream then CSR entries overwrite escaped columns.
 * For any encoder-produced (m8, e4, eb, CSR) triple of a finite BF16 row, w_out
 * reproduces the original BF16 bits exactly (0-ULP round-trip). */
void c12_decode_row_full(
    const uint8_t* m8,
    const uint8_t* e4,
    uint8_t eb,
    int dim,
    const uint32_t* esc_col,
    const uint16_t* esc_bits,
    int esc_count,
    uint16_t* w_out
) {
    for (int j = 0; j < dim; j += 2) {
        const uint8_t byte = e4[j >> 1];
        w_out[j] = c12_decode_bits_full(m8[j], (uint8_t)(byte & 0x0Fu), eb);
        if (j + 1 < dim) {
            w_out[j + 1] = c12_decode_bits_full(m8[j + 1], (uint8_t)(byte >> 4), eb);
        }
    }
    for (int k = 0; k < esc_count; ++k) {
        w_out[esc_col[k]] = esc_bits[k];
    }
}

/* Row decode through the packed fast path (escaped columns become +0.0f). */
void c12_decode_row_packed(
    const uint8_t* m8, const uint8_t* e4, uint8_t eb, int dim, float* w_out
) {
    for (int j = 0; j < dim; j += 2) {
        const uint8_t byte = e4[j >> 1];
        w_out[j] = c12_f32(c12_decode_bits_packed(m8[j], (uint8_t)(byte & 0x0Fu), eb));
        if (j + 1 < dim) {
            w_out[j + 1] = c12_f32(c12_decode_bits_packed(m8[j + 1], (uint8_t)(byte >> 4), eb));
        }
    }
}

/* ABI oracle: y[r] = <decoded_row(r), x> with an FP64 accumulator over the packed
 * fast-path weights. dim is contractually even; a trailing odd column is ignored. */
void c12_bf16_gemv_run(
    int rows,
    int dim,
    const uint8_t* m8,
    const uint8_t* e4,
    const uint8_t* eb,
    const float* x,
    float* out
) {
    const int cols = dim & ~1; /* contract: dim even; guard a malformed odd dim */
    for (int r = 0; r < rows; ++r) {
        const uint8_t* m8_row = m8 + (size_t)r * (size_t)dim;
        const uint8_t* e4_row = e4 + ((size_t)r * (size_t)dim) / 2u;
        const uint8_t ref = eb[r];
        double acc = 0.0;
        for (int j = 0; j < cols; j += 2) {
            const uint8_t byte = e4_row[j >> 1];
            acc += (double)c12_f32(c12_decode_bits_packed(m8_row[j], (uint8_t)(byte & 0x0Fu), ref))
                 * (double)x[j];
            acc += (double)c12_f32(c12_decode_bits_packed(m8_row[j + 1], (uint8_t)(byte >> 4), ref))
                 * (double)x[j + 1];
        }
        out[r] = (float)acc;
    }
}
