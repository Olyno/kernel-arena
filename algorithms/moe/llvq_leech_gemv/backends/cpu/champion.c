#include <math.h>
#include <stdint.h>
#include <stddef.h>

/* C99 reference oracle for the 24D extended-Golay (Leech shell) lattice-VQ GEMV.
 *
 * Bitstream layout: row-major; row r owns (hidden / 24) consecutive 39-bit
 * fields, LSB-first inside each byte. A field decodes as
 *   m1 = f & 0xFFF              -> G24 codeword, sign pattern
 *   m2 = (f >> 12) & 0xFFF      -> G24 codeword, magnitude shell A
 *   m3 = (f >> 24) & 0xFFF      -> G24 codeword, magnitude shell B
 *   h  = (f >> 36) & 0x7        -> shell header: g = h & 1 (D24->Leech half-shift
 *                                  glue bit), S = (h >> 1) + 1 (shell level 1..4)
 * G24 expansion: c(m) = XOR of the twelve fixed basis masks below for the set
 * bits of m. The masks are the cyclic-shift basis of the binary QR(23) code
 * (support = nonzero quadratic residues mod 23), each shift extended with an
 * overall parity bit to length 24; brute force over all 4096 combinations
 * confirms minimum Hamming distance 8 and the extended Golay weight enumerator
 * A0=1, A8=759, A12=2576, A16=759, A24=1. Zero codebook tables involved.
 *
 * Coordinate d of a block decodes to
 *   w[d] = row_scale[r] * (1 - 2*c1_d) * (S * (2*c3_d + c2_d) + g/2)
 * and the output is out[t*num_rows + r] = sum_d w[d] * x[t*hidden + b*24 + d].
 */

#define LLVQ_BLOCK 24

static const uint32_t kG24Basis[12] = {
    0x0085335Eu, 0x008A66BCu, 0x0094CD78u, 0x00A99AF0u,
    0x00D335E0u, 0x00A66BC1u, 0x00CCD782u, 0x0099AF05u,
    0x00B35E0Au, 0x00E6BC14u, 0x00CD7829u, 0x009AF053u
};

static uint32_t g24_expand(uint32_t m) {
    uint32_t c = 0u;
    for (int i = 0; i < 12; ++i) {
        if ((m >> i) & 1u) c ^= kG24Basis[i];
    }
    return c;
}

static uint64_t llvq_read_field39(
    const uint8_t* p, size_t bit_pos, size_t nbytes
) {
    const size_t b = bit_pos >> 3u;
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        const uint64_t byte_v = (b + (size_t)i < nbytes) ? (uint64_t)p[b + (size_t)i] : 0u;
        v |= byte_v << (8u * (uint32_t)i);
    }
    return (v >> (bit_pos & 7u)) & 0x7FFFFFFFFFull;
}

void llvq_leech_gemv_run(
    int num_tokens,
    int num_rows,
    int hidden,
    const float* x,
    const uint8_t* llvq_bits,
    const float* row_scale,
    float* out
) {
    const size_t blocks = (size_t)hidden / (size_t)LLVQ_BLOCK;
    const size_t packed_bytes = (size_t)num_rows * (size_t)hidden * 39u / 192u;

    for (int r = 0; r < num_rows; ++r) {
        const size_t row_field0 = (size_t)r * blocks;
        float* col = out + r;
        for (int t = 0; t < num_tokens; ++t) {
            const float* xr = x + (size_t)t * (size_t)hidden;
            float acc = 0.0f;
            for (size_t b = 0; b < blocks; ++b) {
                const uint64_t f =
                    llvq_read_field39(llvq_bits, (row_field0 + b) * 39u, packed_bytes);
                const uint32_t c1 = g24_expand((uint32_t)(f & 0xFFFu));
                const uint32_t c2 = g24_expand((uint32_t)((f >> 12) & 0xFFFu));
                const uint32_t c3 = g24_expand((uint32_t)((f >> 24) & 0xFFFu));
                const uint32_t h = (uint32_t)(f >> 36) & 0x7u;
                const float glue = (float)(h & 1u) * 0.5f;
                const float s = (float)((h >> 1) + 1u);
                const float* xb = xr + b * LLVQ_BLOCK;
                for (int d = 0; d < LLVQ_BLOCK; ++d) {
                    const uint32_t bit = 1u << (uint32_t)d;
                    const float sign = ((c1 & bit) != 0u) ? -1.0f : 1.0f;
                    const uint32_t u =
                        2u * ((c3 & bit) != 0u) + ((c2 & bit) != 0u);
                    acc = fmaf(sign * (s * (float)u + glue), xb[d], acc);
                }
            }
            col[(size_t)t * (size_t)num_rows] = row_scale[r] * acc;
        }
    }
}
