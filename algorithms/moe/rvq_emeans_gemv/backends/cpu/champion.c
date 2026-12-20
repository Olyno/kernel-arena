#include <stdint.h>
#include <stddef.h>

/* C99 reference oracle for the 8D two-stage residual-VQ decode GEMV.
 *
 * Bitstream layout: row-major; row r owns (hidden / 8) consecutive 13-bit
 * fields, LSB-first inside each byte. Field value f splits as
 *   i1 = (f >> 5) & 0xFF  (stage-1 codebook row, 256 x 8)
 *   i2 = f & 0x1F         (stage-2 residual codebook row, 32 x 8)
 * Dequantized weight of dim d inside a group:
 *   w[d] = (codebook1[i1*8+d] + codebook2[i2*8+d]) * (1/127)
 * Output: out[t*num_rows + r] = row_scale[r] * sum_d w[d] * x[t*hidden + g*8 + d].
 */

#define RVQ_CODEBOOK1_ROWS 256
#define RVQ_CODEBOOK2_ROWS 32
#define RVQ_GROUP 8
#define RVQ_INV_FIXEDPOINT (1.0f / 127.0f)

static uint32_t rvq_read_field13(const uint8_t* p, size_t bit_pos, size_t nbytes) {
    const size_t b = bit_pos >> 3u;
    const uint32_t b0 = (b < nbytes) ? (uint32_t)p[b] : 0u;
    const uint32_t b1 = (b + 1u < nbytes) ? (uint32_t)p[b + 1u] : 0u;
    const uint32_t b2 = (b + 2u < nbytes) ? (uint32_t)p[b + 2u] : 0u;
    const uint32_t v = b0 | (b1 << 8) | (b2 << 16);
    return (v >> (bit_pos & 7u)) & 0x1FFFu;
}

void rvq_emeans_gemv_run(
    int num_tokens,
    int num_rows,
    int hidden,
    const float* x,
    const int8_t* codebook1,
    const int8_t* codebook2,
    const float* row_scale,
    const uint8_t* packed_idx,
    float* out
) {
    const size_t groups = (size_t)hidden / (size_t)RVQ_GROUP;
    const size_t packed_bytes = (size_t)num_rows * (size_t)hidden * 13u / 64u;

    for (int r = 0; r < num_rows; ++r) {
        const size_t row_field0 = (size_t)r * groups;
        float* col = out + r;
        for (int t = 0; t < num_tokens; ++t) {
            const float* xr = x + (size_t)t * (size_t)hidden;
            float acc = 0.0f;
            for (size_t g = 0; g < groups; ++g) {
                const uint32_t f = rvq_read_field13(packed_idx, (row_field0 + g) * 13u, packed_bytes);
                const size_t i1 = (size_t)((f >> 5) & 0xFFu);
                const size_t i2 = (size_t)(f & 0x1Fu);
                const int8_t* g1 = codebook1 + i1 * RVQ_GROUP;
                const int8_t* g2 = codebook2 + i2 * RVQ_GROUP;
                const float* xg = xr + g * RVQ_GROUP;
                acc += ((float)g1[0] + (float)g2[0]) * RVQ_INV_FIXEDPOINT * xg[0];
                acc += ((float)g1[1] + (float)g2[1]) * RVQ_INV_FIXEDPOINT * xg[1];
                acc += ((float)g1[2] + (float)g2[2]) * RVQ_INV_FIXEDPOINT * xg[2];
                acc += ((float)g1[3] + (float)g2[3]) * RVQ_INV_FIXEDPOINT * xg[3];
                acc += ((float)g1[4] + (float)g2[4]) * RVQ_INV_FIXEDPOINT * xg[4];
                acc += ((float)g1[5] + (float)g2[5]) * RVQ_INV_FIXEDPOINT * xg[5];
                acc += ((float)g1[6] + (float)g2[6]) * RVQ_INV_FIXEDPOINT * xg[6];
                acc += ((float)g1[7] + (float)g2[7]) * RVQ_INV_FIXEDPOINT * xg[7];
            }
            col[(size_t)t * (size_t)num_rows] = row_scale[r] * acc;
        }
    }
}
