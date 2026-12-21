#include <math.h>
#include <stdint.h>
#include <stddef.h>

/* C99 CPU oracle for Scaled Trellis Quantization (STQ) dense decode.
 *
 * Weight rows carry 4-bit trellis symbols packed two per byte (low nibble =
 * even column, high nibble = odd column). The effective lattice index folds
 * each symbol with its predecessor inside the row, q[k] = (s[k] + s[k-1]) & 15
 * with a row-start seed s[-1] = 0 (row invariance: no column crosses a row
 * boundary, so every row decodes independently of the batch size), and decodes
 * q through the signed E2M1 lattice. Gate rows [0, N/2) fold one FP32 scale
 * per 16 columns; up rows [N/2, N) fold one FP32 scale per 64 columns
 * (dual-rate). Per group the raw lattice cross-products accumulate in a local
 * FP32 sum which is folded once into the outer accumulator by the group
 * scale; the fold order is fixed so outputs are bitwise row-invariant.
 */

#define STQ_GATE_GROUP 16
#define STQ_UP_GROUP 64
/* Orthonormal 128-point Walsh-Hadamard block scale, 2^-3.5. */
#define STQ_FWHT128_NORM 0.08838834764831845f

static const float STQ_E2M1_MAG[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

static float stq_lattice(uint8_t q)
{
    const float mag = STQ_E2M1_MAG[q & 0x07u];
    return (q & 0x08u) ? -mag : mag;
}

static uint8_t stq_symbol(const uint8_t *row, int k)
{
    const uint8_t byte = row[k >> 1];
    return (uint8_t)((k & 1) ? (byte >> 4) : (byte & 0x0Fu));
}

/* One trellis-folded dot product against x, dual-rate scales supplied by the
 * caller through group_size. */
static float stq_row_dot(
    const uint8_t *sym_row, const float *scale_row, const float *x_row,
    int K, int group_size)
{
    const int groups = K / group_size;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        float d = 0.0f;
        for (int j = 0; j < group_size; ++j) {
            const int k = g * group_size + j;
            const uint8_t prev = (k == 0) ? 0u : stq_symbol(sym_row, k - 1);
            const uint8_t q = (uint8_t)((stq_symbol(sym_row, k) + prev) & 0x0Fu);
            d = fmaf(stq_lattice(q), x_row[k], d);
        }
        acc = fmaf(d, scale_row[g], acc);
    }
    return acc;
}

static int stq_shape_ok(int T, int N, int K)
{
    return T > 0 && N > 0 && (N % 256) == 0 && K > 0 && (K % STQ_UP_GROUP) == 0;
}

/* Plain PAIR1 decode: out[T, N] with trellis-folded rows, gate-rate scales on
 * rows [0, N/2) and up-rate scales on rows [N/2, N). */
void stq_trellis_dense_run(
    int T, int N, int K,
    const uint8_t *sym, const float *scales_gate, const float *scales_up,
    const float *x, float *out)
{
    if (!stq_shape_ok(T, N, K)) {
        return;
    }
    const int half = N / 2;
    const int half_k = K / 2;
    for (int m = 0; m < T; ++m) {
        const float *x_row = x + (size_t)m * (size_t)K;
        float *out_row = out + (size_t)m * (size_t)N;
        for (int i = 0; i < half; ++i) {
            out_row[i] = stq_row_dot(
                sym + (size_t)i * (size_t)half_k,
                scales_gate + (size_t)i * (size_t)(K / STQ_GATE_GROUP),
                x_row, K, STQ_GATE_GROUP);
            out_row[half + i] = stq_row_dot(
                sym + (size_t)(half + i) * (size_t)half_k,
                scales_up + (size_t)i * (size_t)(K / STQ_UP_GROUP),
                x_row, K, STQ_UP_GROUP);
        }
    }
}

/* In-place orthonormal FWHT-128 over one block of 128 values. Each stage
 * visits every butterfly pair exactly once from the bit-clear side. */
static void stq_fwht128(float *h)
{
    for (int o = 1; o < 128; o <<= 1) {
        for (int j = 0; j < 128; ++j) {
            if ((j & o) != 0) {
                continue;
            }
            const float a = h[j];
            const float b = h[j ^ o];
            h[j] = a + b;
            h[j | o] = a - b;
        }
    }
}

/* PAIR1 fused decode: h = silu(gate) * up per column, then an FWHT-128 block
 * transform of h written straight to out[T, N/2]; no intermediate global
 * SwiGLU buffer exists in this contract. */
void stq_trellis_gate_up_fwht_run(
    int T, int N, int K,
    const uint8_t *sym, const float *scales_gate, const float *scales_up,
    const float *x, float *out)
{
    if (!stq_shape_ok(T, N, K)) {
        return;
    }
    const int half = N / 2;
    const int half_k = K / 2;
    for (int m = 0; m < T; ++m) {
        const float *x_row = x + (size_t)m * (size_t)K;
        float *out_row = out + (size_t)m * (size_t)half;
        for (int blk = 0; blk < half; blk += 128) {
            float h[128];
            for (int i = 0; i < 128; ++i) {
                const int c = blk + i;
                const float g = stq_row_dot(
                    sym + (size_t)c * (size_t)half_k,
                    scales_gate + (size_t)c * (size_t)(K / STQ_GATE_GROUP),
                    x_row, K, STQ_GATE_GROUP);
                const float u = stq_row_dot(
                    sym + (size_t)(half + c) * (size_t)half_k,
                    scales_up + (size_t)c * (size_t)(K / STQ_UP_GROUP),
                    x_row, K, STQ_UP_GROUP);
                h[i] = (g / (1.0f + expf(-g))) * u;
            }
            stq_fwht128(h);
            for (int i = 0; i < 128; ++i) {
                out_row[blk + i] = h[i] * STQ_FWHT128_NORM;
            }
        }
    }
}
