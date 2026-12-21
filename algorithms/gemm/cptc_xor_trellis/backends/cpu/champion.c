#include <math.h>
#include <stdint.h>
#include <string.h>

/* C99 CPU oracle for rotation-free CPTC XOR-Trellis dense decode.
 *
 * Weight rows carry 2-bit branch labels packed LSB-first, 16 labels per
 * uint32 word (4 bytes per 16-weight tile, K/4 bytes per row). A carry-free
 * XOR-trellis state chain turns each label into a codebook index: with state
 * s in [0,16), row seed s0 = (row*13 + 3) & 15 (row invariance: no chain
 * crosses a row boundary, so every row decodes independently of the batch
 * size), each weight spends exactly two integer multiplies and one lookup --
 * u = (s*45) & 63 (odd multiplier, permutation of Z/64), v = (b*53) & 63
 * (odd multiplier, branch spread), index = u ^ v into the 64-byte shaped
 * int8 codebook, next state s' = ((u>>2) ^ (v<<1)) & 15. XOR/shift only:
 * zero carries, so the trellis needs no activation-side rotation and stays
 * bit-identical under any replay order. Gate rows [0, N/2) fold one FP32
 * scale per 16 weights; up rows [N/2, N) fold one FP32 scale per 64 weights
 * (dual-rate). Per group the raw code cross-products accumulate in a local
 * FP32 sum which is folded once into the outer accumulator by the group
 * scale; the fold order is fixed so outputs are bitwise row-invariant.
 */

#define CXT_GATE_GROUP 16
#define CXT_UP_GROUP 64

/* 64-entry symmetric companded (gamma = 1.5) int8 codebook: 64 bytes exactly. */
static const int8_t CXT_LUT64[64] = {
    -124, -118, -112, -107, -101,  -96,  -90,  -85,
     -80,  -75,  -70,  -65,  -60,  -56,  -51,  -47,
     -43,  -39,  -35,  -31,  -27,  -24,  -21,  -17,
     -14,  -12,   -9,   -7,   -5,   -3,   -1,    0,
       0,    1,    3,    5,    7,    9,   12,   14,
      17,   21,   24,   27,   31,   35,   39,   43,
      47,   51,   56,   60,   65,   70,   75,   80,
      85,   90,   96,  101,  107,  112,  118,  124
};

/* LSB-first 2-bit branch label at position k of one row (word k/16). */
static uint8_t cxt_label(const uint8_t *row, int k)
{
    const uint32_t base = (uint32_t)(k >> 4) << 2;
    const uint32_t w = (uint32_t)row[base] | ((uint32_t)row[base + 1u] << 8)
        | ((uint32_t)row[base + 2u] << 16) | ((uint32_t)row[base + 3u] << 24);
    return (uint8_t)((w >> ((uint32_t)(k & 15) * 2u)) & 3u);
}

/* One XOR-trellis CPTC dot product against x, group rate supplied by the
 * caller through group_size; row_id seeds the carry-free state chain. */
static float cxt_row_dot(
    const uint8_t *sym_row, const float *scale_row, const float *x_row,
    int row_id, int K, int group_size)
{
    const int groups = K / group_size;
    uint32_t s = (uint32_t)((row_id * 13 + 3) & 15);
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        float d = 0.0f;
        for (int j = 0; j < group_size; ++j) {
            const int k = g * group_size + j;
            const uint32_t u = (45u * s) & 63u;
            const uint32_t v = (53u * (uint32_t)cxt_label(sym_row, k)) & 63u;
            d = fmaf((float)CXT_LUT64[u ^ v], x_row[k], d);
            s = ((u >> 2) ^ (v << 1)) & 15u;
        }
        acc = fmaf(d, scale_row[g], acc);
    }
    return acc;
}

static int cxt_shape_ok(int T, int N, int K)
{
    return T > 0 && N > 0 && (N % 256) == 0 && K > 0 && (K % CXT_UP_GROUP) == 0;
}

/* Plain PAIR1 decode: out[T, N] with XOR-trellis CPTC rows, gate-rate scales
 * on rows [0, N/2) and up-rate scales on rows [N/2, N). */
void cptc_xor_trellis_dense_run(
    int T, int N, int K,
    const uint8_t *sym, const float *scales_gate, const float *scales_up,
    const float *x, float *out)
{
    if (!cxt_shape_ok(T, N, K)) {
        return;
    }
    const int half = N / 2;
    const int quarter = K / 4;
    for (int m = 0; m < T; ++m) {
        const float *x_row = x + (size_t)m * (size_t)K;
        float *out_row = out + (size_t)m * (size_t)N;
        for (int i = 0; i < half; ++i) {
            out_row[i] = cxt_row_dot(
                sym + (size_t)i * (size_t)quarter,
                scales_gate + (size_t)i * (size_t)(K / CXT_GATE_GROUP),
                x_row, i, K, CXT_GATE_GROUP);
            out_row[half + i] = cxt_row_dot(
                sym + (size_t)(half + i) * (size_t)quarter,
                scales_up + (size_t)i * (size_t)(K / CXT_UP_GROUP),
                x_row, half + i, K, CXT_UP_GROUP);
        }
    }
}

/* PAIR1 fused decode: out[T, N/2] with h = silu(gate) * up per column and no
 * activation-side transform. The odd-multiplier computed permutation inside
 * the trellis supplies incoherence offline, so this contract runs zero
 * activation-rotation passes at decode time. */
void cptc_xor_trellis_gate_up_run(
    int T, int N, int K,
    const uint8_t *sym, const float *scales_gate, const float *scales_up,
    const float *x, float *out)
{
    if (!cxt_shape_ok(T, N, K)) {
        return;
    }
    const int half = N / 2;
    const int quarter = K / 4;
    for (int m = 0; m < T; ++m) {
        const float *x_row = x + (size_t)m * (size_t)K;
        float *out_row = out + (size_t)m * (size_t)half;
        for (int i = 0; i < half; ++i) {
            const float g = cxt_row_dot(
                sym + (size_t)i * (size_t)quarter,
                scales_gate + (size_t)i * (size_t)(K / CXT_GATE_GROUP),
                x_row, i, K, CXT_GATE_GROUP);
            const float u = cxt_row_dot(
                sym + (size_t)(half + i) * (size_t)quarter,
                scales_up + (size_t)i * (size_t)(K / CXT_UP_GROUP),
                x_row, half + i, K, CXT_UP_GROUP);
            out_row[i] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

/* Greedy CPTC XOR-trellis encoder for one row of K FP32 weights.
 *
 * Group scales are max-abs/124 over each group_size window (124 is the
 * codebook extreme). At each position the chain offers four predictions
 * (one per branch label through the same u/v/index/state rules as the
 * decoder); the label whose prediction is closest to the target wins, ties
 * resolve to the smaller label, and the state advances deterministically.
 * scales receives K/group_size FP32 values, sym receives K/4 LSB-first
 * label bytes; both buffers must be initialized by the caller to zero.
 */
void cptc_xor_trellis_encode_row(
    const float *w, int K, int row_id, int group_size,
    float *scales, uint8_t *sym)
{
    const int groups = K / group_size;
    uint32_t s = (uint32_t)((row_id * 13 + 3) & 15);
    for (int g = 0; g < groups; ++g) {
        float mx = 0.0f;
        for (int j = 0; j < group_size; ++j) {
            const float a = fabsf(w[g * group_size + j]);
            if (!(a <= mx)) {
                mx = a;
            }
        }
        const float scale = mx / 124.0f;
        scales[g] = scale;
        for (int j = 0; j < group_size; ++j) {
            const int k = g * group_size + j;
            const uint32_t u = (45u * s) & 63u;
            uint32_t best = 0u;
            float best_err = fabsf((float)CXT_LUT64[u] * scale - w[k]);
            for (uint32_t b = 1u; b < 4u; ++b) {
                const uint32_t v = (53u * b) & 63u;
                const float err =
                    fabsf((float)CXT_LUT64[u ^ v] * scale - w[k]);
                if (err < best_err) {
                    best_err = err;
                    best = b;
                }
            }
            const uint32_t v = (53u * best) & 63u;
            const uint32_t bit = (uint32_t)(k & 15) * 2u;
            sym[(size_t)((k >> 4) << 2) + (bit >> 3)] |=
                (uint8_t)(best << (bit & 7u));
            s = ((u >> 2) ^ (v << 1)) & 15u;
        }
    }
}
