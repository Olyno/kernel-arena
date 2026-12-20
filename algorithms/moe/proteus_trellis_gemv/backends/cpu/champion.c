#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* C99 Champion: lookup-free 16-state trellis-coded routed MoE GEMV oracle.
 *
 * Geometry parameters only: hidden / inter / n_experts / top_k / groups / rate2 / variant.
 * The weight bitstream is MSB-first with rate `rate2` in half-bits per weight:
 *   rate2 == 4 -> 2.0 bits/weight, one 2-bit code per weight;
 *   rate2 == 3 -> 1.5 bits/weight, code widths alternate (2, 1, 2, 1, ...).
 * Decoding never consults a codebook: a 4-bit sliding-window shift register
 *   s = ((s << width) | bits) & 15
 * feeds either variant, purely in registers:
 *   variant 0 (MUL-BAL compute code): q = (s * 0x9E3779B9u) >> 24 maps the state to
 *       a normalized signed value v = (q - 127.5) / 128, then the per-group affine
 *       Gaussianizer applies w = mu[g] + sigma[g] * v (group = hidden / groups weights).
 *   variant 1 (XOR-Trellis): an XOR parity-feedback tap s ^= (s >> 2) & 3 decorrelates
 *       the window; the parity fold sets the sign and the low 3 bits set the magnitude,
 *       w = kappa[row] * (sign * ((s & 7) + 0.5) / 8), a curvature-weighted per-channel scale.
 * Output accumulates each routed expert dot product scaled by its routing weight.
 */

static uint32_t stream_bits(const uint8_t* row, uint32_t bit_off, uint32_t width) {
    uint32_t v = 0u;
    for (uint32_t i = 0u; i < width; ++i) {
        const uint32_t o = bit_off + i;
        const uint32_t b = (uint32_t)(row[o >> 3u] >> (7u - (o & 7u))) & 1u;
        v = (v << 1u) | b;
    }
    return v;
}

void proteus_trellis_gemv_run(
    int num_tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    int groups,
    int rate2,
    int variant,
    const float* x,
    const uint8_t* w_bits,
    const float* mu,
    const float* sigma,
    const float* kappa,
    const int32_t* expert_ids,
    const float* expert_wts,
    float* out
) {
    (void)n_experts;
    memset(out, 0, (size_t)num_tokens * (size_t)inter * sizeof(float));

    const uint32_t row_bytes = (uint32_t)((long long)hidden * rate2 / 16);
    const uint32_t gsz = (uint32_t)hidden / (uint32_t)groups;

    for (int t = 0; t < num_tokens; ++t) {
        const float* x_row = x + (size_t)t * (size_t)hidden;
        float* out_row = out + (size_t)t * (size_t)inter;
        for (int slot = 0; slot < top_k; ++slot) {
            const int eid = expert_ids[(size_t)t * (size_t)top_k + (size_t)slot];
            const float wt = expert_wts[(size_t)t * (size_t)top_k + (size_t)slot];
            const uint8_t* bits_base =
                w_bits + ((size_t)eid * (size_t)inter) * row_bytes;
            const float* mu_base = mu + ((size_t)eid * (size_t)inter) * (size_t)groups;
            const float* sig_base = sigma + ((size_t)eid * (size_t)inter) * (size_t)groups;
            const float* kap_base = kappa + (size_t)eid * (size_t)inter;

            for (int r = 0; r < inter; ++r) {
                const uint8_t* row = bits_base + (size_t)r * row_bytes;
                const float* mu_row = mu_base + (size_t)r * (size_t)groups;
                const float* sig_row = sig_base + (size_t)r * (size_t)groups;
                const float kappa_row = kap_base[r];

                uint32_t state = 0u;
                uint32_t bit_off = 0u;
                uint32_t g = 0u;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < (uint32_t)hidden; ++k) {
                    uint32_t width;
                    if (rate2 == 3) {
                        width = (k & 1u) ? 1u : 2u;
                    } else {
                        width = 2u;
                    }
                    const uint32_t bits = stream_bits(row, bit_off, width);
                    bit_off += width;
                    state = ((state << width) | bits) & 15u;

                    float w;
                    if (variant == 0) {
                        const uint32_t q = (state * 0x9E3779B9u) >> 24u;
                        const float v = ((float)q - 127.5f) * (1.0f / 128.0f);
                        w = mu_row[g] + sig_row[g] * v;
                    } else {
                        state ^= (state >> 2u) & 3u;
                        const uint32_t parity =
                            (state ^ (state >> 1u) ^ (state >> 2u) ^ (state >> 3u)) & 1u;
                        const float m = ((float)(state & 7u) + 0.5f) * (1.0f / 8.0f);
                        w = kappa_row * (parity ? -m : m);
                    }
                    acc += w * x_row[k];
                    if ((k % gsz) == (gsz - 1u)) {
                        g += 1u;
                    }
                }
                out_row[r] += wt * acc;
            }
        }
    }
}
