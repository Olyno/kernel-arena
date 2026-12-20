#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static const float E2M1_GEMM_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* C99 Champion: NVFP4 E2M1 group-quantized GEMM C[M,N] = A[M,K] @ B[N,K]^T. */
void nvfp4_gemm_run(
    int M,
    int N,
    int K,
    int group_size,
    const float* a,
    const uint8_t* b_packed,
    const float* b_scales,
    float* out
) {
    const int half_k = K / 2;
    const int groups = K / group_size;

    for (int m = 0; m < M; ++m) {
        const float* a_row = a + m * K;
        float* c_row = out + m * N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* b_row = b_packed + n * half_k;
            const float* s_row = b_scales + n * groups;
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const int k0 = g * group_size;
                float g_acc = 0.0f;
                for (int p = 0; p < group_size / 2; ++p) {
                    const uint8_t byte = b_row[(k0 / 2) + p];
                    const float w0 = E2M1_GEMM_LUT[byte & 0x0Fu];
                    const float w1 = E2M1_GEMM_LUT[(byte >> 4) & 0x0Fu];
                    g_acc += w0 * a_row[k0 + p * 2] + w1 * a_row[k0 + p * 2 + 1];
                }
                acc += g_acc * s_row[g];
            }
            c_row[n] = acc;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Single-pass fused RMSNorm + dynamic NVFP4 activation quantizer.     */
/* Contract: K % 16 == 0.                                              */
/*   x_packed[m][j]: low nibble = even col 2j, high nibble = odd col   */
/*                   2j+1 (E2M1, RTNE ties-to-even).                   */
/*   x_scales[m][g]: F8_E4M3FN block scale for group of 16, RTNE,     */
/*                   clamped to [2^-9, 448].                           */
/*   x_scale2[m] = row_amax / (448*6), clamped >= 1e-12.              */
/* weight == NULL selects weightless RMSNorm; unit_offset != 0 applies */
/* the (1 + w) offset. All internal math is IEEE-754 double so the     */
/* oracle is bit-reproducible from an FP64 reference implementation.   */
/* ------------------------------------------------------------------ */

static double nv4n_e4m3_mag(unsigned c)
{
    if (c < 8u) {
        return (double)c * 0.001953125; /* 2^-9 subnormal step */
    }
    const unsigned eb = c >> 3u;
    const double m = (double)(8u + (c & 7u));
    return (eb >= 10u) ? m * (double)(1u << (eb - 10u))
                       : m / (double)(1u << (10u - eb));
}

static unsigned nv4n_f64_to_e4m3(double v)
{
    unsigned best = 0u;
    double best_d = -1.0;
    for (unsigned c = 0u; c < 127u; ++c) {
        double d = v - nv4n_e4m3_mag(c);
        if (d < 0.0) d = -d;
        if (best_d < 0.0 || d < best_d || (d == best_d && (best & 1u) != 0u)) {
            best_d = d;
            best = c;
        }
    }
    return best;
}

static unsigned nv4n_e2m1_mag(double a)
{
    /* a = |q| clamped to [0, 6]; RTNE onto {0,.5,1,1.5,2,3,4,6}, ties to even code. */
    if (a <= 0.25) return 0u;
    if (a < 0.75) return 1u;
    if (a <= 1.25) return 2u;
    if (a < 1.75) return 3u;
    if (a <= 2.5) return 4u;
    if (a < 3.5) return 5u;
    if (a <= 5.0) return 6u;
    return 7u;
}

static double nv4n_weight(const float* weight, int unit_offset, int i)
{
    if (weight == NULL) return 1.0;
    const double w = (double)weight[i];
    return unit_offset != 0 ? 1.0 + w : w;
}

void rmsnorm_nvfp4_quant_run(
    int M,
    int K,
    float eps,
    int unit_offset,
    const float* x,
    const float* weight,
    uint8_t* x_packed,
    uint8_t* x_scales,
    float* x_scale2
) {
    if (M <= 0 || K <= 0 || (K % 16) != 0) return;
    const int groups = K / 16;
    double* gmax_buf = (double*)malloc((size_t)groups * sizeof(double));
    if (gmax_buf == NULL) return;

    for (int m = 0; m < M; ++m) {
        const float* xr = x + (size_t)m * (size_t)K;
        double ssq = 0.0;
        for (int i = 0; i < K; ++i) {
            const double v = (double)xr[i];
            ssq += v * v;
        }
        const double denom = ssq / (double)K + (double)eps;
        const double inv = (denom > 0.0) ? 1.0 / sqrt(denom) : 0.0;

        double row_amax = 0.0;
        for (int g = 0; g < groups; ++g) {
            double gmax = 0.0;
            for (int p = 0; p < 16; ++p) {
                const int i = (g << 4) + p;
                const double r = (double)xr[i] * inv * nv4n_weight(weight, unit_offset, i);
                const double a = (r < 0.0) ? -r : r;
                if (a > gmax) gmax = a;
            }
            gmax_buf[g] = gmax;
            if (gmax > row_amax) row_amax = gmax;
        }

        double scale2d = row_amax / 2688.0; /* 448 * 6 */
        if (scale2d < 1e-12) scale2d = 1e-12;
        x_scale2[m] = (float)scale2d;

        uint8_t* packed_row = x_packed + (size_t)m * (size_t)(K / 2);
        uint8_t* scales_row = x_scales + (size_t)m * (size_t)groups;
        for (int g = 0; g < groups; ++g) {
            double v = gmax_buf[g] / (6.0 * scale2d);
            if (v < 0.001953125) v = 0.001953125;
            if (v > 448.0) v = 448.0;
            const unsigned s_code = nv4n_f64_to_e4m3(v);
            scales_row[g] = (uint8_t)s_code;
            const double s = nv4n_e4m3_mag(s_code);
            const double u = s * scale2d;
            for (int p = 0; p < 8; ++p) {
                const int i0 = (g << 4) + 2 * p;
                const int i1 = i0 + 1;
                double q0 = ((double)xr[i0] * inv * nv4n_weight(weight, unit_offset, i0)) / u;
                double q1 = ((double)xr[i1] * inv * nv4n_weight(weight, unit_offset, i1)) / u;
                if (q0 < -6.0) q0 = -6.0;
                if (q0 > 6.0) q0 = 6.0;
                if (q1 < -6.0) q1 = -6.0;
                if (q1 > 6.0) q1 = 6.0;
                const double a0 = (q0 < 0.0) ? -q0 : q0;
                const double a1 = (q1 < 0.0) ? -q1 : q1;
                const unsigned nib0 = nv4n_e2m1_mag(a0) | ((q0 < 0.0) ? 8u : 0u);
                const unsigned nib1 = nv4n_e2m1_mag(a1) | ((q1 < 0.0) ? 8u : 0u);
                packed_row[(g << 3) + p] = (uint8_t)(nib0 | (nib1 << 4));
            }
        }
    }
    free(gmax_buf);
}
