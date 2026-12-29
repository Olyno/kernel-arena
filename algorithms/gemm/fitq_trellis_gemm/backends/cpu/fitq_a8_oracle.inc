/* FITQ 2.0 normative block-128 signed-int8 (A8) activation path (FORMAT.md section 4). */

static double fitq_a8_dmul(const double a, const double b) {
    volatile double r = a * b;
    return r;
}

static int fitq_a8_pow2_divisor(const int cols) {
    if (cols <= 0) return 0;
    int block = 1;
    while (block < (1 << 30) && (cols % (block << 1)) == 0) block <<= 1;
    return block;
}

static int fitq_a8_block_valid(const int block_size) {
    return block_size == 0 || (block_size >= 16 && (block_size & (block_size - 1)) == 0);
}

static int fitq_a8_effective_block(const int cols, const int block_size) {
    if (cols <= 0 || !fitq_a8_block_valid(block_size)) return 0;
    if (block_size == 0) return cols;
    const int lpd = fitq_a8_pow2_divisor(cols);
    return (block_size < lpd) ? block_size : lpd;
}

static int fitq_a8_sign_bit(const uint32_t *bits, const int idx) {
    if (bits == NULL) return 0;
    return (int)((bits[idx >> 5] >> (idx & 31)) & 1u);
}

static int fitq_a8_quantize_blocks(
    const int K, const int eff, const float *x_rot,
    int8_t *q_out, float *scale_out, int32_t *block_sum_out
) {
    if (eff <= 0 || (K % eff) != 0) return -1;
    const int nb = K / eff;
    for (int b = 0; b < nb; ++b) {
        const int base = b * eff;
        float amax = 0.0f;
        for (int i = 0; i < eff; ++i) {
            const float a = fabsf(x_rot[base + i]);
            if (a > amax) amax = a;
        }
        if (!(amax > 1e-8f)) amax = 1e-8f;
        const float s_inv = 127.0f / amax;
        int32_t sum = 0;
        for (int i = 0; i < eff; ++i) {
            const float scaled = x_rot[base + i] * s_inv;
            int q = (int)rintf(scaled);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            q_out[base + i] = (int8_t)q;
            sum += q;
        }
        scale_out[b] = amax / 127.0f;
        block_sum_out[b] = sum;
    }
    return 0;
}

int fitq_a8_quantize_row(
    const int K, const int block_size, const float *x_rot,
    int8_t *q_out, float *scale_out, int32_t *block_sum_out
) {
    if (K <= 0 || x_rot == NULL || q_out == NULL || scale_out == NULL || block_sum_out == NULL) return -1;
    const int eff = fitq_a8_effective_block(K, block_size);
    if (eff <= 0) return -1;
    return fitq_a8_quantize_blocks(K, eff, x_rot, q_out, scale_out, block_sum_out);
}

static int fitq_a8_rotate_in_row(
    const int K, const int eff_in, const uint32_t *in_signs,
    const float *x_row, float *x_rot
) {
    if (eff_in < 2) {
        for (int i = 0; i < K; ++i) x_rot[i] = x_row[i];
        return 0;
    }
    const double root = sqrt((double)eff_in);
    double v[FITQ_ROT_MAX_BLOCK];
    for (int base = 0; base < K; base += eff_in) {
        for (int i = 0; i < eff_in; ++i) {
            const int col = base + i;
            double val = (double)x_row[col];
            if (fitq_a8_sign_bit(in_signs, col)) val = -val;
            v[i] = val;
        }
        for (int h = 1; h < eff_in; h <<= 1) {
            for (int p = 0; p < eff_in; p += (h << 1)) {
                for (int j = 0; j < h; ++j) {
                    const double a = v[p + j];
                    const double c = v[p + j + h];
                    v[p + j] = a + c;
                    v[p + j + h] = a - c;
                }
            }
        }
        for (int i = 0; i < eff_in; ++i) {
            x_rot[base + i] = (float)(v[i] / root);
        }
    }
    return 0;
}

static int fitq_a8_rotate_out_row(
    const int N, const int eff_out, const uint32_t *out_signs,
    const float *y_rot, float *out
) {
    if (eff_out < 2) {
        for (int i = 0; i < N; ++i) out[i] = y_rot[i];
        return 0;
    }
    const double root = sqrt((double)eff_out);
    double v[FITQ_ROT_MAX_BLOCK];
    for (int base = 0; base < N; base += eff_out) {
        for (int i = 0; i < eff_out; ++i) v[i] = (double)y_rot[base + i];
        for (int h = 1; h < eff_out; h <<= 1) {
            for (int p = 0; p < eff_out; p += (h << 1)) {
                for (int j = 0; j < h; ++j) {
                    const double a = v[p + j];
                    const double c = v[p + j + h];
                    v[p + j] = a + c;
                    v[p + j + h] = a - c;
                }
            }
        }
        for (int i = 0; i < eff_out; ++i) {
            double val = v[i] / root;
            if (fitq_a8_sign_bit(out_signs, base + i)) val = -val;
            out[base + i] = (float)val;
        }
    }
    return 0;
}

int fitq_trellis_gemm_a8_run(
    const int M, const int N, const int K, const int mode, const float unit,
    const int rot_in, const int rot_out, const int a8_block_size,
    const int32_t *streams, const float *s_row,
    const uint32_t *in_signs, const uint32_t *out_signs,
    const float *x, float *out
) {
    if (
        M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0
        || !fitq_mode_valid(mode)
        || !fitq_block_size_valid(rot_in) || !fitq_block_size_valid(rot_out)
        || !fitq_a8_block_valid(a8_block_size)
        || streams == NULL || s_row == NULL || x == NULL || out == NULL
    ) {
        return -1;
    }
    const int eff_in = fitq_effective_block_size(K, rot_in);
    const int eff_out = fitq_effective_block_size(N, rot_out);
    const int a8_eff = fitq_a8_effective_block(K, a8_block_size);
    if (eff_in < 1 || eff_out < 1 || a8_eff < 1 || (K % a8_eff) != 0 || (a8_eff & 15) != 0) return -1;
    const int nb = K / a8_eff;
    const int kt_per_block = a8_eff / FITQ_TILE_DIM;
    const int n_tiles = N / FITQ_TILE_DIM;
    const int w_tile = fitq_words_per_tile(mode);
    const uint32_t *u_streams = (const uint32_t *)streams;
    const float centre_f = fitq_centre(mode);

    float *x_rot = (float *)malloc((size_t)K * sizeof(float));
    int8_t *x_q = (int8_t *)malloc((size_t)K * sizeof(int8_t));
    float *scales = (float *)malloc((size_t)nb * sizeof(float));
    int32_t *bsum = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
    float *y_rot = (float *)malloc((size_t)N * sizeof(float));
    int32_t *block_dot = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    double *weighted_acc = (double *)malloc((size_t)N * sizeof(double));
    if (!x_rot || !x_q || !scales || !bsum || !y_rot || !block_dot || !weighted_acc) {
        free(x_rot);
        free(x_q);
        free(scales);
        free(bsum);
        free(y_rot);
        free(block_dot);
        free(weighted_acc);
        return -1;
    }

    for (int m = 0; m < M; ++m) {
        const float *x_row = x + (size_t)m * (size_t)K;
        float *out_row = out + (size_t)m * (size_t)N;
        fitq_a8_rotate_in_row(K, eff_in, in_signs, x_row, x_rot);
        if (fitq_a8_quantize_blocks(K, a8_eff, x_rot, x_q, scales, bsum) != 0) {
            free(x_rot);
            free(x_q);
            free(scales);
            free(bsum);
            free(y_rot);
            free(block_dot);
            free(weighted_acc);
            return -1;
        }

        double wsum_a = 0.0;
        for (int b = 0; b < nb; ++b) {
            wsum_a += fitq_a8_dmul((double)bsum[b], (double)scales[b]);
        }
        for (int n = 0; n < N; ++n) weighted_acc[n] = 0.0;
        for (int b = 0; b < nb; ++b) {
            for (int n = 0; n < N; ++n) block_dot[n] = 0;
            const int kt_beg = (b * a8_eff) / FITQ_TILE_DIM;
            const int kt_end = kt_beg + kt_per_block;
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                const int k0 = kt * FITQ_TILE_DIM;
                for (int nt = 0; nt < n_tiles; ++nt) {
                    const size_t tile_off =
                        ((size_t)kt * (size_t)n_tiles + (size_t)nt) * (size_t)w_tile;
                    uint8_t tile_q[256];
                    fitq_trellis_decode_tile_q(mode, u_streams + tile_off, tile_q);
                    const int n0 = nt * FITQ_TILE_DIM;
                    for (int r = 0; r < FITQ_TILE_DIM; ++r) {
                        const uint8_t *q_row = tile_q + r * FITQ_TILE_DIM;
                        int32_t dot = 0;
                        for (int c = 0; c < FITQ_TILE_DIM; ++c) {
                            dot += (int32_t)q_row[c] * (int32_t)x_q[k0 + c];
                        }
                        block_dot[n0 + r] += dot;
                    }
                }
            }
            for (int n = 0; n < N; ++n) {
                weighted_acc[n] += fitq_a8_dmul((double)block_dot[n], (double)scales[b]);
            }
        }

        const double centre = (double)centre_f;
        for (int n = 0; n < N; ++n) {
            const double factor = fitq_a8_dmul((double)s_row[n], (double)unit);
            const double inner = weighted_acc[n] - fitq_a8_dmul(centre, wsum_a);
            y_rot[n] = (float)fitq_a8_dmul(factor, inner);
        }
        fitq_a8_rotate_out_row(N, eff_out, out_signs, y_rot, out_row);
    }

    free(x_rot);
    free(x_q);
    free(scales);
    free(bsum);
    free(y_rot);
    free(block_dot);
    free(weighted_acc);
    return 0;
}
