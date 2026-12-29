/* SPDX-License-Identifier: Apache-2.0 */
/* C99 CPU oracle for gemm/exl3_trellis_decode.
 *
 * Independent implementation of the EXL3 weight-format mathematics. A weight
 * matrix W[K, N] is stored as [K/16, N/16, 4*k2] int32 words where k2 is the
 * doubled bit width (2, 3, 4, 5, 7 for 1, 1.5, 2, 2.5, 3.5 bits). Each 16x16
 * tile is a circular ring of 128*k2 bits; value p's 16-bit big-endian window
 * ends at ring bit floor((p + 1) * k2 / 2) and slides by k2/2 bits per value,
 * so the 256 windows overlap. Each 16-bit state maps through one arithmetic
 * codebook (3inst, mcg, or mul1) to an fp16 value, and the values are stored
 * in the mma.m16n8k16 B-fragment stream order. Computes y = x @ W in FP32 for
 * any M > 0 and N, K multiples of 16.
 *
 * This file implements the format mathematics only. The format was defined by
 * ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp); no upstream source was copied.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static double half_bits_to_double(uint16_t h)
{
    const int s = (h >> 15) & 1;
    const int e = (h >> 10) & 31;
    const int m = h & 1023;
    double v;
    if (e == 0) {
        v = ldexp((double)m, -24);
    } else if (e == 31) {
        v = m ? (double)NAN : (double)INFINITY;
    } else {
        v = ldexp((double)(1024 + m), e - 25);
    }
    return s ? -v : v;
}

/* Round-to-nearest-even IEEE double -> half bit pattern. */
static uint16_t double_to_half_bits(double d)
{
    uint64_t b = 0u;
    memcpy(&b, &d, sizeof b);
    const uint16_t s = (uint16_t)((b >> 63) << 15);
    const int e = (int)((b >> 52) & 0x7ffu) - 1023;
    const uint64_t m = b & ((1ULL << 52) - 1ULL);
    if (e == 1024) {
        if (m != 0u) {
            return (uint16_t)(s | 0x7e00u | (uint16_t)(m >> 42));
        }
        return (uint16_t)(s | 0x7c00u);
    }
    if (e > 15) {
        return (uint16_t)(s | 0x7c00u);
    }
    const uint64_t sig = (1ULL << 52) | m;
    if (e >= -14) {
        uint64_t q = sig >> 42;
        const uint64_t rem = sig & ((1ULL << 42) - 1ULL);
        const uint64_t tie = 1ULL << 41;
        if (rem > tie || (rem == tie && (q & 1ULL) != 0u)) {
            q += 1u;
        }
        int he = e + 15;
        if (q == (1ULL << 11)) {
            q >>= 1;
            ++he;
        }
        if (he >= 31) {
            return (uint16_t)(s | 0x7c00u);
        }
        return (uint16_t)(s | ((uint16_t)he << 10) | (uint16_t)(q & 0x3ffu));
    }
    if (e < -25) {
        return s;
    }
    const int sh = 28 - e;
    uint64_t q = sig >> sh;
    const uint64_t rem = sig & ((1ULL << sh) - 1ULL);
    const uint64_t tie = 1ULL << (sh - 1);
    if (rem > tie || (rem == tie && (q & 1ULL) != 0u)) {
        ++q;
    }
    if (q >= (1ULL << 10)) {
        return (uint16_t)(s | (1u << 10));
    }
    return (uint16_t)(s | (uint16_t)q);
}

/* Map one 16-bit state through a codebook to the exact FP32 fp16 value. */
static float codebook_value(uint16_t state, int codebook)
{
    if (codebook == 2) {
        const uint32_t x = (uint32_t)state * 0x83DCD12Du;
        const uint32_t sum = (x & 0xffu) + ((x >> 8) & 0xffu)
            + ((x >> 16) & 0xffu) + (x >> 24);
        const double h = half_bits_to_double((uint16_t)(0x6400u + sum));
        const double scale = half_bits_to_double(0x1EEEu);
        const double bias = half_bits_to_double(0xC931u);
        const uint16_t out = double_to_half_bits(h * scale + bias);
        return (float)half_bits_to_double(out);
    }
    uint32_t x = (uint32_t)state
            * (codebook == 1 ? 0xCBAC1FEDu : 89226354u)
        + (codebook == 1 ? 0u : 64248484u);
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const double lo = half_bits_to_double((uint16_t)(x & 0xffffu));
    const double hi = half_bits_to_double((uint16_t)(x >> 16));
    const uint16_t out = double_to_half_bits(lo + hi);
    return (float)half_bits_to_double(out);
}

/* Exclusive ring-bit end of the window of value p - 1 (p is 1-based). */
static uint32_t window_end_bits(int k2, uint32_t p1)
{
    return (p1 * (uint32_t)k2) >> 1;
}

/* Stream position stored at tile row r, column c in mma B-fragment order. */
static int tile_stream_index(int row, int col)
{
    const int lane = ((row >> 1) & 3) | ((col & 7) << 2);
    const int j = (row & 1) | (((row >> 3) & 1) << 1) | (((col >> 3) & 1) << 2);
    return (lane << 3) | j;
}

/* 16-bit big-endian ring window whose last bit is at window_end_bits(k2, p). */
static uint16_t window_state(const int32_t *tile, int k2, int p)
{
    const uint32_t ring_bits = (uint32_t)(k2 * 128);
    const uint32_t words = (uint32_t)(k2 * 4);
    const uint32_t end = window_end_bits(k2, (uint32_t)p + 1u);
    const uint32_t start = (end - 16u + ring_bits) % ring_bits;
    const uint32_t wi = start >> 5;
    const uint32_t off = start & 31u;
    const uint32_t cur = (uint32_t)tile[wi];
    if (off == 0u) {
        return (uint16_t)(cur >> 16);
    }
    const uint32_t nxt = (uint32_t)tile[(wi + 1u) % words];
    return (uint16_t)(((cur << off) | (nxt >> (32u - off))) >> 16);
}

static int args_valid(int M, int N, int K, int k2, int codebook)
{
    if (M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0) {
        return 0;
    }
    if (k2 != 2 && k2 != 3 && k2 != 4 && k2 != 5 && k2 != 7) {
        return 0;
    }
    return codebook >= 0 && codebook <= 2;
}

void exl3_trellis_decode_run(
    int M, int N, int K, int k2, int codebook,
    const int32_t *trellis, const float *x, float *out)
{
    if (!args_valid(M, N, K, k2, codebook)
        || trellis == NULL || x == NULL || out == NULL) {
        return;
    }
    const int kt = K >> 4;
    const int nt = N >> 4;
    const int words = k2 * 4;
    memset(out, 0, (size_t)M * (size_t)N * sizeof(float));
    float tile_w[16][16];
    for (int ki = 0; ki < kt; ++ki) {
        for (int ni = 0; ni < nt; ++ni) {
            const int32_t *tile = trellis
                + ((size_t)ki * (size_t)nt + (size_t)ni) * (size_t)words;
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    const int p = tile_stream_index(r, c);
                    tile_w[r][c] = codebook_value(
                        window_state(tile, k2, p), codebook);
                }
            }
            const int n0 = ni << 4;
            for (int m = 0; m < M; ++m) {
                const float *xr = x + (size_t)m * (size_t)K + (size_t)(ki << 4);
                float *yr = out + (size_t)m * (size_t)N + (size_t)n0;
                for (int r = 0; r < 16; ++r) {
                    const float xv = xr[r];
                    for (int c = 0; c < 16; ++c) {
                        yr[c] = fmaf(xv, tile_w[r][c], yr[c]);
                    }
                }
            }
        }
    }
}
