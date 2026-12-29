/* SPDX-License-Identifier: Apache-2.0
 * C99 oracle for quantization/kv8_affine: group-64 8.5-bit affine KV8 cache
 * quantize/dequantize roundtrip. Each 64-value group stores 64 uint8 codes plus
 * one half2(lo, scale) metadata word (4 bytes) => 68 B / 64 values = 8.5 bpw.
 * The stored lo/scale are rounded to IEEE half RNE exactly as the CUDA pack path,
 * and codes use round-to-nearest-even clamp to [0, 255]. Both modes produce the
 * same dequantized values: mode 0 scalar I2F, mode 1 CUDA zero-I2F magic.
 * Provenance: independent implementation; KV8/affine metadata lineage is MIT
 * ROCm/plasm. */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define KV8_GROUP_SIZE 64

static uint16_t f32_to_f16_rne(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    const int e = (int)exp - 112;
    if (exp == 0u) {
        return sign;
    }
    if (e >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        const uint32_t sig = mant | 0x800000u;
        const int shift = 14 - e;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = sig & mask;
        uint32_t q = sig >> shift;
        if (rem > round_bit || (rem == round_bit && (q & 1u))) {
            q += 1u;
        }
        if (q >= 0x400u) {
            return (uint16_t)(sign | 0x0400u);
        }
        return (uint16_t)(sign | q);
    }
    uint32_t q = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q += 1u;
        if (q == 0x400u) {
            q = 0u;
            if (e + 1 >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
            return (uint16_t)(sign | ((uint16_t)(e + 1) << 10));
        }
    }
    return (uint16_t)(sign | ((uint16_t)e << 10) | (uint16_t)q);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x3FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                e -= 1;
            }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

void kv8_affine_run(int rows, int head_dim, int mode, const float* k_src, float* out) {
    (void)mode;
    if (rows < 1 || head_dim < KV8_GROUP_SIZE || (head_dim & 63) != 0 || !k_src || !out) {
        return;
    }
    const int groups = head_dim / KV8_GROUP_SIZE;
    for (int r = 0; r < rows; ++r) {
        const size_t row = (size_t)r * (size_t)head_dim;
        for (int g = 0; g < groups; ++g) {
            const size_t base = row + (size_t)g * KV8_GROUP_SIZE;
            const float* gp = k_src + base;
            float lo = gp[0];
            float hi = gp[0];
            for (int i = 1; i < KV8_GROUP_SIZE; ++i) {
                if (gp[i] < lo) lo = gp[i];
                if (gp[i] > hi) hi = gp[i];
            }
            const float span = hi - lo;
            const float scale = (span > 0.0f) ? (span / 255.0f) : 0.0f;
            const float inv_scale = (span > 0.0f) ? (255.0f / span) : 0.0f;
            const float lo_q = f16_to_f32(f32_to_f16_rne(lo));
            const float scale_q = f16_to_f32(f32_to_f16_rne(scale));
            const float inv_q = (scale_q > 0.0f) ? (1.0f / scale_q) : inv_scale;
            float* op = out + base;
            for (int i = 0; i < KV8_GROUP_SIZE; ++i) {
                float t = (gp[i] - lo_q) * inv_q;
                if (t < 0.0f) t = 0.0f;
                if (t > 255.0f) t = 255.0f;
                const int q = (int)rintf(t);
                op[i] = (float)q * scale_q + lo_q;
            }
        }
    }
}
