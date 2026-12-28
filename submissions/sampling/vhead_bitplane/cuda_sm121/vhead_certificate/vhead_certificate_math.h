/* Constants, layout structs, and strictly-upward/downward IEEE-754 helpers
 * for exact interval-certificate argmax over unchanged FP32 LM-head weights.
 *
 * For sequential binary32 dot product s_{d+1} = fl32(s_d + fl32(x_d * w_d)):
 *   With u32 = 2^-24, eta32 = 2^-149, dim * u32 < 0.5, no intermediate overflow:
 *   |fl32_seq(x, w) - exact(x, w)| <= gamma_d(u32) * sum_d |x_d * w_d| + 2 * d * eta32
 *   where gamma_d(u) = (d * u) / (1 - d * u) (rounded upward in binary64).
 */
#ifndef VHEAD_CERTIFICATE_MATH_H
#define VHEAD_CERTIFICATE_MATH_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define VHC_HD __host__ __device__ __forceinline__
#else
#define VHC_HD static inline
#endif

#define VHC_MAGIC 0x56484331u /* "VHC1" */
#define VHC_VERSION 1u
#define VHC_BLOCK_SIZE 64
#define VHC_ALIGN_BYTES 64u
#define VHC_ROW_FLAG_NONFINITE 1u

#define VHC_OK 0
#define VHC_ERR_INVALID 1
#define VHC_ERR_BUFFER_SMALL 2
#define VHC_ERR_STALE_DIGEST 3
#define VHC_ERR_DIM_RANGE 4
#define VHC_ERR_ALIGN 5
#define VHC_ERR_NONFINITE 6
#define VHC_ERR_OVERFLOW_RISK 7

#define VHC_U32 5.9604644775390625e-8     /* 2^-24 */
#define VHC_ETA32 1.401298464324817e-45   /* 2^-149 */
#define VHC_U64 1.1102230246251565e-16    /* 2^-53 */
#define VHC_ETA64 4.9406564584124654e-324 /* 2^-1074 */
#define VHC_F32_MAX_SAFE 1.5e+38          /* conservatively below 0.5 * FLT_MAX */

#define VHC_FNV_OFFSET 14695981039346656037ull
#define VHC_FNV_PRIME 1099511628211ull

typedef struct VhcHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab;
    uint32_t dim;
    uint32_t block_size;
    uint32_t num_blocks;
    uint32_t packed_dim;
    uint32_t flags;
    uint64_t weight_bytes;
    uint64_t weight_digest;
    uint64_t total_bytes;
    uint64_t reserved;
} VhcHeader;

typedef struct VhcRowMeta {
    float row_norm_ub;
    float res_norm_ub;
    float q_norm_ub;
    float w_max_abs_ub;
    uint32_t flags;
    uint32_t pad;
} VhcRowMeta;

typedef struct VhcStats {
    uint64_t total_rows;
    uint64_t survivor_rows;
    uint64_t pruned_rows;
    uint64_t index_bytes;
    uint32_t fail_closed_reason;
    uint32_t used_certificate;
} VhcStats;

VHC_HD uint64_t vhc_f64_to_bits(const double val) {
    uint64_t bits = 0ull;
    memcpy(&bits, &val, sizeof(bits));
    return bits;
}

VHC_HD double vhc_bits_to_f64(const uint64_t bits) {
    double val = 0.0;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

VHC_HD uint32_t vhc_f32_to_bits(const float val) {
    uint32_t bits = 0u;
    memcpy(&bits, &val, sizeof(bits));
    return bits;
}

VHC_HD float vhc_bits_to_f32(const uint32_t bits) {
    float val = 0.0f;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

VHC_HD int vhc_is_finite_f32(const float val) {
    return (vhc_f32_to_bits(val) & 0x7f800000u) != 0x7f800000u;
}

VHC_HD int vhc_is_finite_f64(const double val) {
    return (vhc_f64_to_bits(val) & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

VHC_HD double vhc_next_up_f64(const double val) {
    if (!vhc_is_finite_f64(val)) return val;
    if (val == 0.0) return VHC_ETA64;

    const uint64_t bits = vhc_f64_to_bits(val);
    return vhc_bits_to_f64((val > 0.0) ? (bits + 1ull) : (bits - 1ull));
}

VHC_HD double vhc_next_down_f64(const double val) {
    if (!vhc_is_finite_f64(val)) return val;
    if (val == 0.0) return -VHC_ETA64;

    const uint64_t bits = vhc_f64_to_bits(val);
    return vhc_bits_to_f64((val > 0.0) ? (bits - 1ull) : (bits + 1ull));
}

VHC_HD double vhc_up_add(const double a, const double b) { return vhc_next_up_f64(a + b); }
VHC_HD double vhc_up_sub(const double a, const double b) { return vhc_next_up_f64(a - b); }
VHC_HD double vhc_down_sub(const double a, const double b) { return vhc_next_down_f64(a - b); }
VHC_HD double vhc_up_mul(const double a, const double b) { return vhc_next_up_f64(a * b); }
VHC_HD double vhc_up_div(const double a, const double b) { return vhc_next_up_f64(a / b); }
VHC_HD double vhc_up_sqrt(const double v) { return (v <= 0.0) ? 0.0 : vhc_next_up_f64(sqrt(v)); }

VHC_HD float vhc_f64_to_f32_up(const double val) {
    if (!vhc_is_finite_f64(val)) return vhc_bits_to_f32(0x7f800000u);
    if (val <= 0.0) return 0.0f;

    float cand = (float)val;
    if ((double)cand < val) cand = vhc_bits_to_f32(vhc_f32_to_bits(cand) + 1u);
    return cand;
}

VHC_HD size_t vhc_align_up(const size_t val, const size_t align) { return (val + align - 1u) & ~(align - 1u); }
VHC_HD uint32_t vhc_num_blocks(const int dim) { return (uint32_t)((dim + VHC_BLOCK_SIZE - 1) / VHC_BLOCK_SIZE); }
VHC_HD uint32_t vhc_packed_dim(const int dim) { return (uint32_t)((dim + 1) / 2); }
VHC_HD size_t vhc_meta_offset(void) { return vhc_align_up(sizeof(VhcHeader), VHC_ALIGN_BYTES); }

VHC_HD size_t vhc_scales_offset(const int vocab) {
    return vhc_align_up(vhc_meta_offset() + (size_t)vocab * sizeof(VhcRowMeta), VHC_ALIGN_BYTES);
}

VHC_HD size_t vhc_q_offset(const int vocab, const int dim) {
    return vhc_align_up(vhc_scales_offset(vocab) + (size_t)vocab * vhc_num_blocks(dim) * sizeof(float), VHC_ALIGN_BYTES);
}

VHC_HD size_t vhc_index_bytes(const int vocab, const int dim) {
    if (vocab < 1 || dim < 1) return 0u;

    return vhc_align_up(vhc_q_offset(vocab, dim) + (size_t)vocab * vhc_packed_dim(dim), VHC_ALIGN_BYTES);
}

VHC_HD int vhc_decode_q4(const uint8_t* row_q, const int idx) {
    const uint8_t packed = row_q[idx >> 1];
    return ((idx & 1) ? ((packed >> 4) & 0x0f) : (packed & 0x0f)) - 8;
}

VHC_HD double vhc_gamma_f32_ub(const int dim) {
    const double numer = vhc_up_mul((double)dim, VHC_U32);
    const double denom = vhc_down_sub(1.0, numer);
    return (denom <= 0.5) ? INFINITY : vhc_up_div(numer, denom);
}

VHC_HD double vhc_gamma_f64_ub(const int dim) {
    const double numer = vhc_up_mul((double)(2 * dim + 2), VHC_U64);
    const double denom = vhc_down_sub(1.0, numer);
    return (denom <= 0.5) ? INFINITY : vhc_up_div(numer, denom);
}

VHC_HD uint64_t vhc_fnv1a_update(uint64_t hash, const void* data, const size_t len) {
    const uint8_t* bytes = (const uint8_t*)data;
    for (size_t i = 0; i < len; ++i) {
        hash ^= (uint64_t)bytes[i];
        hash *= VHC_FNV_PRIME;
    }

    return hash;
}

VHC_HD uint64_t vhc_weight_digest(const int vocab, const int dim, const float* lm_head_w) {
    const uint32_t tag[4] = {VHC_MAGIC, VHC_VERSION, (uint32_t)vocab, (uint32_t)dim};
    const size_t weight_bytes = (size_t)vocab * (size_t)dim * sizeof(float);
    uint64_t hash = vhc_fnv1a_update(VHC_FNV_OFFSET, tag, sizeof(tag));
    return vhc_fnv1a_update(hash, lm_head_w, weight_bytes);
}

#endif /* VHEAD_CERTIFICATE_MATH_H */
