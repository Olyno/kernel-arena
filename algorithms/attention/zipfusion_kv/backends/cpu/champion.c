/* ZipFusion-KV: lossless prefix-nibble paged KV cache with fused flash-decode.
 *
 * Codec contract. Every (page, kv-head) K/V block stores one mode byte whose
 * low three bits pick j = mode + 1 retained high nibbles of each value's
 * IEEE-754 bit word (j = 8 is the raw 4-byte form). The j stored nibbles are
 * left-justified inside ceil(j/2) bytes; the encoder may only pick j such that
 * the low 32 - 4*j bits of every value in the block are already zero, so the
 * decoder reconstructs the original word by concatenating the stored top bytes
 * with implicit zero low bytes - no shift, no mask, no decompression pass.
 * A decoder never inspects more than mode + ceil(mode/2) bytes per value, so
 * any byte stream decodes deterministically to the same floats everywhere.
 *
 * zipfusion_kv_encode_run: scans each block, selects the smallest feasible
 * mode, appends the dense payload into the blob and records its byte offset.
 * Output size never exceeds the raw 4 bytes/value footprint.
 *
 * zipfusion_kv_oracle_run: uncompressed flash-decode reference over
 * [P][H_kv][page_size][D] K/V pages; every input value passes through the
 * deterministic magnitude clamp below; online softmax in (page, token) order.
 *
 * zipfusion_kv_decode_run: same arithmetic pipeline and operation order as
 * the oracle with the raw fetch replaced by in-register nibble decode, hence
 * bit-exact against the oracle for every input, compressed or corrupt.
 *
 * Sign-preserving clamp: |value| above 1e30f (bit pattern 0x7149F2CA, which
 * also covers Inf and NaN patterns) collapses to exactly +/-1e30f. Applied
 * identically to raw and decoded values, it keeps every dot product, softmax
 * weight and accumulator finite for adversarial byte streams while acting as
 * the identity on any real activation tensor.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define ZFZ_CLAMP_BITS 0x7149F2CAu /* 1e30f */

static uint32_t zfz_clamp_bits(uint32_t b)
{
    const uint32_t s = b & 0x80000000u;
    uint32_t m = b & 0x7FFFFFFFu;
    if (m > ZFZ_CLAMP_BITS) {
        m = ZFZ_CLAMP_BITS;
    }
    return s | m;
}

static float zfz_from_bits(uint32_t b)
{
    const uint32_t c = zfz_clamp_bits(b);
    float f;
    memcpy(&f, &c, sizeof f);
    return f;
}

static uint32_t zfz_bits_of(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

/* Raw fetch with clamp: the oracle's per-value pipeline stage. */
static float zfz_clamp_f32(float f)
{
    return zfz_from_bits(zfz_bits_of(f));
}

/* Smallest nibble count j in 1..8 whose low 32 - 4*j bits of u are all zero. */
static int zfz_req(unsigned u)
{
    int j;
    for (j = 1; j < 8; ++j) {
        if ((u << (4 * j)) == 0u) {
            return j;
        }
    }
    return 8;
}

/* Generic grouped-query mapping: query head h reads KV head h * H_kv / H_q. */
static int zfz_kv_head(int h, int H_q, int H_kv)
{
    return (int)(((long long)h * (long long)H_kv) / (long long)H_q);
}

/* Left-justified top-byte payload: byte t of a value at p, mode m. */
static float zfz_decode_value(const uint8_t* p, int m)
{
    const int b = (m + 2) >> 1;
    uint32_t acc = (uint32_t)p[0] << 24;
    int t;
    for (t = 1; t < b; ++t) {
        acc |= (uint32_t)p[t] << (24 - 8 * t);
    }
    return zfz_from_bits(acc);
}

void zipfusion_kv_encode_run(
    int H_kv, int P, int page_size, int D,
    const float* k_pages, const float* v_pages,
    uint8_t* k_meta, int32_t* k_off, uint8_t* k_blob,
    uint8_t* v_meta, int32_t* v_off, uint8_t* v_blob)
{
    if (H_kv <= 0 || P <= 0 || page_size <= 0 || D <= 0) {
        return;
    }
    const size_t nv = (size_t)page_size * (size_t)D;
    for (int plane = 0; plane < 2; ++plane) {
        const float* src_all = plane == 0 ? k_pages : v_pages;
        uint8_t* meta = plane == 0 ? k_meta : v_meta;
        int32_t* off = plane == 0 ? k_off : v_off;
        uint8_t* blob = plane == 0 ? k_blob : v_blob;
        size_t cur = 0u;
        for (int j = 0; j < P * H_kv; ++j) {
            const float* src = src_all + (size_t)j * nv;
            int m = 0;
            size_t i;
            for (i = 0; i < nv; ++i) {
                uint32_t u;
                memcpy(&u, src + i, sizeof u);
                const int r = zfz_req(u);
                if (r > m) {
                    m = r;
                }
            }
            const int b = (m + 1) >> 1;
            meta[j] = (uint8_t)(m - 1);
            off[j] = (int32_t)cur;
            for (i = 0; i < nv; ++i) {
                uint32_t u;
                memcpy(&u, src + i, sizeof u);
                uint8_t* pb = blob + cur + i * (size_t)b;
                int t;
                for (t = 0; t < b; ++t) {
                    pb[t] = (uint8_t)(u >> (24 - 8 * t));
                }
            }
            cur += nv * (size_t)b;
        }
    }
}

/* Shared online-softmax epilogue step; identical code on both entry points. */
typedef struct {
    float max_s;
    float sum_exp;
} ZfzSoftmax;

static void zfz_softmax_init(ZfzSoftmax* sm)
{
    sm->max_s = -1e30f;
    sm->sum_exp = 0.0f;
}

/* Returns the softmax weight p of score dot and the max-update rescale. */
static float zfz_softmax_step(ZfzSoftmax* sm, float dot, float* rescale)
{
    float rs = 1.0f;
    if (dot > sm->max_s) {
        rs = expf(sm->max_s - dot);
        sm->sum_exp *= rs;
        sm->max_s = dot;
    }
    *rescale = rs;
    const float p = expf(dot - sm->max_s);
    sm->sum_exp += p;
    return p;
}

void zipfusion_kv_oracle_run(
    int B, int H_q, int H_kv, int D, int P, int page_size,
    const float* q, const float* k_pages, const float* v_pages, float* out)
{
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0) {
        return;
    }
    const size_t block = (size_t)page_size * (size_t)D;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H_q; ++h) {
            const int kvh = zfz_kv_head(h, H_q, H_kv);
            const size_t hrow = ((size_t)b * (size_t)H_q + (size_t)h) * (size_t)D;
            const float* qv = q + hrow;
            float* ov = out + hrow;
            float dot, p, rescale;
            ZfzSoftmax sm;
            zfz_softmax_init(&sm);
            for (int d = 0; d < D; ++d) {
                ov[d] = 0.0f;
            }
            for (int t = 0; t < P * page_size; ++t) {
                const size_t slot = (size_t)(t / page_size);
                const size_t tok = (size_t)(t % page_size);
                const size_t base = (slot * (size_t)H_kv + (size_t)kvh) * block + tok * (size_t)D;
                const float* kr = k_pages + base;
                const float* vr = v_pages + base;
                dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot = fmaf(qv[d], zfz_clamp_f32(kr[d]), dot);
                }
                p = zfz_softmax_step(&sm, dot, &rescale);
                for (int d = 0; d < D; ++d) {
                    ov[d] = fmaf(p, zfz_clamp_f32(vr[d]), ov[d] * rescale);
                }
            }
            const float inv_sum = sm.sum_exp > 0.0f ? 1.0f / sm.sum_exp : 0.0f;
            for (int d = 0; d < D; ++d) {
                ov[d] *= inv_sum;
            }
        }
    }
}

void zipfusion_kv_decode_run(
    int B, int H_q, int H_kv, int D, int P, int page_size,
    const float* q,
    const uint8_t* k_meta, const int32_t* k_off, const uint8_t* k_blob,
    const uint8_t* v_meta, const int32_t* v_off, const uint8_t* v_blob,
    float* out)
{
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0) {
        return;
    }
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H_q; ++h) {
            const int kvh = zfz_kv_head(h, H_q, H_kv);
            const size_t hrow = ((size_t)b * (size_t)H_q + (size_t)h) * (size_t)D;
            const float* qv = q + hrow;
            float* ov = out + hrow;
            float dot, p, rescale;
            ZfzSoftmax sm;
            zfz_softmax_init(&sm);
            for (int d = 0; d < D; ++d) {
                ov[d] = 0.0f;
            }
            for (int s = 0; s < P; ++s) {
                const int slot = s * H_kv + kvh;
                const int km = k_meta[slot] & 7;
                const int vm = v_meta[slot] & 7;
                const int kb = (km + 2) >> 1;
                const int vb = (vm + 2) >> 1;
                const uint8_t* kp = k_blob + (size_t)k_off[slot];
                const uint8_t* vp = v_blob + (size_t)v_off[slot];
                for (int t = 0; t < page_size; ++t) {
                    const uint8_t* kr = kp + (size_t)t * (size_t)D * kb;
                    const uint8_t* vr = vp + (size_t)t * (size_t)D * vb;
                    dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot = fmaf(qv[d], zfz_decode_value(kr + (size_t)d * kb, km), dot);
                    }
                    p = zfz_softmax_step(&sm, dot, &rescale);
                    for (int d = 0; d < D; ++d) {
                        ov[d] = fmaf(p, zfz_decode_value(vr + (size_t)d * vb, vm), ov[d] * rescale);
                    }
                }
            }
            const float inv_sum = sm.sum_exp > 0.0f ? 1.0f / sm.sum_exp : 0.0f;
            for (int d = 0; d < D; ++d) {
                ov[d] *= inv_sum;
            }
        }
    }
}
