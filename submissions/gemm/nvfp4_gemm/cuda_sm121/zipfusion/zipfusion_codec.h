#ifndef ZIPFUSION_NVFP4_CODEC_H
#define ZIPFUSION_NVFP4_CODEC_H

/* zipfusion_codec.h — Shared C99/C++/CUDA lossless entropy codec definitions
 * for ZipFusion-NVFP4: 10-bit rANS E2M1 nibbles + adaptive delta E4M3 scales
 * with a 128B-aligned container header and 8B per-chunk descriptors. */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZF_MAGIC 0x3450465Au
#define ZF_VERSION 1u
#define ZF_ALIGN 128u
#define ZF_RANS_BITS 10u
#define ZF_RANS_M (1u << ZF_RANS_BITS)
#define ZF_RANS_MASK (ZF_RANS_M - 1u)
#define ZF_RANS_L (1u << 16)
#define ZF_RANS_XMAX_MUL ((ZF_RANS_L >> ZF_RANS_BITS) << 8)
#define ZF_MAX_CHUNK_K 1024u

#define ZF_SC_RAW 0u
#define ZF_SC_DELTA4 1u
#define ZF_SC_DELTA2 2u
#define ZF_SC_CONST 3u

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t rows_n;
    int32_t cols_k;
    int32_t group_size;
    int32_t chunk_k;
    int32_t chunks_per_row;
    int32_t total_chunks;
    uint32_t table_bytes;
    uint32_t payload_bytes;
    float scale2;
    uint16_t nib_freq[16];
    uint16_t nib_cum[16];
    uint8_t reserved[20];
} ZipFusionHeader;

typedef struct {
    uint32_t off;
    uint16_t nib_bytes;
    uint8_t base_scale;
    uint8_t flags; /* bits 0..1: sc_mode, bit 2: nib_bypass */
} ZipFusionChunkDesc;

#ifdef __cplusplus
static_assert(sizeof(ZipFusionHeader) == 128u, "ZipFusionHeader must be 128 bytes");
static_assert(sizeof(ZipFusionChunkDesc) == 8u, "ZipFusionChunkDesc must be 8 bytes");
#endif

static inline size_t zf_align128(size_t bytes) {
    return (bytes + 127u) & ~(size_t)127u;
}

static inline int zf_pick_chunk_k(int cols_k, int group_size) {
    if (cols_k <= 0 || group_size <= 0 || (group_size & 1) != 0 || (cols_k % group_size) != 0) return 0;
    int max_ck = (cols_k < (int)ZF_MAX_CHUNK_K) ? cols_k : (int)ZF_MAX_CHUNK_K;
    for (int ck = (max_ck / group_size) * group_size; ck >= group_size; ck -= group_size) {
        if ((cols_k % ck) == 0 && (ck >> 1) <= 65535) return ck;
    }
    return 0;
}

static inline int zf_validate_header(const ZipFusionHeader *hdr, size_t buf_bytes) {
    if (!hdr || buf_bytes < sizeof(ZipFusionHeader)) return -1;
    if (hdr->magic != ZF_MAGIC || hdr->version != ZF_VERSION) return -1;
    if (hdr->rows_n <= 0 || hdr->cols_k <= 0 || hdr->group_size <= 0) return -1;
    if ((hdr->group_size & 1) != 0 || (hdr->cols_k & 1) != 0) return -1;
    if (hdr->chunk_k <= 0 || hdr->chunks_per_row <= 0 || (hdr->chunk_k & 1) != 0) return -1;
    if ((hdr->chunk_k % hdr->group_size) != 0) return -1;
    if ((int64_t)hdr->chunk_k * (int64_t)hdr->chunks_per_row != (int64_t)hdr->cols_k) return -1;
    if ((int64_t)hdr->rows_n * (int64_t)hdr->chunks_per_row != (int64_t)hdr->total_chunks) return -1;
    if ((size_t)hdr->table_bytes < (size_t)hdr->total_chunks * sizeof(ZipFusionChunkDesc)) return -1;
    if ((size_t)hdr->table_bytes > buf_bytes - sizeof(ZipFusionHeader)) return -1;
    if ((size_t)hdr->payload_bytes > buf_bytes - sizeof(ZipFusionHeader) - (size_t)hdr->table_bytes) return -1;
    uint32_t fsum = 0u;
    for (int s = 0; s < 16; ++s) fsum += (uint32_t)hdr->nib_freq[s];
    if (fsum != ZF_RANS_M) return -1;
    return 0;
}

static inline float zf_e2m1_to_f32(uint32_t nib) {
    static const float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

static inline float zf_e4m3_to_f32(uint8_t code) {
    uint32_t exp = ((uint32_t)code >> 3) & 0x0Fu;
    uint32_t man = (uint32_t)code & 0x07u;
    float sgn = (code & 0x80u) ? -1.0f : 1.0f;
    if (exp == 15u && man == 7u) return 0.0f;
    if (exp == 0u) return sgn * ((float)man * 0.001953125f);
    uint32_t bits = ((exp + 120u) << 23) | (man << 20);
    float mag = 0.0f;
#if defined(__cplusplus)
    __builtin_memcpy(&mag, &bits, sizeof(float));
#else
    union { uint32_t u; float f; } cvt;
    cvt.u = bits;
    mag = cvt.f;
#endif
    return sgn * mag;
}

static inline void zf_build_sym_lut(const uint16_t freq[16], uint8_t lut[ZF_RANS_M]) {
    uint32_t pos = 0u;
    for (uint32_t s = 0u; s < 16u; ++s) {
        for (uint32_t i = 0u; i < (uint32_t)freq[s] && pos < ZF_RANS_M; ++i) {
            lut[pos++] = (uint8_t)s;
        }
    }
    while (pos < ZF_RANS_M) lut[pos++] = 0u;
}

static inline uint32_t zf_rans_read_u32_be(const uint8_t *ptr) {
    return ((uint32_t)ptr[0] << 24) | ((uint32_t)ptr[1] << 16)
        | ((uint32_t)ptr[2] << 8) | (uint32_t)ptr[3];
}

size_t zipfusion_max_encoded_bytes(int N, int K, int group_size);
int zipfusion_encode_nvfp4(
    int N,
    int K,
    int group_size,
    float scale2,
    const uint8_t *w_packed,
    const uint8_t *w_scales,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_bytes
);
int zipfusion_decode_nvfp4(
    const uint8_t *buf,
    size_t buf_bytes,
    uint8_t *w_packed,
    uint8_t *w_scales
);
double zipfusion_effective_bpw(size_t encoded_bytes, int N, int K);
int zipfusion_gemm_ref(
    int M,
    int N,
    int K,
    const float *a,
    const uint8_t *zf_buf,
    size_t zf_bytes,
    float *out
);

#ifdef __cplusplus
}
#endif

#endif  /* ZIPFUSION_NVFP4_CODEC_H */
