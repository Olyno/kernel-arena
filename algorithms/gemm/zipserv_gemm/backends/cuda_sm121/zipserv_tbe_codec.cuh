// SPDX-License-Identifier: Apache-2.0
// Shared ZipServ TCA-TBE v2 header parser and branch-free register decoder.
#ifndef ZIPSERV_TBE_CODEC_CUH
#define ZIPSERV_TBE_CODEC_CUH

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kZsHdrBytes = 64u;
constexpr uint32_t kZsVersion = 2u;
constexpr uint32_t kZsTile8x8 = 1u;
constexpr uint32_t kZsTile16x64 = 2u;
constexpr uint32_t kZsDtypeBf16 = 0u;
constexpr uint32_t kZsDtypeE4m3 = 1u;
constexpr uint32_t kZsDtypeE5m2 = 2u;
constexpr int kZsMaxM = 64;

struct ZsHeader {
    uint32_t rows;
    uint32_t cols;
    uint32_t tile_kind;
    uint32_t dtype;
    uint32_t code_width;
    uint32_t tile_rows;
    uint32_t tile_cols;
    uint32_t num_tiles;
    uint32_t wpt;
    uint32_t escape_count;
    uint32_t cb_lo;
    uint32_t cb_hi;
    size_t bm0_off;
    size_t bm1_off;
    size_t bm2_off;
    size_t sm_off;
    size_t offs_off;
    size_t esc_off;
};

__host__ __device__ __forceinline__ uint32_t zs_u32_le(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0])
        | (static_cast<uint32_t>(ptr[1]) << 8u)
        | (static_cast<uint32_t>(ptr[2]) << 16u)
        | (static_cast<uint32_t>(ptr[3]) << 24u);
}

__host__ __device__ __forceinline__ uint64_t zs_u64_le(const uint8_t* ptr) {
    return static_cast<uint64_t>(zs_u32_le(ptr))
        | (static_cast<uint64_t>(zs_u32_le(ptr + 4)) << 32u);
}

__host__ __device__ __forceinline__ size_t zs_sm_bpw(const uint32_t dtype) {
    if (dtype == kZsDtypeBf16) return 64u;
    if (dtype == kZsDtypeE4m3) return 32u;
    return 24u;
}

__host__ __device__ __forceinline__ size_t zs_esc_bytes(const uint32_t dtype, const uint32_t count) {
    return (dtype == kZsDtypeE4m3) ? ((static_cast<size_t>(count) + 1u) >> 1u) : static_cast<size_t>(count);
}

__host__ inline bool zs_parse_host_header(
    const uint8_t* host_hdr,
    const int exp_n,
    const int exp_k,
    ZsHeader* out
) {
    if (host_hdr == nullptr || out == nullptr || exp_n <= 0 || exp_k <= 0) return false;
    if (host_hdr[0] != 'Z' || host_hdr[1] != 'T' || host_hdr[2] != 'B' || host_hdr[3] != 'E') {
        return false;
    }

    const uint32_t version = host_hdr[4];
    const uint32_t tile_kind = host_hdr[5];
    const uint32_t dtype = host_hdr[6];
    const uint32_t code_width = host_hdr[7];
    const uint32_t rows = zs_u32_le(host_hdr + 0x10);
    const uint32_t cols = zs_u32_le(host_hdr + 0x14);
    const uint32_t tile_rows = zs_u32_le(host_hdr + 0x18);
    const uint32_t tile_cols = zs_u32_le(host_hdr + 0x1C);
    const uint32_t num_tiles = zs_u32_le(host_hdr + 0x20);
    const uint32_t wpt = zs_u32_le(host_hdr + 0x24);
    const uint32_t esc_count = zs_u32_le(host_hdr + 0x28);
    const uint32_t total_bytes = zs_u32_le(host_hdr + 0x2C);
    const uint64_t padded_elems = zs_u64_le(host_hdr + 0x30);
    const uint32_t num_cb = host_hdr[0x38];
    const uint32_t max_cb = (code_width == 2u) ? 3u : 7u;

    if (
        version != kZsVersion
        || dtype > kZsDtypeE5m2
        || (code_width != 2u && code_width != 3u)
        || num_cb > max_cb
        || (tile_kind != kZsTile8x8 && tile_kind != kZsTile16x64)
    ) {
        return false;
    }

    for (uint32_t i = 0x39u; i < 0x40u; ++i) {
        if (host_hdr[i] != 0u) return false;
    }

    const uint32_t th = (tile_kind == kZsTile8x8) ? 8u : 16u;
    const uint32_t tw = (tile_kind == kZsTile8x8) ? 8u : 64u;
    const uint32_t exp_wpt = (tile_kind == kZsTile8x8) ? 1u : 16u;
    const uint32_t exp_tr = (rows - 1u) / th + 1u;
    const uint32_t exp_tc = (cols - 1u) / tw + 1u;

    if (
        rows != static_cast<uint32_t>(exp_n)
        || cols != static_cast<uint32_t>(exp_k)
        || wpt != exp_wpt
        || tile_rows != exp_tr
        || tile_cols != exp_tc
        || static_cast<uint64_t>(tile_rows) * tile_cols != num_tiles
    ) {
        return false;
    }

    const uint64_t total_words = static_cast<uint64_t>(num_tiles) * wpt;
    if (padded_elems != total_words * 64ULL) return false;

    const size_t bm_bytes = static_cast<size_t>(total_words) * 8u;
    const size_t sm_bytes = static_cast<size_t>(total_words) * zs_sm_bpw(dtype);
    const size_t offs_bytes = (static_cast<size_t>(num_tiles) + 1u) * 4u;
    const size_t esc_bytes = zs_esc_bytes(dtype, esc_count);
    const size_t expected = static_cast<size_t>(kZsHdrBytes) + bm_bytes * code_width
        + sm_bytes + offs_bytes + esc_bytes;

    if (expected != static_cast<size_t>(total_bytes)) return false;

    out->rows = rows;
    out->cols = cols;
    out->tile_kind = tile_kind;
    out->dtype = dtype;
    out->code_width = code_width;
    out->tile_rows = tile_rows;
    out->tile_cols = tile_cols;
    out->num_tiles = num_tiles;
    out->wpt = wpt;
    out->escape_count = esc_count;
    out->cb_lo = zs_u32_le(host_hdr + 0x08);
    out->cb_hi = zs_u32_le(host_hdr + 0x0C);
    out->bm0_off = kZsHdrBytes;
    out->bm1_off = out->bm0_off + bm_bytes;
    out->bm2_off = (code_width == 3u) ? (out->bm1_off + bm_bytes) : out->bm1_off;
    out->sm_off = kZsHdrBytes + bm_bytes * code_width;
    out->offs_off = out->sm_off + sm_bytes;
    out->esc_off = out->offs_off + offs_bytes;
    return true;
}

__device__ __forceinline__ uint32_t zs_popc64(const uint64_t bits) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(bits)));
#else
    return static_cast<uint32_t>(__builtin_popcountll(bits));
#endif
}

__device__ __forceinline__ uint32_t zs_cb_byte(const uint32_t cb_lo, const uint32_t cb_hi, const uint32_t code) {
    const uint32_t lo = (cb_lo >> ((code & 3u) << 3u)) & 0xFFu;
    const uint32_t hi = (cb_hi >> ((code & 3u) << 3u)) & 0xFFu;
    return (code < 4u) ? lo : hi;
}

// Branch-free single-element exponent decode from triple-bitmap (or dual-bitmap with w2 = w0 & w1).
__device__ __forceinline__ uint32_t zs_decode_exp_bf(
    const uint64_t w0,
    const uint64_t w1,
    const uint64_t w2,
    const uint32_t bit,
    const uint32_t cb_lo,
    const uint32_t cb_hi,
    const uint32_t word_esc_base,
    const uint8_t* __restrict__ safe_escapes,
    const uint32_t has_esc,
    const uint32_t dtype
) {
    const uint64_t prefix = (1ULL << bit) - 1ULL;
    const uint32_t b0 = static_cast<uint32_t>((w0 >> bit) & 1ULL);
    const uint32_t b1 = static_cast<uint32_t>((w1 >> bit) & 1ULL);
    const uint32_t b2 = static_cast<uint32_t>((w2 >> bit) & 1ULL);
    const uint32_t code = b0 | (b1 << 1u) | (b2 << 2u);
    const uint32_t is_esc = (b0 & b1 & b2) & has_esc;
    const uint32_t esc_mask = 0u - is_esc;
    const uint32_t rank = zs_popc64((w0 & w1 & w2) & prefix);
    const uint32_t esc_idx = (word_esc_base + rank) & esc_mask;
    const uint32_t cb_exp = zs_cb_byte(cb_lo, cb_hi, code);
    uint32_t raw_esc = 0u;

    if (has_esc != 0u) {
        const uint8_t byte_val = __ldg(safe_escapes + ((dtype == kZsDtypeE4m3) ? (esc_idx >> 1u) : esc_idx));
        raw_esc = (dtype == kZsDtypeE4m3)
            ? ((static_cast<uint32_t>(byte_val) >> ((esc_idx & 1u) << 2u)) & 0x0Fu)
            : static_cast<uint32_t>(byte_val);
    }

    return (cb_exp & ~esc_mask) | (raw_esc & esc_mask);
}

__device__ __forceinline__ uint32_t zs_pack_bf16x2_lop3(
    const uint32_t sm0,
    const uint32_t exp0,
    const uint32_t sm1,
    const uint32_t exp1
) {
    const uint32_t sm_packed = ((sm0 & 0x80u) << 8u)
        | (sm0 & 0x7Fu)
        | ((sm1 & 0x80u) << 24u)
        | ((sm1 & 0x7Fu) << 16u);
    const uint32_t exp_shifted = (exp0 << 7u) | (exp1 << 23u);
    const uint32_t mask = 0x807F807Fu;
    uint32_t out = 0u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(sm_packed), "r"(mask), "r"(exp_shifted));
#else
    out = (sm_packed & mask) | exp_shifted;
#endif
    return out;
}

__device__ __forceinline__ float zs_bits_to_f32(const uint32_t sm_byte, const uint32_t exp_val) {
    const uint32_t bf16 = ((sm_byte & 0x80u) << 8u) | (exp_val << 7u) | (sm_byte & 0x7Fu);
    const uint32_t f32_bits = ((bf16 & 0x7F80u) == 0x7F80u) ? 0u : (bf16 << 16u);
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ float zs_e4m3_to_f32(const uint32_t sm4, const uint32_t exp_val) {
    const float sign = (sm4 & 0x08u) ? -1.0f : 1.0f;
    const uint32_t mant = sm4 & 0x07u;
    if (exp_val == 15u && mant == 7u) return 0.0f;
    if (exp_val == 0u) return sign * ldexpf(static_cast<float>(mant), -9);
    return sign * ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp_val) - 7);
}

__device__ __forceinline__ float zs_e5m2_to_f32(const uint32_t sm3, const uint32_t exp_val) {
    const float sign = (sm3 & 0x04u) ? -1.0f : 1.0f;
    const uint32_t mant = sm3 & 0x03u;
    if (exp_val == 31u) return 0.0f;
    if (exp_val == 0u) return sign * ldexpf(static_cast<float>(mant), -16);
    return sign * ldexpf(1.0f + static_cast<float>(mant) * 0.25f, static_cast<int>(exp_val) - 15);
}

__device__ __forceinline__ uint32_t zs_warp_scan16_excl(const uint32_t self_cnt, const uint32_t lane16) {
    uint32_t incl = self_cnt;
    const uint32_t s1 = __shfl_up_sync(0xFFFFFFFFu, incl, 1u);
    incl += (lane16 >= 1u) ? s1 : 0u;
    const uint32_t s2 = __shfl_up_sync(0xFFFFFFFFu, incl, 2u);
    incl += (lane16 >= 2u) ? s2 : 0u;
    const uint32_t s4 = __shfl_up_sync(0xFFFFFFFFu, incl, 4u);
    incl += (lane16 >= 4u) ? s4 : 0u;
    const uint32_t s8 = __shfl_up_sync(0xFFFFFFFFu, incl, 8u);
    incl += (lane16 >= 8u) ? s8 : 0u;
    return incl - self_cnt;
}

__device__ __forceinline__ void zs_load_word_bm(
    const uint64_t* __restrict__ bm0,
    const uint64_t* __restrict__ bm1,
    const uint64_t* __restrict__ bm2,
    const size_t word_idx,
    const uint32_t code_width,
    uint64_t& w0,
    uint64_t& w1,
    uint64_t& w2
) {
    w0 = __ldg(bm0 + word_idx);
    w1 = __ldg(bm1 + word_idx);
    w2 = (code_width == 3u) ? __ldg(bm2 + word_idx) : (w0 & w1);
}

__global__ void __launch_bounds__(128) zs_raw_fallback_kernel(
    const int num_m,
    const int num_n,
    const int num_k,
    const float* __restrict__ input_x,
    const uint8_t* __restrict__ blob,
    float* __restrict__ out
) {
    const int col_n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (col_n >= num_n) return;

    const uint8_t* w_row = blob + static_cast<size_t>(col_n) * static_cast<size_t>(num_k) * 2u;

    for (int row_m = 0; row_m < num_m; ++row_m) {
        const float* x_row = input_x + static_cast<size_t>(row_m) * static_cast<size_t>(num_k);
        float acc = 0.0f;

        for (int col_k = 0; col_k < num_k; ++col_k) {
            const uint32_t lo = static_cast<uint32_t>(w_row[col_k * 2]);
            const uint32_t hi = static_cast<uint32_t>(w_row[col_k * 2 + 1]);
            const uint32_t bf16 = lo | (hi << 8u);
            const uint32_t f32_bits = ((bf16 & 0x7F80u) == 0x7F80u) ? 0u : (bf16 << 16u);
            acc += x_row[col_k] * __uint_as_float(f32_bits);
        }

        out[static_cast<size_t>(row_m) * static_cast<size_t>(num_n) + col_n] = acc;
    }
}

}  // namespace

#endif  // ZIPSERV_TBE_CODEC_CUH
