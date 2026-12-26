// SPDX-License-Identifier: Apache-2.0
// SM121a ZipServ TCA-TBE challenger: direct register-to-MMA m16n8k16 BF16 Tensor Core GEMM
// with warp-shuffle escape prefix scan and lop3.b32(0xEA) BF16x2 pack (0 sW SMEM).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr uint32_t kHdrBytes = 64u;
constexpr uint32_t kVersion = 2u;
constexpr uint32_t kTile8x8 = 1u;
constexpr uint32_t kTile16x64 = 2u;
constexpr uint32_t kDtypeBf16 = 0u;
constexpr uint32_t kDtypeE4m3 = 1u;
constexpr uint32_t kDtypeE5m2 = 2u;
constexpr int kMaxM = 64;

struct MmaZsHeader {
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

__host__ __device__ __forceinline__ uint32_t mma_zs_u32(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8u)
        | (static_cast<uint32_t>(ptr[2]) << 16u) | (static_cast<uint32_t>(ptr[3]) << 24u);
}

__host__ __device__ __forceinline__ uint64_t mma_zs_u64(const uint8_t* ptr) {
    return static_cast<uint64_t>(mma_zs_u32(ptr)) | (static_cast<uint64_t>(mma_zs_u32(ptr + 4)) << 32u);
}

__host__ __device__ __forceinline__ size_t mma_zs_sm_bpw(const uint32_t dtype) {
    if (dtype == kDtypeBf16) return 64u;
    return (dtype == kDtypeE4m3) ? 32u : 24u;
}

__host__ inline bool mma_zs_parse_host(const uint8_t* h, const int exp_n, const int exp_k, MmaZsHeader* out) {
    if (h == nullptr || out == nullptr || exp_n <= 0 || exp_k <= 0) return false;
    if (h[0] != 'Z' || h[1] != 'T' || h[2] != 'B' || h[3] != 'E') return false;
    const uint32_t ver = h[4];
    const uint32_t tk = h[5];
    const uint32_t dt = h[6];
    const uint32_t cw = h[7];
    const uint32_t rows = mma_zs_u32(h + 0x10);
    const uint32_t cols = mma_zs_u32(h + 0x14);
    const uint32_t tr = mma_zs_u32(h + 0x18);
    const uint32_t tc = mma_zs_u32(h + 0x1C);
    const uint32_t nt = mma_zs_u32(h + 0x20);
    const uint32_t wpt = mma_zs_u32(h + 0x24);
    const uint32_t esc = mma_zs_u32(h + 0x28);
    const uint32_t total = mma_zs_u32(h + 0x2C);
    const uint64_t pad = mma_zs_u64(h + 0x30);
    const uint32_t num_cb = h[0x38];
    const uint32_t max_cb = (cw == 2u) ? 3u : 7u;
    const uint32_t th = (tk == kTile8x8) ? 8u : 16u;
    const uint32_t tw = (tk == kTile8x8) ? 8u : 64u;
    const uint32_t exp_wpt = (tk == kTile8x8) ? 1u : 16u;

    if (
        ver != kVersion || dt > kDtypeE5m2 || (cw != 2u && cw != 3u)
        || num_cb > max_cb || (tk != kTile8x8 && tk != kTile16x64)
    ) {
        return false;
    }
    for (uint32_t i = 0x39u; i < 0x40u; ++i) if (h[i] != 0u) return false;
    if (rows != static_cast<uint32_t>(exp_n) || cols != static_cast<uint32_t>(exp_k) || wpt != exp_wpt) {
        return false;
    }
    if (tr != (rows - 1u) / th + 1u || tc != (cols - 1u) / tw + 1u || static_cast<uint64_t>(tr) * tc != nt) {
        return false;
    }
    const uint64_t words = static_cast<uint64_t>(nt) * wpt;
    if (pad != words * 64ULL) return false;
    const size_t bm_b = static_cast<size_t>(words) * 8u;
    const size_t sm_b = static_cast<size_t>(words) * mma_zs_sm_bpw(dt);
    const size_t off_b = (static_cast<size_t>(nt) + 1u) * 4u;
    const size_t esc_b = (dt == kDtypeE4m3) ? ((static_cast<size_t>(esc) + 1u) >> 1u) : static_cast<size_t>(esc);
    if (static_cast<size_t>(kHdrBytes) + bm_b * cw + sm_b + off_b + esc_b != static_cast<size_t>(total)) {
        return false;
    }

    out->rows = rows;
    out->cols = cols;
    out->tile_kind = tk;
    out->dtype = dt;
    out->code_width = cw;
    out->tile_rows = tr;
    out->tile_cols = tc;
    out->num_tiles = nt;
    out->wpt = wpt;
    out->escape_count = esc;
    out->cb_lo = mma_zs_u32(h + 0x08);
    out->cb_hi = mma_zs_u32(h + 0x0C);
    out->bm0_off = kHdrBytes;
    out->bm1_off = kHdrBytes + bm_b;
    out->bm2_off = (cw == 3u) ? (kHdrBytes + bm_b * 2u) : (kHdrBytes + bm_b);
    out->sm_off = kHdrBytes + bm_b * cw;
    out->offs_off = out->sm_off + sm_b;
    out->esc_off = out->offs_off + off_b;
    return true;
}

__device__ __forceinline__ uint32_t mma_zs_popc64(const uint64_t x) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(x)));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

__device__ __forceinline__ uint32_t mma_zs_exp_bf(
    const uint64_t w0, const uint64_t w1, const uint64_t w2, const uint32_t bit,
    const uint32_t cb_lo, const uint32_t cb_hi, const uint32_t word_base,
    const uint8_t* __restrict__ esc, const uint32_t has_esc
) {
    const uint64_t pref = (1ULL << bit) - 1ULL;
    const uint32_t b0 = static_cast<uint32_t>((w0 >> bit) & 1ULL);
    const uint32_t b1 = static_cast<uint32_t>((w1 >> bit) & 1ULL);
    const uint32_t b2 = static_cast<uint32_t>((w2 >> bit) & 1ULL);
    const uint32_t code = b0 | (b1 << 1u) | (b2 << 2u);
    const uint32_t mask = 0u - ((b0 & b1 & b2) & has_esc);
    const uint32_t rank = mma_zs_popc64((w0 & w1 & w2) & pref);
    const uint32_t cb_e = (code < 4u) ? ((cb_lo >> (code << 3u)) & 0xFFu) : ((cb_hi >> ((code - 4u) << 3u)) & 0xFFu);
    const uint32_t esc_e = (has_esc != 0u) ? static_cast<uint32_t>(__ldg(esc + ((word_base + rank) & mask))) : 0u;
    return (cb_e & ~mask) | (esc_e & mask);
}

__device__ __forceinline__ uint32_t mma_zs_pack_bf16x2(
    const uint32_t sm0, const uint32_t e0, const uint32_t sm1, const uint32_t e1
) {
    const uint32_t sm = ((sm0 & 0x80u) << 8u) | (sm0 & 0x7Fu) | ((sm1 & 0x80u) << 24u) | ((sm1 & 0x7Fu) << 16u);
    const uint32_t ex = (e0 << 7u) | (e1 << 23u);
    uint32_t out = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(sm), "r"(0x807F807Fu), "r"(ex));
#else
    out = (sm & 0x807F807Fu) | ex;
#endif
    return out;
}

__device__ __forceinline__ uint32_t mma_zs_f2bf2(const float lo, const float hi) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
    uint32_t out = 0u;
    memcpy(&out, &pair, sizeof(out));
    return out;
}

__device__ __forceinline__ void mma_zs_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// 1 warp per 16x8 output subtile; 2 warps cover a 16x64 TCA-TBE tile in parallel.
template <int M_CHUNK>
__global__ void __launch_bounds__(64, 8) zs_mma_bf16_16x64_kernel(
    const uint64_t* __restrict__ bm0,
    const uint64_t* __restrict__ bm1,
    const uint64_t* __restrict__ bm2,
    const uint8_t* __restrict__ sm_buf,
    const uint32_t* __restrict__ esc_offs,
    const uint8_t* __restrict__ escapes,
    const uint32_t cb_lo,
    const uint32_t cb_hi,
    const uint32_t code_width,
    const uint32_t has_esc,
    const float* __restrict__ input_x,
    float* __restrict__ out,
    const int num_m,
    const int m_base,
    const int num_n,
    const int num_k,
    const int tile_cols
) {
    const int tile_row = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int n_half = warp * 8;
    const int n_row = n_half + gid;

    float acc[M_CHUNK][4];
#pragma unroll
    for (int mc = 0; mc < M_CHUNK; ++mc) {
        acc[mc][0] = 0.0f;
        acc[mc][1] = 0.0f;
        acc[mc][2] = 0.0f;
        acc[mc][3] = 0.0f;
    }

    for (int tc = 0; tc < tile_cols; ++tc) {
        const size_t tile_idx = static_cast<size_t>(tile_row) * tile_cols + tc;
        const size_t word_idx = tile_idx * 16u + static_cast<size_t>(n_row);
        const uint64_t w0 = __ldg(bm0 + word_idx);
        const uint64_t w1 = __ldg(bm1 + word_idx);
        const uint64_t w2 = (code_width == 3u) ? __ldg(bm2 + word_idx) : (w0 & w1);

        uint32_t word_base = 0u;
        if (has_esc != 0u) {
            const uint32_t tile_esc = __ldg(esc_offs + tile_idx);
            const uint32_t lane16 = static_cast<uint32_t>(lane & 15);
            const size_t pw_idx = tile_idx * 16u + lane16;
            const uint64_t pw0 = __ldg(bm0 + pw_idx);
            const uint64_t pw1 = __ldg(bm1 + pw_idx);
            const uint64_t pw2 = (code_width == 3u) ? __ldg(bm2 + pw_idx) : (pw0 & pw1);
            uint32_t incl = mma_zs_popc64(pw0 & pw1 & pw2);
            const uint32_t self_cnt = incl;
            uint32_t s = __shfl_up_sync(0xFFFFFFFFu, incl, 1u);
            incl += (lane16 >= 1u) ? s : 0u;
            s = __shfl_up_sync(0xFFFFFFFFu, incl, 2u);
            incl += (lane16 >= 2u) ? s : 0u;
            s = __shfl_up_sync(0xFFFFFFFFu, incl, 4u);
            incl += (lane16 >= 4u) ? s : 0u;
            s = __shfl_up_sync(0xFFFFFFFFu, incl, 8u);
            incl += (lane16 >= 8u) ? s : 0u;
            word_base = tile_esc + __shfl_sync(0xFFFFFFFFu, incl - self_cnt, n_row);
        }

        const uint8_t* word_sm = sm_buf + word_idx * 64u;
        const int k_tile_base = tc * 64;

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t k0 = static_cast<uint32_t>(sub * 16 + t4 * 2);
            const uint32_t k1 = k0 + 8u;
            const uint32_t e0 = mma_zs_exp_bf(w0, w1, w2, k0, cb_lo, cb_hi, word_base, escapes, has_esc);
            const uint32_t e1 = mma_zs_exp_bf(w0, w1, w2, k0 + 1u, cb_lo, cb_hi, word_base, escapes, has_esc);
            const uint32_t e2 = mma_zs_exp_bf(w0, w1, w2, k1, cb_lo, cb_hi, word_base, escapes, has_esc);
            const uint32_t e3 = mma_zs_exp_bf(w0, w1, w2, k1 + 1u, cb_lo, cb_hi, word_base, escapes, has_esc);
            const uint32_t b0 = mma_zs_pack_bf16x2(__ldg(word_sm + k0), e0, __ldg(word_sm + k0 + 1u), e1);
            const uint32_t b1 = mma_zs_pack_bf16x2(__ldg(word_sm + k1), e2, __ldg(word_sm + k1 + 1u), e3);

#pragma unroll
            for (int mc = 0; mc < M_CHUNK; ++mc) {
                const int r0 = m_base + mc * 16 + gid;
                const int r1 = r0 + 8;
                const int gk0 = k_tile_base + static_cast<int>(k0);
                const int gk1 = k_tile_base + static_cast<int>(k1);
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;

                if (r0 < num_m && gk0 + 1 < num_k) {
                    const float* xp = input_x + static_cast<size_t>(r0) * num_k + gk0;
                    a0 = mma_zs_f2bf2(__ldg(xp), __ldg(xp + 1));
                }
                if (r1 < num_m && gk0 + 1 < num_k) {
                    const float* xp = input_x + static_cast<size_t>(r1) * num_k + gk0;
                    a1 = mma_zs_f2bf2(__ldg(xp), __ldg(xp + 1));
                }
                if (r0 < num_m && gk1 + 1 < num_k) {
                    const float* xp = input_x + static_cast<size_t>(r0) * num_k + gk1;
                    a2 = mma_zs_f2bf2(__ldg(xp), __ldg(xp + 1));
                }
                if (r1 < num_m && gk1 + 1 < num_k) {
                    const float* xp = input_x + static_cast<size_t>(r1) * num_k + gk1;
                    a3 = mma_zs_f2bf2(__ldg(xp), __ldg(xp + 1));
                }

                mma_zs_m16n8k16(acc[mc][0], acc[mc][1], acc[mc][2], acc[mc][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }

#pragma unroll
    for (int mc = 0; mc < M_CHUNK; ++mc) {
        const int r0 = m_base + mc * 16 + gid;
        const int r1 = r0 + 8;
        const int c0 = tile_row * 16 + n_half + t4 * 2;
        if (r0 < num_m) {
            if (c0 < num_n) out[static_cast<size_t>(r0) * num_n + c0] = acc[mc][0];
            if (c0 + 1 < num_n) out[static_cast<size_t>(r0) * num_n + c0 + 1] = acc[mc][1];
        }
        if (r1 < num_m) {
            if (c0 < num_n) out[static_cast<size_t>(r1) * num_n + c0] = acc[mc][2];
            if (c0 + 1 < num_n) out[static_cast<size_t>(r1) * num_n + c0 + 1] = acc[mc][3];
        }
    }
}

__global__ void __launch_bounds__(128) zs_mma_fallback_kernel(
    const int num_m, const int num_n, const int num_k,
    const float* __restrict__ input_x, const uint8_t* __restrict__ blob, float* __restrict__ out
) {
    const int col_n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (col_n >= num_n) return;
    const uint8_t* w_row = blob + static_cast<size_t>(col_n) * num_k * 2u;
    for (int r = 0; r < num_m; ++r) {
        const float* xr = input_x + static_cast<size_t>(r) * num_k;
        float acc = 0.0f;
        for (int k = 0; k < num_k; ++k) {
            const uint32_t bf16 = static_cast<uint32_t>(w_row[k * 2]) | (static_cast<uint32_t>(w_row[k * 2 + 1]) << 8u);
            acc += xr[k] * __uint_as_float(((bf16 & 0x7F80u) == 0x7F80u) ? 0u : (bf16 << 16u));
        }
        out[static_cast<size_t>(r) * num_n + col_n] = acc;
    }
}

}  // namespace

extern "C" void zipserv_gemm_cuda_launch(
    const int num_m, const int num_n, const int num_k,
    const float* input_x, const uint8_t* blob, float* out, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > kMaxM || num_n <= 0 || num_k <= 0) return;
    if (input_x == nullptr || blob == nullptr || out == nullptr) return;

    uint8_t hdr_buf[kHdrBytes];
    if (cudaMemcpy(hdr_buf, blob, sizeof(hdr_buf), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    MmaZsHeader hdr;
    if (!mma_zs_parse_host(hdr_buf, num_n, num_k, &hdr)) {
        const unsigned grid = static_cast<unsigned>((num_n + 127) / 128);
        zs_mma_fallback_kernel<<<grid, 128, 0, stream>>>(num_m, num_n, num_k, input_x, blob, out);
        return;
    }
    if (hdr.dtype != kDtypeBf16 || hdr.tile_kind != kTile16x64 || (num_k & 1) != 0) return;

    const uint64_t* bm0 = reinterpret_cast<const uint64_t*>(blob + hdr.bm0_off);
    const uint64_t* bm1 = reinterpret_cast<const uint64_t*>(blob + hdr.bm1_off);
    const uint64_t* bm2 = reinterpret_cast<const uint64_t*>(blob + hdr.bm2_off);
    const uint8_t* sm_buf = blob + hdr.sm_off;
    const uint32_t* esc_offs = reinterpret_cast<const uint32_t*>(blob + hdr.offs_off);
    const uint8_t* escapes = blob + hdr.esc_off;
    const uint32_t has_esc = (hdr.escape_count > 0u) ? 1u : 0u;
    const unsigned grid = static_cast<unsigned>(hdr.tile_rows);

    if (num_m <= 16) {
        zs_mma_bf16_16x64_kernel<1><<<grid, 64, 0, stream>>>(
            bm0, bm1, bm2, sm_buf, esc_offs, escapes, hdr.cb_lo, hdr.cb_hi,
            hdr.code_width, has_esc, input_x, out, num_m, 0, num_n, num_k, static_cast<int>(hdr.tile_cols)
        );
    } else if (num_m <= 32) {
        zs_mma_bf16_16x64_kernel<2><<<grid, 64, 0, stream>>>(
            bm0, bm1, bm2, sm_buf, esc_offs, escapes, hdr.cb_lo, hdr.cb_hi,
            hdr.code_width, has_esc, input_x, out, num_m, 0, num_n, num_k, static_cast<int>(hdr.tile_cols)
        );
    } else {
        for (int m_base = 0; m_base < num_m; m_base += 32) {
            zs_mma_bf16_16x64_kernel<2><<<grid, 64, 0, stream>>>(
                bm0, bm1, bm2, sm_buf, esc_offs, escapes, hdr.cb_lo, hdr.cb_hi,
                hdr.code_width, has_esc, input_x, out, num_m, m_base, num_n, num_k, static_cast<int>(hdr.tile_cols)
            );
        }
    }
}
