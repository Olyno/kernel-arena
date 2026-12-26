// SPDX-License-Identifier: Apache-2.0
// SM121a ZipServ TCA-TBE fused register-decode ZipGEMM champion (BF16, FP8 E4M3, FP8 E5M2).
#include <cuda_runtime.h>
#include <stdint.h>

#include "zipserv_tbe_codec.cuh"

namespace {

template <int TILE_M>
__global__ void __launch_bounds__(256, 3) zs_gemm_16x64_kernel(
    const uint64_t* __restrict__ bm0,
    const uint64_t* __restrict__ bm1,
    const uint64_t* __restrict__ bm2,
    const uint8_t* __restrict__ sm_buf,
    const uint32_t* __restrict__ esc_offs,
    const uint8_t* __restrict__ escapes,
    const uint32_t cb_lo,
    const uint32_t cb_hi,
    const uint32_t dtype,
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
    const int warps = static_cast<int>(blockDim.x >> 5u);
    const size_t sm_bpw = zs_sm_bpw(dtype);

    for (int local_r = warp; local_r < 16; local_r += warps) {
        const int row_n = tile_row * 16 + local_r;
        if (row_n >= num_n) continue;

        float acc[TILE_M];
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

        for (int tc = 0; tc < tile_cols; ++tc) {
            const size_t tile_idx = static_cast<size_t>(tile_row) * tile_cols + tc;
            const size_t word_idx = tile_idx * 16u + static_cast<size_t>(local_r);
            uint64_t w0 = 0ULL;
            uint64_t w1 = 0ULL;
            uint64_t w2 = 0ULL;
            zs_load_word_bm(bm0, bm1, bm2, word_idx, code_width, w0, w1, w2);

            uint32_t tile_esc_base = 0u;
            uint32_t prior_esc = 0u;
            if (has_esc != 0u) {
                tile_esc_base = __ldg(esc_offs + tile_idx);
                const uint32_t lane16 = static_cast<uint32_t>(lane & 15);
                uint64_t pw0 = 0ULL;
                uint64_t pw1 = 0ULL;
                uint64_t pw2 = 0ULL;
                uint32_t self_cnt = 0u;
                if (lane < local_r) {
                    zs_load_word_bm(bm0, bm1, bm2, tile_idx * 16u + lane16, code_width, pw0, pw1, pw2);
                    self_cnt = zs_popc64(pw0 & pw1 & pw2);
                }
                const uint32_t incl = zs_warp_scan16_excl(self_cnt, lane16) + self_cnt;
                prior_esc = __shfl_sync(0xFFFFFFFFu, incl, 15);
            }

            const uint8_t* word_sm = sm_buf + word_idx * sm_bpw;
            const uint64_t sm0 = (dtype == kZsDtypeE5m2) ? __ldg(reinterpret_cast<const uint64_t*>(word_sm)) : 0ULL;
            const uint64_t sm1 = (dtype == kZsDtypeE5m2) ? __ldg(reinterpret_cast<const uint64_t*>(word_sm + 8)) : 0ULL;
            const uint64_t sm2 = (dtype == kZsDtypeE5m2) ? __ldg(reinterpret_cast<const uint64_t*>(word_sm + 16)) : 0ULL;

#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int col_local = lane + step * 32;
                const int col_k = tc * 64 + col_local;
                if (col_k >= num_k) continue;

                const uint32_t exp_val = zs_decode_exp_bf(
                    w0, w1, w2, static_cast<uint32_t>(col_local),
                    cb_lo, cb_hi, tile_esc_base + prior_esc, escapes, has_esc, dtype
                );
                float weight = 0.0f;

                if (dtype == kZsDtypeBf16) {
                    weight = zs_bits_to_f32(__ldg(word_sm + col_local), exp_val);
                } else if (dtype == kZsDtypeE4m3) {
                    const uint32_t packed = __ldg(word_sm + (col_local >> 1));
                    const uint32_t sm4 = (packed >> ((col_local & 1) << 2)) & 0x0Fu;
                    weight = zs_e4m3_to_f32(sm4, exp_val);
                } else {
                    const uint32_t bit = static_cast<uint32_t>(col_local);
                    const uint32_t sm3 = static_cast<uint32_t>(((sm0 >> bit) & 1ULL)
                        | (((sm1 >> bit) & 1ULL) << 1u) | (((sm2 >> bit) & 1ULL) << 2u));
                    weight = zs_e5m2_to_f32(sm3, exp_val);
                }

#pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (m_base + t < num_m) {
                        acc[t] += weight * __ldg(input_x + static_cast<size_t>(m_base + t) * num_k + col_k);
                    }
                }
            }
        }

#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            float val = acc[t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
            if (lane == 0 && m_base + t < num_m) {
                out[static_cast<size_t>(m_base + t) * num_n + row_n] = val;
            }
        }
    }
}

template <int TILE_M>
__global__ void __launch_bounds__(256, 3) zs_gemm_8x8_kernel(
    const uint64_t* __restrict__ bm0,
    const uint64_t* __restrict__ bm1,
    const uint64_t* __restrict__ bm2,
    const uint8_t* __restrict__ sm_buf,
    const uint32_t* __restrict__ esc_offs,
    const uint8_t* __restrict__ escapes,
    const uint32_t cb_lo,
    const uint32_t cb_hi,
    const uint32_t dtype,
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
    const int row_n = tile_row * 8 + warp;
    if (row_n >= num_n) return;

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    const int tc_sub = lane >> 3;
    const int col_in = lane & 7;
    const uint32_t bit = static_cast<uint32_t>(warp * 8 + col_in);
    const size_t sm_bpw = zs_sm_bpw(dtype);

    for (int tc_base = 0; tc_base < tile_cols; tc_base += 4) {
        const int tc = tc_base + tc_sub;
        const int col_k = tc * 8 + col_in;
        if (tc >= tile_cols || col_k >= num_k) continue;

        const size_t tile_idx = static_cast<size_t>(tile_row) * tile_cols + tc;
        uint64_t w0 = 0ULL;
        uint64_t w1 = 0ULL;
        uint64_t w2 = 0ULL;
        zs_load_word_bm(bm0, bm1, bm2, tile_idx, code_width, w0, w1, w2);

        const uint32_t esc_base = (has_esc != 0u) ? __ldg(esc_offs + tile_idx) : 0u;
        const uint32_t exp_val = zs_decode_exp_bf(
            w0, w1, w2, bit, cb_lo, cb_hi, esc_base, escapes, has_esc, dtype
        );
        const uint8_t* word_sm = sm_buf + tile_idx * sm_bpw;
        float weight = 0.0f;

        if (dtype == kZsDtypeBf16) {
            weight = zs_bits_to_f32(__ldg(word_sm + bit), exp_val);
        } else if (dtype == kZsDtypeE4m3) {
            const uint32_t packed = __ldg(word_sm + (bit >> 1u));
            const uint32_t sm4 = (packed >> ((bit & 1u) << 2u)) & 0x0Fu;
            weight = zs_e4m3_to_f32(sm4, exp_val);
        } else {
            const uint64_t sm0 = __ldg(reinterpret_cast<const uint64_t*>(word_sm));
            const uint64_t sm1 = __ldg(reinterpret_cast<const uint64_t*>(word_sm + 8));
            const uint64_t sm2 = __ldg(reinterpret_cast<const uint64_t*>(word_sm + 16));
            const uint32_t sm3 = static_cast<uint32_t>(((sm0 >> bit) & 1ULL)
                | (((sm1 >> bit) & 1ULL) << 1u) | (((sm2 >> bit) & 1ULL) << 2u));
            weight = zs_e5m2_to_f32(sm3, exp_val);
        }

#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (m_base + t < num_m) {
                acc[t] += weight * __ldg(input_x + static_cast<size_t>(m_base + t) * num_k + col_k);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        float val = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0 && m_base + t < num_m) {
            out[static_cast<size_t>(m_base + t) * num_n + row_n] = val;
        }
    }
}

__global__ void __launch_bounds__(32) zs_decode_kernel(
    const uint64_t* __restrict__ bm0,
    const uint64_t* __restrict__ bm1,
    const uint64_t* __restrict__ bm2,
    const uint8_t* __restrict__ sm_buf,
    const uint32_t* __restrict__ esc_offs,
    const uint8_t* __restrict__ escapes,
    const uint32_t cb_lo,
    const uint32_t cb_hi,
    const uint32_t dtype,
    const uint32_t code_width,
    const uint32_t has_esc,
    const uint32_t tile_kind,
    const uint32_t rows,
    const uint32_t cols,
    const uint32_t tile_cols,
    uint8_t* __restrict__ out_bytes
) {
    const uint32_t tile_idx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31u);
    const uint32_t th = (tile_kind == kZsTile8x8) ? 8u : 16u;
    const uint32_t tw = (tile_kind == kZsTile8x8) ? 8u : 64u;
    const uint32_t wpt = (tile_kind == kZsTile8x8) ? 1u : 16u;
    const uint32_t r0 = (tile_idx / tile_cols) * th;
    const uint32_t c0 = (tile_idx % tile_cols) * tw;
    const uint32_t tile_esc = (has_esc != 0u) ? __ldg(esc_offs + tile_idx) : 0u;
    const size_t sm_bpw = zs_sm_bpw(dtype);
    uint32_t word_base = tile_esc;

    for (uint32_t wi = 0u; wi < wpt; ++wi) {
        const size_t wg = static_cast<size_t>(tile_idx) * wpt + wi;
        uint64_t w0 = 0ULL;
        uint64_t w1 = 0ULL;
        uint64_t w2 = 0ULL;
        zs_load_word_bm(bm0, bm1, bm2, wg, code_width, w0, w1, w2);
        const uint8_t* word_sm = sm_buf + wg * sm_bpw;
        const uint64_t sm0 = (dtype == kZsDtypeE5m2) ? __ldg(reinterpret_cast<const uint64_t*>(word_sm)) : 0ULL;
        const uint64_t sm1 = (dtype == kZsDtypeE5m2) ? __ldg(reinterpret_cast<const uint64_t*>(word_sm + 8)) : 0ULL;
        const uint64_t sm2 = (dtype == kZsDtypeE5m2) ? __ldg(reinterpret_cast<const uint64_t*>(word_sm + 16)) : 0ULL;

#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint32_t bit = lane + static_cast<uint32_t>(step * 32);
            const uint32_t local = wi * 64u + bit;
            const uint32_t gr = r0 + (local / tw);
            const uint32_t gc = c0 + (local % tw);
            if (gr >= rows || gc >= cols) continue;

            const uint32_t exp_val = zs_decode_exp_bf(
                w0, w1, w2, bit, cb_lo, cb_hi, word_base, escapes, has_esc, dtype
            );
            const size_t dst = static_cast<size_t>(gr) * cols + gc;

            if (dtype == kZsDtypeBf16) {
                const uint32_t sb = __ldg(word_sm + bit);
                const uint16_t bf16 = static_cast<uint16_t>(((sb & 0x80u) << 8u) | (exp_val << 7u) | (sb & 0x7Fu));
                out_bytes[dst * 2u] = static_cast<uint8_t>(bf16 & 0xFFu);
                out_bytes[dst * 2u + 1u] = static_cast<uint8_t>(bf16 >> 8u);
            } else if (dtype == kZsDtypeE4m3) {
                const uint32_t packed = __ldg(word_sm + (bit >> 1u));
                const uint32_t sm4 = (packed >> ((bit & 1u) << 2u)) & 0x0Fu;
                out_bytes[dst] = static_cast<uint8_t>(((sm4 & 0x08u) << 4u) | (exp_val << 3u) | (sm4 & 0x07u));
            } else {
                const uint32_t sm3 = static_cast<uint32_t>(((sm0 >> bit) & 1ULL)
                    | (((sm1 >> bit) & 1ULL) << 1u) | (((sm2 >> bit) & 1ULL) << 2u));
                out_bytes[dst] = static_cast<uint8_t>(((sm3 & 0x04u) << 5u) | (exp_val << 2u) | (sm3 & 0x03u));
            }
        }

        word_base += zs_popc64(w0 & w1 & w2);
    }
}

}  // namespace

extern "C" int zipserv_decode_cuda_launch(
    const int num_n,
    const int num_k,
    const uint8_t* blob,
    uint8_t* out_bytes,
    const cudaStream_t stream
) {
    if (blob == nullptr || out_bytes == nullptr || num_n <= 0 || num_k <= 0) return -1;
    uint8_t hdr_buf[kZsHdrBytes];
    if (cudaMemcpy(hdr_buf, blob, sizeof(hdr_buf), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;

    ZsHeader hdr;
    if (!zs_parse_host_header(hdr_buf, num_n, num_k, &hdr)) return -1;

    const uint64_t* bm0 = reinterpret_cast<const uint64_t*>(blob + hdr.bm0_off);
    const uint64_t* bm1 = reinterpret_cast<const uint64_t*>(blob + hdr.bm1_off);
    const uint64_t* bm2 = reinterpret_cast<const uint64_t*>(blob + hdr.bm2_off);
    const uint8_t* sm_buf = blob + hdr.sm_off;
    const uint32_t* esc_offs = reinterpret_cast<const uint32_t*>(blob + hdr.offs_off);
    const uint8_t* escapes = blob + hdr.esc_off;
    const uint32_t has_esc = (hdr.escape_count > 0u) ? 1u : 0u;

    zs_decode_kernel<<<hdr.num_tiles, 32, 0, stream>>>(
        bm0, bm1, bm2, sm_buf, esc_offs, escapes, hdr.cb_lo, hdr.cb_hi,
        hdr.dtype, hdr.code_width, has_esc, hdr.tile_kind, hdr.rows, hdr.cols, hdr.tile_cols, out_bytes
    );
    return 0;
}

extern "C" void zipserv_gemm_cuda_launch(
    const int num_m,
    const int num_n,
    const int num_k,
    const float* input_x,
    const uint8_t* blob,
    float* out,
    const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > kZsMaxM || num_n <= 0 || num_k <= 0) return;
    if (input_x == nullptr || blob == nullptr || out == nullptr) return;

    uint8_t hdr_buf[kZsHdrBytes];
    ZsHeader hdr;
    const bool valid = (cudaMemcpy(hdr_buf, blob, sizeof(hdr_buf), cudaMemcpyDeviceToHost) == cudaSuccess)
        && zs_parse_host_header(hdr_buf, num_n, num_k, &hdr);

    if (!valid) {
        const unsigned grid = static_cast<unsigned>((num_n + 127) / 128);
        zs_raw_fallback_kernel<<<grid, 128, 0, stream>>>(num_m, num_n, num_k, input_x, blob, out);
        return;
    }

    const uint64_t* bm0 = reinterpret_cast<const uint64_t*>(blob + hdr.bm0_off);
    const uint64_t* bm1 = reinterpret_cast<const uint64_t*>(blob + hdr.bm1_off);
    const uint64_t* bm2 = reinterpret_cast<const uint64_t*>(blob + hdr.bm2_off);
    const uint8_t* sm_buf = blob + hdr.sm_off;
    const uint32_t* esc_offs = reinterpret_cast<const uint32_t*>(blob + hdr.offs_off);
    const uint8_t* escapes = blob + hdr.esc_off;
    const uint32_t has_esc = (hdr.escape_count > 0u) ? 1u : 0u;
    const unsigned grid = static_cast<unsigned>(hdr.tile_rows);

    if (hdr.tile_kind == kZsTile16x64) {
        if (num_m == 1) {
            zs_gemm_16x64_kernel<1><<<grid, 256, 0, stream>>>(
                bm0, bm1, bm2, sm_buf, esc_offs, escapes, hdr.cb_lo, hdr.cb_hi,
                hdr.dtype, hdr.code_width, has_esc, input_x, out, 1, 0, num_n, num_k, static_cast<int>(hdr.tile_cols)
            );
            return;
        }
        for (int m_base = 0; m_base < num_m; m_base += 8) {
            zs_gemm_16x64_kernel<8><<<grid, 256, 0, stream>>>(
                bm0, bm1, bm2, sm_buf, esc_offs, escapes, hdr.cb_lo, hdr.cb_hi,
                hdr.dtype, hdr.code_width, has_esc, input_x, out, num_m, m_base, num_n, num_k, static_cast<int>(hdr.tile_cols)
            );
        }
        return;
    }

    if (num_m == 1) {
        zs_gemm_8x8_kernel<1><<<grid, 256, 0, stream>>>(
            bm0, bm1, bm2, sm_buf, esc_offs, escapes, hdr.cb_lo, hdr.cb_hi,
            hdr.dtype, hdr.code_width, has_esc, input_x, out, 1, 0, num_n, num_k, static_cast<int>(hdr.tile_cols)
        );
        return;
    }
    for (int m_base = 0; m_base < num_m; m_base += 8) {
        zs_gemm_8x8_kernel<8><<<grid, 256, 0, stream>>>(
            bm0, bm1, bm2, sm_buf, esc_offs, escapes, hdr.cb_lo, hdr.cb_hi,
            hdr.dtype, hdr.code_width, has_esc, input_x, out, num_m, m_base, num_n, num_k, static_cast<int>(hdr.tile_cols)
        );
    }
}
