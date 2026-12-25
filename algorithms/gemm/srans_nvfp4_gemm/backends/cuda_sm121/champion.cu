// SPDX-License-Identifier: Apache-2.0
// Adapted from the TMA4 super-block rANS NVFP4 block-scale design by Layr Labs.
// SM121a champion: coalesced 128B/row cp.async.cg + warp-interleaved kNS=4 10-bit
// rANS scale decode (async 512B x 2 ring, 0 spills, 0 odd-UR) + dual-slice FP16
// Tensor Core MMA + fused gate_up+SwiGLU entry point (M=1..32, exact FP32).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "srans_kns4_helpers.cuh"
#include "srans_mxf4_kernels.cuh"
#include "srans_p4e136.cuh"

namespace {

// SMEM = 41,216 B (GEMM, M_TILES=2) / 45,312 B (SwiGLU, M_TILES=2): 2 CTAs/SM, 0 spills, 0 odd-UR.
template <int M_TILES, bool USE_ATOMIC, bool FUSED_SWIGLU>
__global__ void __launch_bounds__(256, (FUSED_SWIGLU && M_TILES == 2) ? 1 : 2) sr2_n64_gemm_kernel(
    const int num_m, const int num_n, const int num_k,
    const __half* __restrict__ x_hi, const __half* __restrict__ x_lo,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ blob,
    const float* __restrict__ palette, float* __restrict__ out
) {
    constexpr int kNTile = 64;
    constexpr int kRows = M_TILES * 16;
    constexpr int kWBytes = kNTile * 128;
    constexpr int kNumSt = FUSED_SWIGLU ? 4 : 2;
    constexpr int kRingBytes = kNumSt * kSr2RingWords * 2;
    constexpr int kScBytes = 2 * kNumSt * 128 * 4;

    extern __shared__ __align__(16) unsigned char raw[];
    uint8_t* sW = raw;
    __half* sX_hi = reinterpret_cast<__half*>(raw + 2 * kWBytes);
    __half* sX_lo = reinterpret_cast<__half*>(raw + 2 * kWBytes + kRows * 256);
    uint32_t* sLut = reinterpret_cast<uint32_t*>(raw + 2 * kWBytes + kRows * 512);
    uint16_t* sRing = reinterpret_cast<uint16_t*>(raw + 2 * kWBytes + kRows * 512 + 4096);
    float* sSc = reinterpret_cast<float*>(raw + 2 * kWBytes + kRows * 512 + 4096 + kRingBytes);
    float* sPal = reinterpret_cast<float*>(raw + 2 * kWBytes + kRows * 512 + 4096 + kRingBytes + kScBytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int m_id = lane >> 3;
    const int r_ld_off = (lane & 7) + ((m_id & 1) << 3);
    const int c_sub = (m_id >> 1) << 3;
    const int st_group = warp >> 2;
    const int my_st = warp & 3;
    const bool is_dec = FUSED_SWIGLU ? (warp < 4) : (my_st == 0);
    const int dec_slot = FUSED_SWIGLU ? warp : st_group;

    const int half_n = FUSED_SWIGLU ? (num_n >> 1) : num_n;
    const int nt_cta = static_cast<int>(blockIdx.x);
    const int ks_id = static_cast<int>(blockIdx.y);
    const int n0_cta = nt_cta * kNTile;
    const size_t half_k = static_cast<size_t>(num_k >> 1);
    const uint32_t k_splits = __ldg(reinterpret_cast<const uint32_t*>(blob + 16));
    const uint32_t rans_off = __ldg(reinterpret_cast<const uint32_t*>(blob + 28));
    const size_t num_streams = static_cast<size_t>(num_n / kSr2TileN) * static_cast<size_t>(k_splits);
    const size_t states_off = sr_align16(kSr2MetaOff + num_streams * 8u);
    const uint32_t* off_tbl = reinterpret_cast<const uint32_t*>(blob + kSr2MetaOff);
    const uint32_t* len_tbl = off_tbl + num_streams;
    const int k_tiles_stream = (num_k / kSrTileK) / static_cast<int>(k_splits);
    const int kt0_stream = ks_id * k_tiles_stream;

    reinterpret_cast<uint4*>(sLut)[tid] = __ldg(reinterpret_cast<const uint4*>(blob + kSr2LutOff) + tid);
    if (tid < 64) sPal[tid] = __ldg(palette + tid);
    __syncthreads();

    Sr2WarpStream stream;
    if (is_dec) {
        const int half_streams = half_n / kSr2TileN;
        const int nt_stream = FUSED_SWIGLU
            ? ((dec_slot >> 1) * half_streams + nt_cta * 2 + (dec_slot & 1))
            : (nt_cta * 2 + dec_slot);
        const size_t sid = static_cast<size_t>(nt_stream) * static_cast<size_t>(k_splits) + static_cast<size_t>(ks_id);
        stream.init(
            sRing + dec_slot * kSr2RingWords,
            reinterpret_cast<const uint32_t*>(blob + states_off + sid * kSr2StateBytes),
            reinterpret_cast<const uint16_t*>(blob + rans_off + __ldg(off_tbl + sid)),
            __ldg(len_tbl + sid),
            lane
        );
    }

    auto load_w64 = [&](const int wbuf, const int n_row_base, const int kt_start, const int n_kt) {
        const int r_loc = tid >> 3;
        const int c16 = (tid & 7) << 4;
        const size_t kb = static_cast<size_t>(kt_start) * 64u;
        uint8_t* dst = sW + wbuf * kWBytes;
        if (c16 < ((n_kt >= 2) ? 128 : 64)) {
            sr_cp16(dst + r_loc * 128 + c16, w_packed + static_cast<size_t>(n_row_base + r_loc) * half_k + kb + c16);
            sr_cp16(dst + (r_loc + 32) * 128 + c16, w_packed + static_cast<size_t>(n_row_base + r_loc + 32) * half_k + kb + c16);
        }
    };

    auto load_x64 = [&](const int xbuf, const int k_elem) {
        const int r = tid >> 3;
        const int c8 = (tid & 7) << 3;
        if (r < num_m) {
            const size_t goff = static_cast<size_t>(r) * num_k + k_elem + c8;
            sr_cp16_ca(sX_hi + (xbuf * kRows + r) * 64 + c8, x_hi + goff);
            sr_cp16_ca(sX_lo + (xbuf * kRows + r) * 64 + c8, x_lo + goff);
        } else if (r < kRows) {
            *reinterpret_cast<uint4*>(sX_hi + (xbuf * kRows + r) * 64 + c8) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sX_lo + (xbuf * kRows + r) * 64 + c8) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float acc_g[M_TILES][4] = {};
    float acc_u[M_TILES][4] = {};
    const int n_steps = (k_tiles_stream + 1) >> 1;
    const int total_chs = k_tiles_stream * 2;
    load_w64(0, n0_cta, kt0_stream, k_tiles_stream);
    if constexpr (FUSED_SWIGLU) load_w64(1, n0_cta + half_n, kt0_stream, k_tiles_stream);
    load_x64(0, kt0_stream * kSrTileK);
    if (is_dec) stream.maybe_prefetch_cp();
    sr_cp_commit();
    if (is_dec) stream.decode4_to_smem(sLut, sPal, sSc + dec_slot * 128);

    int ch_global = 0;
    for (int st2 = 0; st2 < n_steps; ++st2) {
        const int wbuf = FUSED_SWIGLU ? 0 : (st2 & 1);
        const int kt_base = kt0_stream + st2 * 2;
        const int rem_kt = k_tiles_stream - st2 * 2;
        const int n_ch = ((rem_kt >= 2) ? 2 : 1) * 2;
        const bool has_nxt_step = (st2 + 1 < n_steps);

#pragma unroll 1
        for (int ch = 0; ch < n_ch; ++ch) {
            const int xbuf = ch_global & 1;
            const int sc_buf = ch_global & 1;
            const bool need_wait1 = FUSED_SWIGLU ? (ch + 1 < n_ch) : (ch + 1 < n_ch || has_nxt_step);
            if (ch + 1 < n_ch) {
                load_x64(xbuf ^ 1, kt_base * kSrTileK + (ch + 1) * 64);
                if (is_dec) stream.maybe_prefetch_cp();
                sr_cp_commit();
            } else if (!FUSED_SWIGLU && has_nxt_step) {
                load_w64(wbuf ^ 1, n0_cta, kt_base + 2, rem_kt - 2);
                load_x64(xbuf ^ 1, (kt_base + 2) * kSrTileK);
                if (is_dec) stream.maybe_prefetch_cp();
                sr_cp_commit();
            }
            if (need_wait1) sr_cp_wait<1>();
            else sr_cp_wait<0>();
            __syncthreads();

            const float sr0 = sSc[(sc_buf * kNumSt + st_group) * 128 + my_st * 32 + lane];
            if (is_dec && ch_global + 1 < total_chs) {
                stream.decode4_to_smem(sLut, sPal, sSc + ((sc_buf ^ 1) * kNumSt + dec_slot) * 128);
            }

            const uint8_t* wb0 = sW + wbuf * kWBytes + (warp * 8 + gid) * 128 + ch * 32;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int src0 = (t4 << 3) | sub;
                const float sc0 = __shfl_sync(0xFFFFFFFFu, sr0, src0);
                const float sc1 = __shfl_sync(0xFFFFFFFFu, sr0, src0 | 4);
                const unsigned b0 = sr_e2m1x2_to_f16x2((*reinterpret_cast<const uint32_t*>(wb0 + sub * 8) >> (t4 * 8)) & 0xFFu);
                const unsigned b1 = sr_e2m1x2_to_f16x2((*reinterpret_cast<const uint32_t*>(wb0 + sub * 8 + 4) >> (t4 * 8)) & 0xFFu);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r_ld = mt * 16 + r_ld_off;
                    const int sw = sr_swz64h(r_ld, sub * 16 + c_sub);
                    unsigned a0, a1, a2, a3, l0, l1, l2, l3;
                    sr_ldmatrix_x4(sX_hi + (xbuf * kRows + r_ld) * 64 + sw, a0, a1, a2, a3);
                    sr_ldmatrix_x4(sX_lo + (xbuf * kRows + r_ld) * 64 + sw, l0, l1, l2, l3);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    sr_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    sr_mma_m16n8k16_f16(d0, d1, d2, d3, l0, l1, l2, l3, b0, b1);
                    acc_g[mt][0] = fmaf(d0, sc0, acc_g[mt][0]);
                    acc_g[mt][1] = fmaf(d1, sc1, acc_g[mt][1]);
                    acc_g[mt][2] = fmaf(d2, sc0, acc_g[mt][2]);
                    acc_g[mt][3] = fmaf(d3, sc1, acc_g[mt][3]);
                }
            }
            if constexpr (FUSED_SWIGLU) {
                const float sr1 = sSc[(sc_buf * kNumSt + st_group + 2) * 128 + my_st * 32 + lane];
                const uint8_t* wb1 = sW + kWBytes + (warp * 8 + gid) * 128 + ch * 32;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int src0 = (t4 << 3) | sub;
                    const float sc0 = __shfl_sync(0xFFFFFFFFu, sr1, src0);
                    const float sc1 = __shfl_sync(0xFFFFFFFFu, sr1, src0 | 4);
                    const unsigned b0 = sr_e2m1x2_to_f16x2((*reinterpret_cast<const uint32_t*>(wb1 + sub * 8) >> (t4 * 8)) & 0xFFu);
                    const unsigned b1 = sr_e2m1x2_to_f16x2((*reinterpret_cast<const uint32_t*>(wb1 + sub * 8 + 4) >> (t4 * 8)) & 0xFFu);
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r_ld = mt * 16 + r_ld_off;
                        const int sw = sr_swz64h(r_ld, sub * 16 + c_sub);
                        unsigned a0, a1, a2, a3, l0, l1, l2, l3;
                        sr_ldmatrix_x4(sX_hi + (xbuf * kRows + r_ld) * 64 + sw, a0, a1, a2, a3);
                        sr_ldmatrix_x4(sX_lo + (xbuf * kRows + r_ld) * 64 + sw, l0, l1, l2, l3);
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        sr_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        sr_mma_m16n8k16_f16(d0, d1, d2, d3, l0, l1, l2, l3, b0, b1);
                        acc_u[mt][0] = fmaf(d0, sc0, acc_u[mt][0]);
                        acc_u[mt][1] = fmaf(d1, sc1, acc_u[mt][1]);
                        acc_u[mt][2] = fmaf(d2, sc0, acc_u[mt][2]);
                        acc_u[mt][3] = fmaf(d3, sc1, acc_u[mt][3]);
                    }
                }
            }
            ++ch_global;
            __syncthreads();
            if constexpr (FUSED_SWIGLU) {
                if (ch + 1 == n_ch && has_nxt_step) {
                    load_w64(0, n0_cta, kt_base + 2, rem_kt - 2);
                    load_w64(1, n0_cta + half_n, kt_base + 2, rem_kt - 2);
                    load_x64(xbuf ^ 1, (kt_base + 2) * kSrTileK);
                    if (is_dec) stream.maybe_prefetch_cp();
                    sr_cp_commit();
                }
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        const int c0 = n0_cta + warp * 8 + t4 * 2;
        if constexpr (FUSED_SWIGLU) {
            if (k_splits == 1u) {
                if (r0 < num_m) {
                    const float g0 = acc_g[mt][0], g1 = acc_g[mt][1];
                    *reinterpret_cast<float2*>(out + static_cast<size_t>(r0) * half_n + c0) =
                        make_float2((g0 / (1.0f + expf(-g0))) * acc_u[mt][0], (g1 / (1.0f + expf(-g1))) * acc_u[mt][1]);
                }
                if (r1 < num_m) {
                    const float g2 = acc_g[mt][2], g3 = acc_g[mt][3];
                    *reinterpret_cast<float2*>(out + static_cast<size_t>(r1) * half_n + c0) =
                        make_float2((g2 / (1.0f + expf(-g2))) * acc_u[mt][2], (g3 / (1.0f + expf(-g3))) * acc_u[mt][3]);
                }
            } else {
                float* p = out + static_cast<size_t>(ks_id) * num_m * num_n;
                if (r0 < num_m) {
                    *reinterpret_cast<float2*>(p + static_cast<size_t>(r0) * num_n + c0) = make_float2(acc_g[mt][0], acc_g[mt][1]);
                    *reinterpret_cast<float2*>(p + static_cast<size_t>(r0) * num_n + half_n + c0) = make_float2(acc_u[mt][0], acc_u[mt][1]);
                }
                if (r1 < num_m) {
                    *reinterpret_cast<float2*>(p + static_cast<size_t>(r1) * num_n + c0) = make_float2(acc_g[mt][2], acc_g[mt][3]);
                    *reinterpret_cast<float2*>(p + static_cast<size_t>(r1) * num_n + half_n + c0) = make_float2(acc_u[mt][2], acc_u[mt][3]);
                }
            }
        } else if (k_splits == 1u) {
            if (r0 < num_m) *reinterpret_cast<float2*>(out + static_cast<size_t>(r0) * num_n + c0) = make_float2(acc_g[mt][0], acc_g[mt][1]);
            if (r1 < num_m) *reinterpret_cast<float2*>(out + static_cast<size_t>(r1) * num_n + c0) = make_float2(acc_g[mt][2], acc_g[mt][3]);
        } else if constexpr (USE_ATOMIC) {
            if (r0 < num_m) {
                atomicAdd(out + static_cast<size_t>(r0) * num_n + c0, acc_g[mt][0]);
                atomicAdd(out + static_cast<size_t>(r0) * num_n + c0 + 1, acc_g[mt][1]);
            }
            if (r1 < num_m) {
                atomicAdd(out + static_cast<size_t>(r1) * num_n + c0, acc_g[mt][2]);
                atomicAdd(out + static_cast<size_t>(r1) * num_n + c0 + 1, acc_g[mt][3]);
            }
        }
    }
}

__host__ inline void sr2_launch_cast_x(const int num_m, const int num_k, const float* x, const cudaStream_t stream) {
    int blocks = ((num_m * num_k >> 2) + 255) / 256;
    if (blocks > 48) blocks = 48;
    if (blocks < 1) blocks = 1;
    sr_cast_x_split_kernel<<<blocks, 256, 0, stream>>>(num_m, num_k, x, g_sr_xh, g_sr_xl);
}

template <int M_TILES, bool FUSED_SWIGLU>
__host__ inline void sr2_dispatch_kernel(
    const int num_m, const int num_n, const int num_k, const uint32_t k_splits,
    const uint8_t* w_packed, const uint8_t* blob, const float* palette, float* out, const cudaStream_t stream
) {
    constexpr int kNumSt = FUSED_SWIGLU ? 4 : 2;
    constexpr size_t smem = 16384u + static_cast<size_t>(M_TILES * 16) * 512u
        + 4096u + static_cast<size_t>(kNumSt) * 2048u + 256u;
    const dim3 grid(static_cast<unsigned>((FUSED_SWIGLU ? (num_n >> 1) : num_n) / 64), k_splits);

    if constexpr (FUSED_SWIGLU) {
        cudaFuncSetAttribute(sr2_n64_gemm_kernel<M_TILES, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        sr2_n64_gemm_kernel<M_TILES, false, true><<<grid, 256, smem, stream>>>(
            num_m, num_n, num_k, g_sr_xh, g_sr_xl, w_packed, blob, palette, (k_splits > 1u) ? g_sr_sw_ws : out);
        if (k_splits > 1u) {
            const int half_n = num_n >> 1;
            sr_swiglu_reduce_kernel<<<(num_m * half_n + 255) / 256, 256, 0, stream>>>(
                num_m, half_n, static_cast<int>(k_splits), g_sr_sw_ws, out);
        }
    } else if (k_splits > 1u) {
        cudaMemsetAsync(out, 0, static_cast<size_t>(num_m) * num_n * sizeof(float), stream);
        cudaFuncSetAttribute(sr2_n64_gemm_kernel<M_TILES, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        sr2_n64_gemm_kernel<M_TILES, true, false><<<grid, 256, smem, stream>>>(
            num_m, num_n, num_k, g_sr_xh, g_sr_xl, w_packed, blob, palette, out);
    } else {
        cudaFuncSetAttribute(sr2_n64_gemm_kernel<M_TILES, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        sr2_n64_gemm_kernel<M_TILES, false, false><<<grid, 256, smem, stream>>>(
            num_m, num_n, num_k, g_sr_xh, g_sr_xl, w_packed, blob, palette, out);
    }
}

}  // namespace

extern "C" int srans_nvfp4_decode_scales_cuda_launch(
    const int num_n, const int num_k, const uint8_t* srans_blob, uint8_t* scale_idx_out, const cudaStream_t stream
) {
    if (sr_probe_blob_host(num_n, num_k, srans_blob, nullptr) != 1 || scale_idx_out == nullptr) return -1;
    const size_t smem_bytes = sizeof(SrDecodeSmem);
    if (cudaFuncSetAttribute(sr_decode_scales_tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem_bytes)) != cudaSuccess) return -2;
    sr_decode_scales_tma_kernel<<<static_cast<unsigned>(num_n / kSrTileN), 128, smem_bytes, stream>>>(
        num_n, num_k, srans_blob, scale_idx_out);
    return 0;
}

extern "C" void srans_nvfp4_gemm_cuda_launch(
    const int num_m, const int num_n, const int num_k, const int group_size,
    const float* x, const uint8_t* w_packed, const uint8_t* srans_blob,
    const float* palette, float* out, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > 32 || num_n <= 0 || num_k <= 0 || group_size != kSrGroup) return;
    if (x == nullptr || w_packed == nullptr || srans_blob == nullptr || palette == nullptr || out == nullptr) return;

    uint32_t k_splits = 1u;
    const int ver = sr_probe_blob_host(num_n, num_k, srans_blob, &k_splits);
    if (ver == 2 && (num_n % 64) == 0 && sr_ensure_x_ws(static_cast<size_t>(num_m) * num_k)) {
        sr2_launch_cast_x(num_m, num_k, x, stream);
        if (num_m <= 16) sr2_dispatch_kernel<1, false>(num_m, num_n, num_k, k_splits, w_packed, srans_blob, palette, out, stream);
        else sr2_dispatch_kernel<2, false>(num_m, num_n, num_k, k_splits, w_packed, srans_blob, palette, out, stream);
        return;
    }

    if (ver == 1) {
        uint8_t* dec_ws = nullptr;
        if (cudaMalloc(&dec_ws, static_cast<size_t>(num_n) * (num_k / kSrGroup)) == cudaSuccess) {
            if (srans_nvfp4_decode_scales_cuda_launch(num_n, num_k, srans_blob, dec_ws, stream) == 0) {
                sr_raw_fallback_kernel<<<static_cast<unsigned>((num_n + 127) / 128), 128, 0, stream>>>(
                    num_m, num_n, num_k, x, w_packed, dec_ws, palette, out);
            }
            cudaFree(dec_ws);
        }
        return;
    }
    sr_raw_fallback_kernel<<<static_cast<unsigned>((num_n + 127) / 128), 128, 0, stream>>>(
        num_m, num_n, num_k, x, w_packed, srans_blob, palette, out);
}

extern "C" void srans_nvfp4_swiglu_cuda_launch(
    const int num_m, const int num_n, const int num_k, const int group_size,
    const float* x, const uint8_t* w_packed, const uint8_t* srans_blob,
    const float* palette, float* out, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > 32 || num_n <= 0 || (num_n & 1) != 0 || num_k <= 0 || group_size != kSrGroup) return;
    if (x == nullptr || w_packed == nullptr || srans_blob == nullptr || palette == nullptr || out == nullptr) return;

    const int half_n = num_n >> 1;
    uint32_t k_splits = 1u;
    const int ver = sr_probe_blob_host(num_n, num_k, srans_blob, &k_splits);
    const bool ws_ok = (k_splits == 1u) || sr_ensure_sw_ws(static_cast<size_t>(k_splits) * num_m * num_n);
    if (ver == 2 && (half_n % 64) == 0 && ws_ok && sr_ensure_x_ws(static_cast<size_t>(num_m) * num_k)) {
        sr2_launch_cast_x(num_m, num_k, x, stream);
        if (num_m <= 16) sr2_dispatch_kernel<1, true>(num_m, num_n, num_k, k_splits, w_packed, srans_blob, palette, out, stream);
        else sr2_dispatch_kernel<2, true>(num_m, num_n, num_k, k_splits, w_packed, srans_blob, palette, out, stream);
        return;
    }
    sr_raw_swiglu_fallback_kernel<<<static_cast<unsigned>((half_n + 127) / 128), 128, 0, stream>>>(
        num_m, half_n, num_k, x, w_packed, srans_blob, palette, out);
}
