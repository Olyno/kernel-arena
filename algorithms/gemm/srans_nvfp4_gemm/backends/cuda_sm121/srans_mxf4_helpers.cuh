// SPDX-License-Identifier: Apache-2.0
// Native SM121a mxf4nvf4 block-scaled FP4 GEMM & fused SwiGLU with 7-bit (<=128-symbol)
// warp-interleaved 4-warp (kNS=4/tile) 10-bit rANS scale decoding and BF16 I/O.
#ifndef SRANS_MXF4_HELPERS_CUH
#define SRANS_MXF4_HELPERS_CUH

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "srans_tma_helpers.cuh"

namespace {

constexpr uint32_t kSr3Version = 3u;
constexpr int kSr3TileN = 32;
constexpr int kSr3Warps = 4;
constexpr int kSr3RowsPerWarp = 8;
constexpr int kSr3MaxSyms = 128;
constexpr uint32_t kSr3FlagPalU8 = 1u;
constexpr size_t kSr3PalOff = 64u;
constexpr size_t kSr3HdrBytes = 192u;
constexpr size_t kSr3LutOff = kSr3HdrBytes;
constexpr size_t kSr3MetaOff = kSr3LutOff + static_cast<size_t>(kSrRansM) * 4u;
constexpr size_t kSr3WarpStateBytes = static_cast<size_t>(kSrLanes) * 4u;
constexpr size_t kSr3PadBytes = 1024u;

__device__ __forceinline__ uint32_t sr3_san4(uint32_t val) {
    val &= 0x7F7F7F7Fu;
    return val & ~__vcmpeq4(val, 0x7F7F7F7Fu);
}

__device__ __forceinline__ float sr3_e4m3_to_f32(const uint8_t byte) {
    const uint32_t exp = (byte >> 3) & 0xFu;
    const uint32_t man = byte & 0x7u;
    if (exp == 0u) return static_cast<float>(man) * 0.001953125f;
    if (exp == 15u && man == 7u) return 448.0f;
    return __uint_as_float(((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ float sr3_e2m1_to_f32(const uint32_t nib) {
    const uint32_t exp = (nib >> 1) & 3u;
    const uint32_t man = nib & 1u;
    const uint32_t mag = (exp == 0u) ? (man * 0x3F000000u) : (((126u + exp) << 23) | (man << 22));
    return __uint_as_float(mag | ((nib & 8u) ? 0x80000000u : 0u));
}

__device__ __forceinline__ uint32_t sr3_pk2(const float lo, const float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t dst = 0u;
    asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }"
        : "=r"(dst) : "f"(hi), "f"(lo));
    return dst;
#else
    (void)lo;
    (void)hi;
    return 0u;
#endif
}

__device__ __forceinline__ uint64_t sr3_evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 sr3_ld4(const uint4* ptr, const uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 out;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(ptr), "l"(pol));
    return out;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ void sr3_mma_mxf4(
    float (&acc)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1, const uint32_t sfa, const uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const uint16_t zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col."
        "f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(zero), "h"(zero), "r"(sfb), "h"(zero), "h"(zero));
#else
    (void)acc; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void sr3_load_lut_fused(
    uint32_t* s_lut, uint8_t* s_pal, const uint8_t* __restrict__ blob, const int tid
) {
    const uint32_t flags = __ldg(reinterpret_cast<const uint32_t*>(blob + 32));
    s_pal[tid] = (flags & kSr3FlagPalU8) ? (__ldg(blob + kSr3PalOff + tid) & 0x7Fu) : static_cast<uint8_t>(tid & 0x7F);
    if (s_pal[tid] == 0x7Fu) s_pal[tid] = 0u;
    __syncthreads();

    const uint32_t* g_lut = reinterpret_cast<const uint32_t*>(blob + kSr3LutOff);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 128;
        const uint32_t entry = __ldg(g_lut + idx);
        s_lut[idx] = (entry & ~0x7Fu) | static_cast<uint32_t>(s_pal[entry & 0x7Fu]);
    }
}

__device__ __forceinline__ uint32_t sr3_decode_sfb(
    const uint32_t* __restrict__ s_lut, const uint16_t* __restrict__ rans_base,
    uint32_t& state, uint32_t& pos, const uint32_t lane_lt, const uint32_t lane_t
) {
    const uint32_t entry = s_lut[state & (kSrRansM - 1u)];
    state = ((entry >> 7) & 0x7FFu) * (state >> 10) + (entry >> 18);
    const bool need = (state < kSrRansL);
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
    if (need) {
        state = (state << 16) | static_cast<uint32_t>(__ldg(rans_base + pos + static_cast<uint32_t>(__popc(mask & lane_lt))));
    }
    pos += static_cast<uint32_t>(__popc(mask));
    uint32_t packed = entry & 0x7Fu;
    const uint32_t peer1 = __shfl_xor_sync(0xFFFFFFFFu, packed, 1);
    packed = (lane_t & 1u) ? ((packed << 8) | peer1) : (packed | (peer1 << 8));
    const uint32_t peer2 = __shfl_xor_sync(0xFFFFFFFFu, packed, 2);
    return (lane_t & 2u) ? ((packed << 16) | peer2) : (packed | (peer2 << 16));
}

template <int MT>
__device__ __forceinline__ void sr3_step_k(
    float (&acc)[MT][4], const uint4 weight, const uint32_t sfb0, const uint32_t sfb1,
    const int step, const int num_m, const int k_bytes, const int groups,
    const int gid, const int lane_t, const int lane,
    const uint8_t* __restrict__ xa0, const uint8_t* __restrict__ xsa0,
    const uint8_t* __restrict__ xa1, const uint8_t* __restrict__ xsa1
) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const uint32_t b0 = (ks == 0) ? weight.x : weight.z;
        const uint32_t b1 = (ks == 0) ? weight.y : weight.w;
        const uint32_t sfb = (ks == 0) ? sfb0 : sfb1;
        const int kb = step * 2 + ks;
        const int w0 = kb * 8 + lane_t;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r0 = mt * 16 + gid;
            const int r1 = r0 + 8;
            const int t0 = (r0 < num_m) ? r0 : (num_m - 1);
            const int t1 = (r1 < num_m) ? r1 : (num_m - 1);
            const int ts = (lane & 1) ? t1 : t0;
            const uint32_t* ap0 = reinterpret_cast<const uint32_t*>(xa0 + static_cast<size_t>(t0) * k_bytes);
            const uint32_t* ap1 = reinterpret_cast<const uint32_t*>(xa0 + static_cast<size_t>(t1) * k_bytes);
            sr3_mma_mxf4(acc[mt], ap0[w0], ap1[w0], ap0[w0 + 4], ap1[w0 + 4], b0, b1,
                         reinterpret_cast<const uint32_t*>(xsa0 + static_cast<size_t>(ts) * groups)[kb], sfb);
            const uint32_t* bp0 = reinterpret_cast<const uint32_t*>(xa1 + static_cast<size_t>(t0) * k_bytes);
            const uint32_t* bp1 = reinterpret_cast<const uint32_t*>(xa1 + static_cast<size_t>(t1) * k_bytes);
            sr3_mma_mxf4(acc[mt], bp0[w0], bp1[w0], bp0[w0 + 4], bp1[w0 + 4], b0, b1,
                         reinterpret_cast<const uint32_t*>(xsa1 + static_cast<size_t>(ts) * groups)[kb], sfb);
        }
    }
}

__device__ __forceinline__ void sr3_emit_c4(
    const size_t row, const size_t c4, const float4 val, const int cols,
    const float gs, const float inv_gs,
    uint8_t* __restrict__ xa0, uint8_t* __restrict__ xsa0,
    uint8_t* __restrict__ xa1, uint8_t* __restrict__ xsa1
) {
    const unsigned lm = __activemask();
    float gm = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
    gm = fmaxf(gm, __shfl_xor_sync(lm, gm, 1));
    gm = fmaxf(gm, __shfl_xor_sync(lm, gm, 2));
    uint8_t sb0 = (gm > 0.0f) ? static_cast<uint8_t>(__nv_cvt_float_to_fp8((gm / 6.0f) * inv_gs, __NV_SATFINITE, __NV_E4M3)) : 0u;
    if (gm > 0.0f && sb0 == 0u) sb0 = 1u;
    const float st0 = (gm > 0.0f) ? (sr3_e4m3_to_f32(sb0) * gs) : 0.0f;
    const float iv0 = (st0 > 0.0f) ? (1.0f / st0) : 0.0f;
    const uint32_t p01 = (gm > 0.0f) ? sr3_pk2(val.x * iv0, val.y * iv0) : 0u;
    const uint32_t p23 = (gm > 0.0f) ? sr3_pk2(val.z * iv0, val.w * iv0) : 0u;
    const uint32_t half0 = (p01 & 0xFFu) | ((p23 & 0xFFu) << 8);
    const uint32_t w0 = half0 | (__shfl_xor_sync(lm, half0, 1) << 16);
    const uint32_t w1 = __shfl_xor_sync(lm, w0, 2);
    const size_t gi = row * static_cast<size_t>(cols >> 4) + (c4 >> 2);
    if ((c4 & 3u) == 0u) {
        const uint8_t s0 = sb0 & 0x7Fu;
        xsa0[gi] = (s0 == 0x7Fu) ? 0u : s0;
        *reinterpret_cast<uint2*>(xa0 + gi * 8u) = make_uint2(w0, w1);
    }

    const float r0 = val.x - st0 * sr3_e2m1_to_f32(p01 & 0xFu);
    const float r1 = val.y - st0 * sr3_e2m1_to_f32((p01 >> 4) & 0xFu);
    const float r2 = val.z - st0 * sr3_e2m1_to_f32(p23 & 0xFu);
    const float r3 = val.w - st0 * sr3_e2m1_to_f32((p23 >> 4) & 0xFu);
    float rm = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
    rm = fmaxf(rm, __shfl_xor_sync(lm, rm, 1));
    rm = fmaxf(rm, __shfl_xor_sync(lm, rm, 2));
    uint8_t sb1 = (rm > 0.0f) ? static_cast<uint8_t>(__nv_cvt_float_to_fp8((rm / 6.0f) * inv_gs, __NV_SATFINITE, __NV_E4M3)) : 0u;
    if (rm > 0.0f && sb1 == 0u) sb1 = 1u;
    const float st1 = (rm > 0.0f) ? (sr3_e4m3_to_f32(sb1) * gs) : 0.0f;
    const float iv1 = (st1 > 0.0f) ? (1.0f / st1) : 0.0f;
    const uint32_t q01 = (rm > 0.0f) ? sr3_pk2(r0 * iv1, r1 * iv1) : 0u;
    const uint32_t q23 = (rm > 0.0f) ? sr3_pk2(r2 * iv1, r3 * iv1) : 0u;
    const uint32_t half1 = (q01 & 0xFFu) | ((q23 & 0xFFu) << 8);
    const uint32_t w0_2 = half1 | (__shfl_xor_sync(lm, half1, 1) << 16);
    const uint32_t w1_2 = __shfl_xor_sync(lm, w0_2, 2);
    if ((c4 & 3u) == 0u) {
        const uint8_t s1 = sb1 & 0x7Fu;
        xsa1[gi] = (s1 == 0x7Fu) ? 0u : s1;
        *reinterpret_cast<uint2*>(xa1 + gi * 8u) = make_uint2(w0_2, w1_2);
    }
}

template <bool INPUT_BF16>
__global__ void __launch_bounds__(256) sr3_quant_x_kernel(
    const void* __restrict__ x_src, const int cols, const int num_m,
    uint8_t* __restrict__ xa0, uint8_t* __restrict__ xsa0,
    uint8_t* __restrict__ xa1, uint8_t* __restrict__ xsa1, float* __restrict__ xgs
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= static_cast<size_t>(num_m)) return;

    __shared__ float s_warp[8];
    __shared__ float s_gs;
    const size_t g4 = static_cast<size_t>(cols) >> 2;
    const size_t tid = static_cast<size_t>(threadIdx.x);
    auto load4 = [&](const size_t c4) -> float4 {
        if constexpr (INPUT_BF16) {
            const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(x_src) + row * cols + c4 * 4u);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            return make_float4(a.x, a.y, b.x, b.y);
        } else {
            return reinterpret_cast<const float4*>(static_cast<const float*>(x_src) + row * cols)[c4];
        }
    };

    float rmax = 0.0f;
    for (size_t c4 = tid; c4 < g4; c4 += 256u) {
        const float4 v = load4(c4);
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    if ((tid & 31u) == 0u) s_warp[tid >> 5] = rmax;
    __syncthreads();
    if (tid == 0u) {
        float mx = 0.0f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_warp[w]);
        s_gs = (mx > 0.0f) ? (mx / (6.0f * 448.0f)) : 1.0f;
        xgs[row] = s_gs;
    }
    __syncthreads();
    const float gs = s_gs;
    const float inv_gs = 1.0f / gs;
    for (size_t c4 = tid; c4 < g4; c4 += 256u) {
        sr3_emit_c4(row, c4, load4(c4), cols, gs, inv_gs, xa0, xsa0, xa1, xsa1);
    }
}

__global__ void __launch_bounds__(128) sr3_pack_codes_kernel(
    const uint8_t* __restrict__ codes, uint4* __restrict__ out_tiles, const int num_n, const int num_k
) {
    const int step = static_cast<int>(blockIdx.x);
    const int nb = static_cast<int>(blockIdx.y);
    const int k_steps = num_k >> 7;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lane_t = lane & 3;
    uint4* tile = out_tiles + (static_cast<size_t>(nb) * k_steps + step) * 128u;
    const int gn = nb * 32 + warp * 8 + gid;
    if (gn < num_n) {
        const uint8_t* row = codes + static_cast<size_t>(gn) * (num_k >> 1) + static_cast<size_t>(step) * 64u;
        tile[tid] = make_uint4(
            *reinterpret_cast<const uint32_t*>(row + lane_t * 4),
            *reinterpret_cast<const uint32_t*>(row + 16 + lane_t * 4),
            *reinterpret_cast<const uint32_t*>(row + 32 + lane_t * 4),
            *reinterpret_cast<const uint32_t*>(row + 48 + lane_t * 4)
        );
    } else {
        tile[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
}

__global__ void __launch_bounds__(128) sr3_decode_scales_kernel(
    const int num_n, const int num_k, const uint8_t* __restrict__ blob, uint8_t* __restrict__ out_idx
) {
    __shared__ __align__(16) uint32_t s_lut[kSrRansM];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lane_t = lane & 3;
    const int nb = static_cast<int>(blockIdx.x);
    const int ks = static_cast<int>(blockIdx.y);
    const uint32_t k_splits = __ldg(reinterpret_cast<const uint32_t*>(blob + 16));
    const uint32_t rans_off = __ldg(reinterpret_cast<const uint32_t*>(blob + 28));
    const size_t num_sub = static_cast<size_t>(num_n / kSr3RowsPerWarp) * static_cast<size_t>(k_splits);
    const size_t states_off = sr_align16(kSr3MetaOff + num_sub * 8u);
    const uint32_t* off_tbl = reinterpret_cast<const uint32_t*>(blob + kSr3MetaOff);
    const uint32_t* len_tbl = off_tbl + num_sub;
    const int k_steps_stream = (num_k >> 7) / static_cast<int>(k_splits);
    const int groups = num_k >> 4;
    const size_t sub_id = static_cast<size_t>(nb * kSr3Warps + warp) * static_cast<size_t>(k_splits) + static_cast<size_t>(ks);

#pragma unroll
    for (int i = 0; i < 8; ++i) s_lut[tid + i * 128] = __ldg(reinterpret_cast<const uint32_t*>(blob + kSr3LutOff) + tid + i * 128);
    __syncthreads();

    uint32_t state = __ldg(reinterpret_cast<const uint32_t*>(blob + states_off + sub_id * kSr3WarpStateBytes) + lane);
    const uint16_t* words = reinterpret_cast<const uint16_t*>(blob + rans_off + __ldg(off_tbl + sub_id));
    const uint32_t wc = __ldg(len_tbl + sub_id);
    const uint32_t lane_lt = (1u << lane) - 1u;
    uint32_t pos = 0u;
    const int row = nb * kSr3TileN + warp * kSr3RowsPerWarp + gid;
    const int g_base0 = ks * k_steps_stream * 8;
    for (int step = 0; step < k_steps_stream; ++step) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const uint32_t entry = s_lut[state & (kSrRansM - 1u)];
            state = ((entry >> 7) & 0x7FFu) * (state >> 10) + (entry >> 18);
            const bool need = (state < kSrRansL);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
            const uint32_t idx = pos + static_cast<uint32_t>(__popc(mask & lane_lt));
            if (need && idx < wc) state = (state << 16) | static_cast<uint32_t>(__ldg(words + idx));
            pos += static_cast<uint32_t>(__popc(mask));
            out_idx[static_cast<size_t>(row) * groups + g_base0 + step * 8 + kh * 4 + lane_t] = static_cast<uint8_t>(entry & 0x7Fu);
        }
    }
}

}  // namespace

#endif  // SRANS_MXF4_HELPERS_CUH
