// SPDX-License-Identifier: Apache-2.0
// Native SM121a mxf4nvf4 block-scaled FP4 small-M GEMM & fused SwiGLU with
// lossless 15-entry register PRMT palette + per-row escape stream (Pal4+Esc)
// packed into 136-uint4 (128 code + 8 nibble-scale) tiles: 0 SMEM, 0 barriers.
#ifndef SRANS_P4E136_CUH
#define SRANS_P4E136_CUH

#include "srans_mxf4_helpers.cuh"

namespace {

constexpr uint32_t kSr4Version = 4u;
constexpr int kSr4TileU4 = 136;

__device__ __forceinline__ uint32_t sr4_ld_u32(const uint32_t* ptr, const uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t val = 0u;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;\n"
        : "=r"(val) : "l"(ptr), "l"(pol));
    return val;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 sr4_ld_u4_nc(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 out;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t sr4_has_esc(const uint32_t packed) {
    const uint32_t pair = packed & (packed >> 1);
    return pair & (pair >> 2) & 0x11111111u;
}

__device__ __forceinline__ uint32_t sr4_decode4(
    const uint32_t nibs, const uint32_t p0, const uint32_t p1, const uint32_t p2, const uint32_t p3
) {
#if defined(__CUDA_ARCH__)
    // Default PTX prmt.b32 replicates bit 7 when selector bit 3 is 1.
    // Sanitized ue4m3 scale bytes in pal[0..14] have bit 7 == 0 and pal[15] == 0,
    // so unselected lanes evaluate to 0x00 and combine via one OR with zero mask.
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(p0), "r"(p1), "r"(nibs));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(p2), "r"(p3), "r"(nibs ^ 0x8888u));
    return lo | hi;
#else
    const uint32_t sel = nibs & 0x7777u;
    const uint32_t lo = __byte_perm(p0, p1, sel);
    const uint32_t hi = __byte_perm(p2, p3, sel);
    const uint32_t mask = ((nibs & 0x8u) ? 0x000000FFu : 0u)
        | ((nibs & 0x80u) ? 0x0000FF00u : 0u)
        | ((nibs & 0x800u) ? 0x00FF0000u : 0u)
        | ((nibs & 0x8000u) ? 0xFF000000u : 0u);
    return (lo & ~mask) | (hi & mask);
#endif
}

__device__ __forceinline__ void sr4_apply_esc(
    const uint32_t esc_mask, const uint8_t* __restrict__ esc_bytes,
    uint32_t& pos, uint32_t& sfb0, uint32_t& sfb1
) {
    if ((esc_mask & 0xFFFFu) != 0u) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if ((esc_mask & (1u << (i * 4))) != 0u) sfb0 |= static_cast<uint32_t>(__ldg(esc_bytes + pos++)) << (i * 8);
    }
    if ((esc_mask >> 16) != 0u) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if ((esc_mask & (1u << (16 + i * 4))) != 0u) sfb1 |= static_cast<uint32_t>(__ldg(esc_bytes + pos++)) << (i * 8);
    }
}

__device__ __forceinline__ void sr4_decode_row(
    const uint32_t packed, const uint4 pal, const uint8_t* __restrict__ esc_bytes,
    uint32_t& esc_pos, uint32_t& sfb0, uint32_t& sfb1
) {
    sfb0 = sr4_decode4(packed & 0xFFFFu, pal.x, pal.y, pal.z, pal.w);
    sfb1 = sr4_decode4(packed >> 16, pal.x, pal.y, pal.z, pal.w);
    const uint32_t esc_mask = sr4_has_esc(packed);
    if (__any_sync(0xFFFFFFFFu, esc_mask != 0u) && esc_mask != 0u) {
        uint32_t pos = esc_pos;
        sr4_apply_esc(esc_mask, esc_bytes, pos, sfb0, sfb1);
        esc_pos = pos;
    }
}

__device__ __forceinline__ void sr4_decode_warp(
    const uint32_t packed, const uint4 pal, const uint8_t* __restrict__ esc_bytes,
    uint32_t& warp_pos, const int gid, uint32_t& sfb0, uint32_t& sfb1
) {
    sfb0 = sr4_decode4(packed & 0xFFFFu, pal.x, pal.y, pal.z, pal.w);
    sfb1 = sr4_decode4(packed >> 16, pal.x, pal.y, pal.z, pal.w);
    const uint32_t esc_mask = sr4_has_esc(packed);
    if (__any_sync(0xFFFFFFFFu, esc_mask != 0u)) {
        const uint32_t rc = static_cast<uint32_t>(__popc(esc_mask));
        uint32_t incl = rc;
        uint32_t v = __shfl_up_sync(0xFFFFFFFFu, incl, 4);
        if (gid >= 1) incl += v;
        v = __shfl_up_sync(0xFFFFFFFFu, incl, 8);
        if (gid >= 2) incl += v;
        v = __shfl_up_sync(0xFFFFFFFFu, incl, 16);
        if (gid >= 4) incl += v;
        const uint32_t tot = __shfl_sync(0xFFFFFFFFu, incl, 31);
        if (esc_mask != 0u) {
            uint32_t pos = warp_pos + (incl - rc);
            sr4_apply_esc(esc_mask, esc_bytes, pos, sfb0, sfb1);
        }
        warp_pos += tot;
    }
}

__global__ void __launch_bounds__(128) sr4_pack_codes136_kernel(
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
    uint4* tile = out_tiles + (static_cast<size_t>(nb) * k_steps + step) * kSr4TileU4;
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

template <int MT, bool OUT_BF16, bool WARP_ESC>
__global__ void __launch_bounds__(128, (MT <= 2) ? 4 : 2)
sr4_gemm_p4e136_kernel(
    const uint8_t* __restrict__ xa0, const uint8_t* __restrict__ xsa0,
    const uint8_t* __restrict__ xa1, const uint8_t* __restrict__ xsa1,
    const float* __restrict__ xgs, const uint4* __restrict__ tiles136,
    const float scale2, const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc_bytes, const uint4* __restrict__ pal_ptr, const uint4 pal_val,
    void* __restrict__ out_y, const int num_m, const int num_n, const int num_k
) {
    const int nb = static_cast<int>(blockIdx.x);
    const int bn = nb * 32;
    if (bn >= num_n) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lane_t = lane & 3;
    const int sc_off = warp * 8 + gid;
    const int k_steps = num_k >> 7;
    const int k_bytes = num_k >> 1;
    const int groups = num_k >> 4;
    const uint4* tp = tiles136 + static_cast<size_t>(nb) * static_cast<size_t>(k_steps) * kSr4TileU4;
    const uint64_t pol = sr3_evict_first_pol();
    const uint4 pal = WARP_ESC ? sr4_ld_u4_nc(pal_ptr + nb * 4 + warp) : pal_val;
    uint32_t esc_pos = WARP_ESC ? ((bn + warp * 8 < num_n) ? __ldg(esc_off + nb * 4 + warp) : 0u)
                                : ((bn + sc_off < num_n) ? esc_off[bn + sc_off] : 0u);
    float acc[MT][4] = {};
    uint4 cw = (k_steps > 0) ? sr3_ld4(tp + tid, pol) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t cs = (k_steps > 0) ? sr4_ld_u32(reinterpret_cast<const uint32_t*>(tp + 128) + sc_off, pol) : 0u;

    for (int step = 0; step < k_steps; ++step) {
        const int nxt = step + 1;
        const uint4* tpn = tp + static_cast<size_t>(nxt) * kSr4TileU4;
        const uint4 nw = (nxt < k_steps) ? sr3_ld4(tpn + tid, pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t ns = (nxt < k_steps) ? sr4_ld_u32(reinterpret_cast<const uint32_t*>(tpn + 128) + sc_off, pol) : 0u;
        uint32_t sfb0 = 0u, sfb1 = 0u;
        if constexpr (WARP_ESC) sr4_decode_warp(cs, pal, esc_bytes, esc_pos, gid, sfb0, sfb1);
        else sr4_decode_row(cs, pal, esc_bytes, esc_pos, sfb0, sfb1);
        sr3_step_k<MT>(acc, cw, sfb0, sfb1, step, num_m, k_bytes, groups, gid, lane_t, lane, xa0, xsa0, xa1, xsa1);
        cw = nw;
        cs = ns;
    }

    const int c0 = bn + warp * 8 + lane_t * 2;
    const int c1 = c0 + 1;
    if (c0 >= num_n) return;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        const float gs0 = (r0 < num_m ? xgs[r0] : 0.0f) * scale2;
        const float gs1 = (r1 < num_m ? xgs[r1] : 0.0f) * scale2;
        auto emit = [&](const int row, const int col, const float val) {
            if (row < num_m && col < num_n) {
                const size_t idx = static_cast<size_t>(row) * num_n + col;
                if constexpr (OUT_BF16) reinterpret_cast<__nv_bfloat16*>(out_y)[idx] = __float2bfloat16_rn(val);
                else reinterpret_cast<float*>(out_y)[idx] = val;
            }
        };
        emit(r0, c0, acc[mt][0] * gs0);
        emit(r0, c1, acc[mt][1] * gs0);
        emit(r1, c0, acc[mt][2] * gs1);
        emit(r1, c1, acc[mt][3] * gs1);
    }
}

template <int MT, bool OUT_BF16, bool WARP_ESC>
__global__ void __launch_bounds__(128, (MT <= 2) ? 4 : 2)
sr4_swiglu_p4e136_kernel(
    const uint8_t* __restrict__ xa0, const uint8_t* __restrict__ xsa0,
    const uint8_t* __restrict__ xa1, const uint8_t* __restrict__ xsa1,
    const float* __restrict__ xgs,
    const uint4* __restrict__ g_tiles, const float g_s2, const uint32_t* __restrict__ g_eo,
    const uint8_t* __restrict__ g_eb, const uint4* __restrict__ g_pal_ptr, const uint4 g_pal_val,
    const uint4* __restrict__ u_tiles, const float u_s2, const uint32_t* __restrict__ u_eo,
    const uint8_t* __restrict__ u_eb, const uint4* __restrict__ u_pal_ptr, const uint4 u_pal_val,
    void* __restrict__ out_y, const int num_m, const int num_n, const int num_k
) {
    const int nb = static_cast<int>(blockIdx.x);
    const int bn = nb * 32;
    if (bn >= num_n) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lane_t = lane & 3;
    const int sc_off = warp * 8 + gid;
    const int k_steps = num_k >> 7;
    const int k_bytes = num_k >> 1;
    const int groups = num_k >> 4;
    const uint4* gtp = g_tiles + static_cast<size_t>(nb) * static_cast<size_t>(k_steps) * kSr4TileU4;
    const uint4* utp = u_tiles + static_cast<size_t>(nb) * static_cast<size_t>(k_steps) * kSr4TileU4;
    const uint64_t pol = sr3_evict_first_pol();
    const uint4 g_pal = WARP_ESC ? sr4_ld_u4_nc(g_pal_ptr + nb * 4 + warp) : g_pal_val;
    const uint4 u_pal = WARP_ESC ? sr4_ld_u4_nc(u_pal_ptr + nb * 4 + warp) : u_pal_val;
    uint32_t g_ep = WARP_ESC ? ((bn + warp * 8 < num_n) ? __ldg(g_eo + nb * 4 + warp) : 0u)
                             : ((bn + sc_off < num_n) ? g_eo[bn + sc_off] : 0u);
    uint32_t u_ep = WARP_ESC ? ((bn + warp * 8 < num_n) ? __ldg(u_eo + nb * 4 + warp) : 0u)
                             : ((bn + sc_off < num_n) ? u_eo[bn + sc_off] : 0u);
    float acc_g[MT][4] = {};
    float acc_u[MT][4] = {};
    uint4 gw = (k_steps > 0) ? sr3_ld4(gtp + tid, pol) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t gc = (k_steps > 0) ? sr4_ld_u32(reinterpret_cast<const uint32_t*>(gtp + 128) + sc_off, pol) : 0u;

    for (int step = 0; step < k_steps; ++step) {
        const uint4* ust = utp + static_cast<size_t>(step) * kSr4TileU4;
        const uint4 uw = sr3_ld4(ust + tid, pol);
        const uint32_t uc = sr4_ld_u32(reinterpret_cast<const uint32_t*>(ust + 128) + sc_off, pol);
        uint32_t gs0 = 0u, gs1 = 0u, us0 = 0u, us1 = 0u;
        if constexpr (WARP_ESC) sr4_decode_warp(gc, g_pal, g_eb, g_ep, gid, gs0, gs1);
        else sr4_decode_row(gc, g_pal, g_eb, g_ep, gs0, gs1);
        sr3_step_k<MT>(acc_g, gw, gs0, gs1, step, num_m, k_bytes, groups, gid, lane_t, lane, xa0, xsa0, xa1, xsa1);
        const int nxt = step + 1;
        if (nxt < k_steps) {
            const uint4* gpn = gtp + static_cast<size_t>(nxt) * kSr4TileU4;
            gw = sr3_ld4(gpn + tid, pol);
            gc = sr4_ld_u32(reinterpret_cast<const uint32_t*>(gpn + 128) + sc_off, pol);
        }
        if constexpr (WARP_ESC) sr4_decode_warp(uc, u_pal, u_eb, u_ep, gid, us0, us1);
        else sr4_decode_row(uc, u_pal, u_eb, u_ep, us0, us1);
        sr3_step_k<MT>(acc_u, uw, us0, us1, step, num_m, k_bytes, groups, gid, lane_t, lane, xa0, xsa0, xa1, xsa1);
    }

    const int c0 = bn + warp * 8 + lane_t * 2;
    const int c1 = c0 + 1;
    if (c0 >= num_n) return;
    auto silu_mul = [](const float g, const float u) { return (g / (1.0f + __expf(-g))) * u; };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        const float x0 = (r0 < num_m) ? xgs[r0] : 0.0f;
        const float x1 = (r1 < num_m) ? xgs[r1] : 0.0f;
        auto emit = [&](const int row, const int col, const float val) {
            if (row < num_m && col < num_n) {
                const size_t idx = static_cast<size_t>(row) * num_n + col;
                if constexpr (OUT_BF16) reinterpret_cast<__nv_bfloat16*>(out_y)[idx] = __float2bfloat16_rn(val);
                else reinterpret_cast<float*>(out_y)[idx] = val;
            }
        };
        emit(r0, c0, silu_mul(acc_g[mt][0] * x0 * g_s2, acc_u[mt][0] * x0 * u_s2));
        emit(r0, c1, silu_mul(acc_g[mt][1] * x0 * g_s2, acc_u[mt][1] * x0 * u_s2));
        emit(r1, c0, silu_mul(acc_g[mt][2] * x1 * g_s2, acc_u[mt][2] * x1 * u_s2));
        emit(r1, c1, silu_mul(acc_g[mt][3] * x1 * g_s2, acc_u[mt][3] * x1 * u_s2));
    }
}

}  // namespace

extern "C" int srans_nvfp4_p4e_pack_codes136_cuda_launch(
    const uint8_t* codes, uint4* out_tiles136, const int num_n, const int num_k, const cudaStream_t stream
) {
    if (codes == nullptr || out_tiles136 == nullptr || num_n <= 0 || num_k <= 0 || (num_k & 127) != 0) return -1;
    const dim3 grid(static_cast<unsigned>(num_k >> 7), static_cast<unsigned>((num_n + 31) / 32));
    sr4_pack_codes136_kernel<<<grid, 128, 0, stream>>>(codes, out_tiles136, num_n, num_k);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int srans_nvfp4_p4e_gemm_mxf4_cuda_launch(
    const uint8_t* xa0, const uint8_t* xsa0, const uint8_t* xa1, const uint8_t* xsa1,
    const float* xgs, const uint4* tiles136, const float scale2,
    const uint32_t* esc_off, const uint8_t* esc_bytes, const uint32_t* pal4,
    void* out_y, const int num_m, const int num_n, const int num_k, const int out_bf16, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > 32 || num_n <= 0 || num_k <= 0 || (num_k & 127) != 0 || pal4 == nullptr) return -1;
    const uint4 pal = make_uint4(pal4[0], pal4[1], pal4[2], pal4[3]);
    const unsigned grid_x = static_cast<unsigned>((num_n + 31) / 32);
    if (out_bf16) {
        if (num_m <= 16) sr4_gemm_p4e136_kernel<1, true, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, tiles136, scale2, esc_off, esc_bytes, nullptr, pal, out_y, num_m, num_n, num_k);
        else sr4_gemm_p4e136_kernel<2, true, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, tiles136, scale2, esc_off, esc_bytes, nullptr, pal, out_y, num_m, num_n, num_k);
    } else {
        if (num_m <= 16) sr4_gemm_p4e136_kernel<1, false, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, tiles136, scale2, esc_off, esc_bytes, nullptr, pal, out_y, num_m, num_n, num_k);
        else sr4_gemm_p4e136_kernel<2, false, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, tiles136, scale2, esc_off, esc_bytes, nullptr, pal, out_y, num_m, num_n, num_k);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int srans_nvfp4_p4e_warp_gemm_mxf4_cuda_launch(
    const uint8_t* xa0, const uint8_t* xsa0, const uint8_t* xa1, const uint8_t* xsa1,
    const float* xgs, const uint4* tiles136, const float scale2,
    const uint32_t* esc_off_w8, const uint8_t* esc_bytes, const uint4* pal_w8,
    void* out_y, const int num_m, const int num_n, const int num_k, const int out_bf16, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > 32 || num_n <= 0 || num_k <= 0 || (num_k & 127) != 0 || pal_w8 == nullptr) return -1;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const unsigned grid_x = static_cast<unsigned>((num_n + 31) / 32);
    if (out_bf16) {
        if (num_m <= 16) sr4_gemm_p4e136_kernel<1, true, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, tiles136, scale2, esc_off_w8, esc_bytes, pal_w8, zero, out_y, num_m, num_n, num_k);
        else sr4_gemm_p4e136_kernel<2, true, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, tiles136, scale2, esc_off_w8, esc_bytes, pal_w8, zero, out_y, num_m, num_n, num_k);
    } else {
        if (num_m <= 16) sr4_gemm_p4e136_kernel<1, false, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, tiles136, scale2, esc_off_w8, esc_bytes, pal_w8, zero, out_y, num_m, num_n, num_k);
        else sr4_gemm_p4e136_kernel<2, false, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, tiles136, scale2, esc_off_w8, esc_bytes, pal_w8, zero, out_y, num_m, num_n, num_k);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int srans_nvfp4_p4e_swiglu_mxf4_cuda_launch(
    const uint8_t* xa0, const uint8_t* xsa0, const uint8_t* xa1, const uint8_t* xsa1,
    const float* xgs,
    const uint4* g_tiles, const float g_s2, const uint32_t* g_eo, const uint8_t* g_eb, const uint32_t* g_pal4,
    const uint4* u_tiles, const float u_s2, const uint32_t* u_eo, const uint8_t* u_eb, const uint32_t* u_pal4,
    void* out_y, const int num_m, const int num_n, const int num_k, const int out_bf16, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > 32 || num_n <= 0 || num_k <= 0 || (num_k & 127) != 0 || g_pal4 == nullptr || u_pal4 == nullptr) return -1;
    const uint4 g_pal = make_uint4(g_pal4[0], g_pal4[1], g_pal4[2], g_pal4[3]);
    const uint4 u_pal = make_uint4(u_pal4[0], u_pal4[1], u_pal4[2], u_pal4[3]);
    const unsigned grid_x = static_cast<unsigned>((num_n + 31) / 32);
    if (out_bf16) {
        if (num_m <= 16) sr4_swiglu_p4e136_kernel<1, true, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_eo, g_eb, nullptr, g_pal, u_tiles, u_s2, u_eo, u_eb, nullptr, u_pal, out_y, num_m, num_n, num_k);
        else sr4_swiglu_p4e136_kernel<2, true, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_eo, g_eb, nullptr, g_pal, u_tiles, u_s2, u_eo, u_eb, nullptr, u_pal, out_y, num_m, num_n, num_k);
    } else {
        if (num_m <= 16) sr4_swiglu_p4e136_kernel<1, false, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_eo, g_eb, nullptr, g_pal, u_tiles, u_s2, u_eo, u_eb, nullptr, u_pal, out_y, num_m, num_n, num_k);
        else sr4_swiglu_p4e136_kernel<2, false, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_eo, g_eb, nullptr, g_pal, u_tiles, u_s2, u_eo, u_eb, nullptr, u_pal, out_y, num_m, num_n, num_k);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int srans_nvfp4_p4e_warp_swiglu_mxf4_cuda_launch(
    const uint8_t* xa0, const uint8_t* xsa0, const uint8_t* xa1, const uint8_t* xsa1,
    const float* xgs,
    const uint4* g_tiles, const float g_s2, const uint32_t* g_eo_w8, const uint8_t* g_eb, const uint4* g_pal_w8,
    const uint4* u_tiles, const float u_s2, const uint32_t* u_eo_w8, const uint8_t* u_eb, const uint4* u_pal_w8,
    void* out_y, const int num_m, const int num_n, const int num_k, const int out_bf16, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > 32 || num_n <= 0 || num_k <= 0 || (num_k & 127) != 0 || g_pal_w8 == nullptr || u_pal_w8 == nullptr) return -1;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const unsigned grid_x = static_cast<unsigned>((num_n + 31) / 32);
    if (out_bf16) {
        if (num_m <= 16) sr4_swiglu_p4e136_kernel<1, true, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_eo_w8, g_eb, g_pal_w8, zero, u_tiles, u_s2, u_eo_w8, u_eb, u_pal_w8, zero, out_y, num_m, num_n, num_k);
        else sr4_swiglu_p4e136_kernel<2, true, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_eo_w8, g_eb, g_pal_w8, zero, u_tiles, u_s2, u_eo_w8, u_eb, u_pal_w8, zero, out_y, num_m, num_n, num_k);
    } else {
        if (num_m <= 16) sr4_swiglu_p4e136_kernel<1, false, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_eo_w8, g_eb, g_pal_w8, zero, u_tiles, u_s2, u_eo_w8, u_eb, u_pal_w8, zero, out_y, num_m, num_n, num_k);
        else sr4_swiglu_p4e136_kernel<2, false, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_eo_w8, g_eb, g_pal_w8, zero, u_tiles, u_s2, u_eo_w8, u_eb, u_pal_w8, zero, out_y, num_m, num_n, num_k);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

#endif  // SRANS_P4E136_CUH
