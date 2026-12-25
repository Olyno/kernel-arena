// SPDX-License-Identifier: Apache-2.0
// Native SM121a mxf4nvf4 small-M GEMM & fused SwiGLU kernels for SR_VERSION=3.
// Separate from srans_mxf4_helpers.cuh to keep each header concise and readable.
#ifndef SRANS_MXF4_KERNELS_CUH
#define SRANS_MXF4_KERNELS_CUH

#include "srans_mxf4_helpers.cuh"

namespace {

template <int MT, bool OUT_BF16>
__global__ void __launch_bounds__(128, (MT <= 2) ? 4 : 2)
sr3_gemm_mxf4_kernel(
    const uint8_t* __restrict__ xa0, const uint8_t* __restrict__ xsa0,
    const uint8_t* __restrict__ xa1, const uint8_t* __restrict__ xsa1,
    const float* __restrict__ xgs, const uint4* __restrict__ w_tiles,
    const float scale2, const uint8_t* __restrict__ blob,
    void* __restrict__ out_y, const int num_m, const int num_n, const int num_k
) {
    __shared__ __align__(16) uint32_t s_lut[kSrRansM];
    __shared__ __align__(16) uint8_t s_pal[kSr3MaxSyms];

    const int nb = static_cast<int>(blockIdx.x);
    const int bn = nb * kSr3TileN;
    if (bn >= num_n) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lane_t = lane & 3;
    const int k_steps = num_k >> 7;
    const int k_bytes = num_k >> 1;
    const int groups = num_k >> 4;
    const size_t num_sub = static_cast<size_t>(num_n / kSr3RowsPerWarp);
    const size_t sub_id = static_cast<size_t>(nb * kSr3Warps + warp);
    const uint32_t rans_off = __ldg(reinterpret_cast<const uint32_t*>(blob + 28));
    const size_t states_off = sr_align16(kSr3MetaOff + num_sub * 8u);
    const uint32_t byte_off = __ldg(reinterpret_cast<const uint32_t*>(blob + kSr3MetaOff) + sub_id);
    const uint16_t* rans_base = reinterpret_cast<const uint16_t*>(blob + rans_off);
    uint32_t state = __ldg(reinterpret_cast<const uint32_t*>(blob + states_off + sub_id * kSr3WarpStateBytes) + lane);
    uint32_t pos = byte_off >> 1;
    const uint32_t lane_lt = (1u << lane) - 1u;

    sr3_load_lut_fused(s_lut, s_pal, blob, tid);
    __syncthreads();

    const uint4* tp = w_tiles + static_cast<size_t>(nb) * static_cast<size_t>(k_steps) * 128u;
    const uint64_t pol = sr3_evict_first_pol();
    float acc[MT][4] = {};
    uint4 cw = (k_steps > 0) ? sr3_ld4(tp + tid, pol) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfb0 = (k_steps > 0) ? sr3_decode_sfb(s_lut, rans_base, state, pos, lane_lt, static_cast<uint32_t>(lane_t)) : 0u;
    uint32_t sfb1 = (k_steps > 0) ? sr3_decode_sfb(s_lut, rans_base, state, pos, lane_lt, static_cast<uint32_t>(lane_t)) : 0u;

    for (int step = 0; step < k_steps; ++step) {
        const int nxt = step + 1;
        const uint4 nw = (nxt < k_steps) ? sr3_ld4(tp + static_cast<size_t>(nxt) * 128u + tid, pol) : make_uint4(0u, 0u, 0u, 0u);
        sr3_step_k<MT>(acc, cw, sfb0, sfb1, step, num_m, k_bytes, groups, gid, lane_t, lane, xa0, xsa0, xa1, xsa1);
        if (nxt < k_steps) {
            sfb0 = sr3_decode_sfb(s_lut, rans_base, state, pos, lane_lt, static_cast<uint32_t>(lane_t));
            sfb1 = sr3_decode_sfb(s_lut, rans_base, state, pos, lane_lt, static_cast<uint32_t>(lane_t));
        }
        cw = nw;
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

template <int MT, bool OUT_BF16>
__global__ void __launch_bounds__(128, (MT <= 2) ? 4 : 2)
sr3_swiglu_mxf4_kernel(
    const uint8_t* __restrict__ xa0, const uint8_t* __restrict__ xsa0,
    const uint8_t* __restrict__ xa1, const uint8_t* __restrict__ xsa1,
    const float* __restrict__ xgs,
    const uint4* __restrict__ g_tiles, const float g_s2, const uint8_t* __restrict__ g_blob,
    const uint4* __restrict__ u_tiles, const float u_s2, const uint8_t* __restrict__ u_blob,
    void* __restrict__ out_y, const int num_m, const int num_n, const int num_k
) {
    __shared__ __align__(16) uint32_t s_lut_g[kSrRansM];
    __shared__ __align__(16) uint32_t s_lut_u[kSrRansM];
    __shared__ __align__(16) uint8_t s_pal[kSr3MaxSyms];

    const int nb = static_cast<int>(blockIdx.x);
    const int bn = nb * kSr3TileN;
    if (bn >= num_n) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lane_t = lane & 3;
    const int k_steps = num_k >> 7;
    const int k_bytes = num_k >> 1;
    const int groups = num_k >> 4;
    const size_t num_sub = static_cast<size_t>(num_n / kSr3RowsPerWarp);
    const size_t sub_id = static_cast<size_t>(nb * kSr3Warps + warp);
    const size_t states_off = sr_align16(kSr3MetaOff + num_sub * 8u);
    const uint32_t lane_lt = (1u << lane) - 1u;

    const uint16_t* g_rans = reinterpret_cast<const uint16_t*>(g_blob + __ldg(reinterpret_cast<const uint32_t*>(g_blob + 28)));
    const uint16_t* u_rans = reinterpret_cast<const uint16_t*>(u_blob + __ldg(reinterpret_cast<const uint32_t*>(u_blob + 28)));
    uint32_t g_state = __ldg(reinterpret_cast<const uint32_t*>(g_blob + states_off + sub_id * kSr3WarpStateBytes) + lane);
    uint32_t u_state = __ldg(reinterpret_cast<const uint32_t*>(u_blob + states_off + sub_id * kSr3WarpStateBytes) + lane);
    uint32_t g_pos = __ldg(reinterpret_cast<const uint32_t*>(g_blob + kSr3MetaOff) + sub_id) >> 1;
    uint32_t u_pos = __ldg(reinterpret_cast<const uint32_t*>(u_blob + kSr3MetaOff) + sub_id) >> 1;

    sr3_load_lut_fused(s_lut_g, s_pal, g_blob, tid);
    __syncthreads();
    sr3_load_lut_fused(s_lut_u, s_pal, u_blob, tid);
    __syncthreads();

    const uint4* gtp = g_tiles + static_cast<size_t>(nb) * static_cast<size_t>(k_steps) * 128u;
    const uint4* utp = u_tiles + static_cast<size_t>(nb) * static_cast<size_t>(k_steps) * 128u;
    const uint64_t pol = sr3_evict_first_pol();
    float acc_g[MT][4] = {};
    float acc_u[MT][4] = {};

    uint4 gw = (k_steps > 0) ? sr3_ld4(gtp + tid, pol) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t gs0 = (k_steps > 0) ? sr3_decode_sfb(s_lut_g, g_rans, g_state, g_pos, lane_lt, static_cast<uint32_t>(lane_t)) : 0u;
    uint32_t gs1 = (k_steps > 0) ? sr3_decode_sfb(s_lut_g, g_rans, g_state, g_pos, lane_lt, static_cast<uint32_t>(lane_t)) : 0u;

    for (int step = 0; step < k_steps; ++step) {
        const uint4 uw = sr3_ld4(utp + static_cast<size_t>(step) * 128u + tid, pol);
        const uint32_t us0 = sr3_decode_sfb(s_lut_u, u_rans, u_state, u_pos, lane_lt, static_cast<uint32_t>(lane_t));
        const uint32_t us1 = sr3_decode_sfb(s_lut_u, u_rans, u_state, u_pos, lane_lt, static_cast<uint32_t>(lane_t));
        sr3_step_k<MT>(acc_g, gw, gs0, gs1, step, num_m, k_bytes, groups, gid, lane_t, lane, xa0, xsa0, xa1, xsa1);
        const int nxt = step + 1;
        if (nxt < k_steps) {
            gw = sr3_ld4(gtp + static_cast<size_t>(nxt) * 128u + tid, pol);
            gs0 = sr3_decode_sfb(s_lut_g, g_rans, g_state, g_pos, lane_lt, static_cast<uint32_t>(lane_t));
            gs1 = sr3_decode_sfb(s_lut_g, g_rans, g_state, g_pos, lane_lt, static_cast<uint32_t>(lane_t));
        }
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
        const float sg0 = x0 * g_s2, su0 = x0 * u_s2;
        const float sg1 = x1 * g_s2, su1 = x1 * u_s2;
        auto emit = [&](const int row, const int col, const float val) {
            if (row < num_m && col < num_n) {
                const size_t idx = static_cast<size_t>(row) * num_n + col;
                if constexpr (OUT_BF16) reinterpret_cast<__nv_bfloat16*>(out_y)[idx] = __float2bfloat16_rn(val);
                else reinterpret_cast<float*>(out_y)[idx] = val;
            }
        };
        emit(r0, c0, silu_mul(acc_g[mt][0] * sg0, acc_u[mt][0] * su0));
        emit(r0, c1, silu_mul(acc_g[mt][1] * sg0, acc_u[mt][1] * su0));
        emit(r1, c0, silu_mul(acc_g[mt][2] * sg1, acc_u[mt][2] * su1));
        emit(r1, c1, silu_mul(acc_g[mt][3] * sg1, acc_u[mt][3] * su1));
    }
}

__host__ inline int sr3_probe_blob_host(const int num_n, const int num_k, const uint8_t* blob, uint32_t* k_splits_out) {
    if (blob == nullptr || num_n <= 0 || num_k <= 0 || (num_n % kSr3TileN) != 0 || (num_k % kSrTileK) != 0) return 0;
    uint32_t hdr[8];
    if (cudaMemcpy(hdr, blob, sizeof(hdr), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
    if (
        hdr[0] != kSrMagic || hdr[1] != kSr3Version
        || hdr[2] != static_cast<uint32_t>(num_n) || hdr[3] != static_cast<uint32_t>(num_k)
        || hdr[5] != static_cast<uint32_t>(kSr3TileN) || hdr[6] != static_cast<uint32_t>(kSrTileK)
        || hdr[4] == 0u || hdr[4] > 16u || ((static_cast<uint32_t>(num_k >> 7)) % hdr[4]) != 0u
    ) {
        return 0;
    }
    if (k_splits_out != nullptr) *k_splits_out = hdr[4];
    return 3;
}

}  // namespace

extern "C" int srans_nvfp4_v3_pack_codes_cuda_launch(
    const uint8_t* codes, uint4* out_tiles, const int num_n, const int num_k, const cudaStream_t stream
) {
    if (codes == nullptr || out_tiles == nullptr || num_n <= 0 || num_k <= 0 || (num_k & 127) != 0) return -1;
    const dim3 grid(static_cast<unsigned>(num_k >> 7), static_cast<unsigned>((num_n + 31) / 32));
    sr3_pack_codes_kernel<<<grid, 128, 0, stream>>>(codes, out_tiles, num_n, num_k);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" void srans_nvfp4_v3_quant_bf16_cuda_launch(
    const uint16_t* x_bf16, const int num_m, const int num_k,
    uint8_t* xa0, uint8_t* xsa0, uint8_t* xa1, uint8_t* xsa1, float* xgs, const cudaStream_t stream
) {
    if (x_bf16 == nullptr || num_m <= 0 || num_k <= 0 || (num_k & 127) != 0) return;
    sr3_quant_x_kernel<true><<<static_cast<unsigned>(num_m), 256, 0, stream>>>(
        x_bf16, num_k, num_m, xa0, xsa0, xa1, xsa1, xgs);
}

extern "C" void srans_nvfp4_v3_quant_f32_cuda_launch(
    const float* x_f32, const int num_m, const int num_k,
    uint8_t* xa0, uint8_t* xsa0, uint8_t* xa1, uint8_t* xsa1, float* xgs, const cudaStream_t stream
) {
    if (x_f32 == nullptr || num_m <= 0 || num_k <= 0 || (num_k & 127) != 0) return;
    sr3_quant_x_kernel<false><<<static_cast<unsigned>(num_m), 256, 0, stream>>>(
        x_f32, num_k, num_m, xa0, xsa0, xa1, xsa1, xgs);
}

extern "C" int srans_nvfp4_v3_decode_scales_cuda_launch(
    const int num_n, const int num_k, const uint8_t* srans_blob, uint8_t* scale_idx_out, const cudaStream_t stream
) {
    uint32_t k_splits = 1u;
    if (sr3_probe_blob_host(num_n, num_k, srans_blob, &k_splits) != 3 || scale_idx_out == nullptr) return -1;
    const dim3 grid(static_cast<unsigned>(num_n / kSr3TileN), k_splits);
    sr3_decode_scales_kernel<<<grid, 128, 0, stream>>>(num_n, num_k, srans_blob, scale_idx_out);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int srans_nvfp4_v3_gemm_mxf4_cuda_launch(
    const uint8_t* xa0, const uint8_t* xsa0, const uint8_t* xa1, const uint8_t* xsa1,
    const float* xgs, const uint4* w_tiles, const float scale2, const uint8_t* srans_blob,
    void* out_y, const int num_m, const int num_n, const int num_k, const int out_bf16, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > 32 || num_n <= 0 || num_k <= 0 || (num_n % kSr3TileN) != 0 || (num_k & 127) != 0) return -1;
    const unsigned grid_x = static_cast<unsigned>(num_n / kSr3TileN);
    if (out_bf16) {
        if (num_m <= 16) sr3_gemm_mxf4_kernel<1, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, w_tiles, scale2, srans_blob, out_y, num_m, num_n, num_k);
        else sr3_gemm_mxf4_kernel<2, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, w_tiles, scale2, srans_blob, out_y, num_m, num_n, num_k);
    } else {
        if (num_m <= 16) sr3_gemm_mxf4_kernel<1, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, w_tiles, scale2, srans_blob, out_y, num_m, num_n, num_k);
        else sr3_gemm_mxf4_kernel<2, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, w_tiles, scale2, srans_blob, out_y, num_m, num_n, num_k);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int srans_nvfp4_v3_swiglu_mxf4_cuda_launch(
    const uint8_t* xa0, const uint8_t* xsa0, const uint8_t* xa1, const uint8_t* xsa1,
    const float* xgs,
    const uint4* g_tiles, const float g_s2, const uint8_t* g_blob,
    const uint4* u_tiles, const float u_s2, const uint8_t* u_blob,
    void* out_y, const int num_m, const int num_n, const int num_k, const int out_bf16, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > 32 || num_n <= 0 || num_k <= 0 || (num_n % kSr3TileN) != 0 || (num_k & 127) != 0) return -1;
    const unsigned grid_x = static_cast<unsigned>(num_n / kSr3TileN);
    if (out_bf16) {
        if (num_m <= 16) sr3_swiglu_mxf4_kernel<1, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_blob, u_tiles, u_s2, u_blob, out_y, num_m, num_n, num_k);
        else sr3_swiglu_mxf4_kernel<2, true><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_blob, u_tiles, u_s2, u_blob, out_y, num_m, num_n, num_k);
    } else {
        if (num_m <= 16) sr3_swiglu_mxf4_kernel<1, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_blob, u_tiles, u_s2, u_blob, out_y, num_m, num_n, num_k);
        else sr3_swiglu_mxf4_kernel<2, false><<<grid_x, 128, 0, stream>>>(xa0, xsa0, xa1, xsa1, xgs, g_tiles, g_s2, g_blob, u_tiles, u_s2, u_blob, out_y, num_m, num_n, num_k);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

#endif  // SRANS_MXF4_KERNELS_CUH
