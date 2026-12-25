// SPDX-License-Identifier: Apache-2.0
// Adapted from the B16R v2 exponent-pair rANS BF16 design by Layr Labs.
// SM121a champion: multi-warp CTAs sharing a single 16 KiB rANS LUT, coalesced
// warp-interleaved kNS=4 streams with 512B cp.async.cg double-buffered ring,
// vectorized uint4 sign/mantissa plane, direct register-to-MMA m16n8k16 (0 sW SMEM).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "bf16_rans_helpers.cuh"

namespace {

template <int M_TILES, int WARPS_K>
struct BrV2Smem {
    __align__(16) uint32_t lut[kBrRansM];                         // 16,384 B (reused as s_red)
    __align__(16) uint16_t wbuf[WARPS_K][kBrRingWords];           // 1,024 B * WARPS_K
    __align__(16) uint16_t sX[WARPS_K][M_TILES * 16][kBrRowStride]; // 1,152 B * M_TILES * WARPS_K
};
// Max (M_TILES=2, WARPS_K=4): 29,696 B (29.0 KiB -> 3 CTAs/SM inside 99 KiB on sm_121a).

struct BrDecodeSmem {
    __align__(16) uint32_t lut[kBrRansM];
    __align__(16) uint16_t wbuf[kBrRingWords];
};

__host__ inline bool br_valid_k_splits_host(const int num_k, const uint32_t k_splits) {
    const uint32_t k_steps = static_cast<uint32_t>(num_k / kBrStepK);
    const bool is_pow2 = k_splits == 1u || k_splits == 2u || k_splits == 4u || k_splits == 8u || k_splits == 16u;
    return is_pow2 && (k_steps % k_splits) == 0u;
}

__host__ inline bool br_check_header_host(const int num_n, const int num_k, const uint8_t* blob, uint32_t* k_splits_out) {
    if (blob == nullptr || num_n <= 0 || num_k <= 0 || (num_n % kBrTileN) != 0 || (num_k % kBrStepK) != 0) {
        return false;
    }

    uint32_t hdr[12];
    if (cudaMemcpy(hdr, blob, sizeof(hdr), cudaMemcpyDeviceToHost) != cudaSuccess) return false;

    const bool ok = hdr[0] == kBrMagic && hdr[1] == kBrVersion
        && hdr[2] == static_cast<uint32_t>(num_n) && hdr[3] == static_cast<uint32_t>(num_k)
        && hdr[4] >= 1u && hdr[4] <= 241u && br_valid_k_splits_host(num_k, hdr[5])
        && hdr[6] == static_cast<uint32_t>(kBrTileN) && hdr[7] == static_cast<uint32_t>(kBrStepK)
        && (hdr[8] & 15u) == 0u && (hdr[9] & 15u) == 0u;

    if (ok && k_splits_out != nullptr) *k_splits_out = hdr[5];
    return ok;
}

__device__ __forceinline__ void br_bind_stream(
    const uint8_t* __restrict__ blob,
    const int num_n,
    const int num_k,
    const size_t stream_id,
    uint16_t* ring_ptr,
    const int lane,
    BrWarpStream& stream,
    const uint4*& stream_sm,
    int& k_steps_stream,
    int& k_stream_base
) {
    const uint32_t base_exp = br_load_u32(blob + 16);
    const uint32_t k_splits = br_load_u32(blob + 20);
    const uint32_t sm_off = br_load_u32(blob + 32);
    const uint32_t rans_off = br_load_u32(blob + 36);
    const uint32_t esc_off = br_load_u32(blob + 40);
    const size_t num_streams = static_cast<size_t>(num_n / kBrTileN) * static_cast<size_t>(k_splits);
    const int ks_id = static_cast<int>(stream_id % static_cast<size_t>(k_splits));
    const uint32_t* rans_off_tbl = reinterpret_cast<const uint32_t*>(blob + kBrMetaOff);
    const uint32_t* rans_len_tbl = rans_off_tbl + num_streams;
    const uint32_t* esc_off_tbl = rans_len_tbl + num_streams;
    const size_t states_off = br_align16(kBrMetaOff + num_streams * 12u);
    const uint32_t* init_states = reinterpret_cast<const uint32_t*>(blob + states_off + stream_id * kBrStreamStateBytes);
    const uint16_t* stream_rans = reinterpret_cast<const uint16_t*>(blob + rans_off + __ldg(rans_off_tbl + stream_id));
    const uint32_t rans_len = __ldg(rans_len_tbl + stream_id);
    const uint8_t* stream_esc = blob + esc_off + __ldg(esc_off_tbl + stream_id);

    k_steps_stream = (num_k / kBrStepK) / static_cast<int>(k_splits);
    k_stream_base = ks_id * k_steps_stream * kBrStepK;
    stream_sm = reinterpret_cast<const uint4*>(
        blob + sm_off + stream_id * static_cast<size_t>(k_steps_stream) * 2u * kBrSubSmBytes
    );
    stream.init(ring_ptr, init_states, stream_rans, rans_len, stream_esc, base_exp, lane);
}

__global__ void __launch_bounds__(32) br_decode_bf16_kernel(
    const int num_n,
    const int num_k,
    const uint8_t* __restrict__ blob,
    uint16_t* __restrict__ bf16_out
) {
    extern __shared__ __align__(16) unsigned char raw[];
    BrDecodeSmem& sm = *reinterpret_cast<BrDecodeSmem*>(raw);

    const int lane = static_cast<int>(threadIdx.x);
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const uint4* g_lut4 = reinterpret_cast<const uint4*>(blob + kBrLutOff);
    uint4* s_lut4 = reinterpret_cast<uint4*>(sm.lut);

#pragma unroll 4
    for (int i = lane; i < static_cast<int>(kBrRansM / 4u); i += kBrLanes) {
        s_lut4[i] = __ldg(g_lut4 + i);
    }
    __syncwarp();

    const uint32_t k_splits = br_load_u32(blob + 20);
    const size_t stream_id = static_cast<size_t>(blockIdx.x);
    const int row_base = static_cast<int>(stream_id / static_cast<size_t>(k_splits)) * kBrTileN;
    BrWarpStream stream;
    const uint4* stream_sm = nullptr;
    int k_steps_stream = 0;
    int k_stream_base = 0;

    br_bind_stream(blob, num_n, num_k, stream_id, sm.wbuf, lane, stream, stream_sm, k_steps_stream, k_stream_base);

    for (int step = 0; step < k_steps_stream; ++step) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint4 sm_vec = __ldg(stream_sm + (step * 2 + sub) * kBrLanes + lane);
            const int k_sub_base = k_stream_base + step * kBrStepK + sub * 16;
            uint32_t b0[4];
            uint32_t b1[4];

            stream.decode4(sm.lut, sm_vec.x, sm_vec.y, sm_vec.z, sm_vec.w, b0[0], b0[1], b0[2], b0[3]);
            stream.decode4(
                sm.lut, sm_vec.x >> 16, sm_vec.y >> 16, sm_vec.z >> 16, sm_vec.w >> 16,
                b1[0], b1[1], b1[2], b1[3]
            );

#pragma unroll
            for (int st = 0; st < kBrNumStates; ++st) {
                uint16_t* dst = bf16_out + static_cast<size_t>(row_base + st * 8 + gid) * num_k + k_sub_base + t4 * 2;
                *reinterpret_cast<uint32_t*>(dst) = b0[st];
                *reinterpret_cast<uint32_t*>(dst + 8) = b1[st];
            }
        }
    }

    stream.drain();
}

template <int M_TILES, int WARPS_K, bool USE_ATOMIC>
__global__ void __launch_bounds__(WARPS_K * 32, 3) br_gemm_b16r_v2_kernel(
    const int num_m,
    const int num_n,
    const int num_k,
    const float* __restrict__ input_x,
    const uint8_t* __restrict__ blob,
    float* __restrict__ out
) {
    extern __shared__ __align__(16) unsigned char raw[];
    BrV2Smem<M_TILES, WARPS_K>& sm = *reinterpret_cast<BrV2Smem<M_TILES, WARPS_K>*>(raw);

    constexpr int kThreads = WARPS_K * kBrLanes;
    constexpr int kRows = M_TILES * 16;
    constexpr int kQuads = kRows * (kBrStepK / 4);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int n_tile = static_cast<int>(blockIdx.x);
    const int k_cta = static_cast<int>(blockIdx.y);
    const int n0 = n_tile * kBrTileN;
    const uint4* g_lut4 = reinterpret_cast<const uint4*>(blob + kBrLutOff);
    uint4* s_lut4 = reinterpret_cast<uint4*>(sm.lut);

#pragma unroll 4
    for (int i = tid; i < static_cast<int>(kBrRansM / 4u); i += kThreads) {
        s_lut4[i] = __ldg(g_lut4 + i);
    }
    __syncthreads();

    const uint32_t k_splits = br_load_u32(blob + 20);
    const size_t stream_id = static_cast<size_t>(n_tile) * static_cast<size_t>(k_splits)
        + static_cast<size_t>(k_cta * WARPS_K + warp);
    BrWarpStream stream;
    const uint4* stream_sm = nullptr;
    int k_steps_stream = 0;
    int k_stream_base = 0;

    br_bind_stream(blob, num_n, num_k, stream_id, sm.wbuf[warp], lane, stream, stream_sm, k_steps_stream, k_stream_base);

    float acc[M_TILES][kBrNumStates][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kBrNumStates; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    for (int step = 0; step < k_steps_stream; ++step) {
        const int k_base = k_stream_base + step * kBrStepK;
        // Issue both coalesced 512B sign/mantissa loads upfront to overlap with sX packing.
        const uint4 sm_sub0 = __ldg(stream_sm + (step * 2) * kBrLanes + lane);
        const uint4 sm_sub1 = __ldg(stream_sm + (step * 2 + 1) * kBrLanes + lane);

#pragma unroll
        for (int idx = lane; idx < kQuads; idx += kBrLanes) {
            const int row_m = idx / (kBrStepK / 4);
            const int col4 = (idx % (kBrStepK / 4)) << 2;
            uint2 xv = make_uint2(0u, 0u);

            if (row_m < num_m) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(
                    input_x + static_cast<size_t>(row_m) * num_k + k_base + col4
                ));
                xv.x = br_f2bf16x2(fv.x, fv.y);
                xv.y = br_f2bf16x2(fv.z, fv.w);
            }
            *reinterpret_cast<uint2*>(&sm.sX[warp][row_m][col4]) = xv;
        }
        __syncwarp();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint4 sm_vec = (sub == 0) ? sm_sub0 : sm_sub1;
            const int k_off = sub * 16;
            uint32_t b0[kBrNumStates];
            uint32_t b1[kBrNumStates];
            uint32_t a_reg[M_TILES][4];

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r0 = mt * 16 + gid;
                const int r1 = r0 + 8;
                a_reg[mt][0] = *reinterpret_cast<const uint32_t*>(&sm.sX[warp][r0][k_off + t4 * 2]);
                a_reg[mt][1] = *reinterpret_cast<const uint32_t*>(&sm.sX[warp][r1][k_off + t4 * 2]);
                a_reg[mt][2] = *reinterpret_cast<const uint32_t*>(&sm.sX[warp][r0][k_off + t4 * 2 + 8]);
                a_reg[mt][3] = *reinterpret_cast<const uint32_t*>(&sm.sX[warp][r1][k_off + t4 * 2 + 8]);
            }

            // Decode directly into MMA operand-B registers (zero sW SMEM traffic).
            stream.decode4(sm.lut, sm_vec.x, sm_vec.y, sm_vec.z, sm_vec.w, b0[0], b0[1], b0[2], b0[3]);
            stream.decode4(
                sm.lut, sm_vec.x >> 16, sm_vec.y >> 16, sm_vec.z >> 16, sm_vec.w >> 16,
                b1[0], b1[1], b1[2], b1[3]
            );

#pragma unroll
            for (int nt = 0; nt < kBrNumStates; ++nt) {
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    br_mma_m16n8k16_bf16(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b0[nt], b1[nt]
                    );
                }
            }
        }
        __syncwarp();
    }

    stream.drain();

    if constexpr (WARPS_K == 1) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int r0 = mt * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < kBrNumStates; ++nt) {
                const int col0 = n0 + nt * 8 + t4 * 2;
                if (r0 < num_m) {
                    float* dst0 = out + static_cast<size_t>(r0) * num_n + col0;
                    if constexpr (USE_ATOMIC) {
                        atomicAdd(dst0, acc[mt][nt][0]);
                        atomicAdd(dst0 + 1, acc[mt][nt][1]);
                    } else {
                        *reinterpret_cast<float2*>(dst0) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                    }
                }
                if (r1 < num_m) {
                    float* dst1 = out + static_cast<size_t>(r1) * num_n + col0;
                    if constexpr (USE_ATOMIC) {
                        atomicAdd(dst1, acc[mt][nt][2]);
                        atomicAdd(dst1 + 1, acc[mt][nt][3]);
                    } else {
                        *reinterpret_cast<float2*>(dst1) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                    }
                }
            }
        }
    } else {
        // Reuse dead s_lut (16 KiB) for split-K warp reduction (fits 4 x 32 x 32 floats exactly).
        __syncthreads();
        float* s_red = reinterpret_cast<float*>(sm.lut);
        constexpr int kWarpFloats = kRows * kBrTileN;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int r0 = mt * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < kBrNumStates; ++nt) {
                const int c_loc = nt * 8 + t4 * 2;
                s_red[warp * kWarpFloats + r0 * kBrTileN + c_loc] = acc[mt][nt][0];
                s_red[warp * kWarpFloats + r0 * kBrTileN + c_loc + 1] = acc[mt][nt][1];
                s_red[warp * kWarpFloats + r1 * kBrTileN + c_loc] = acc[mt][nt][2];
                s_red[warp * kWarpFloats + r1 * kBrTileN + c_loc + 1] = acc[mt][nt][3];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < kWarpFloats; idx += kThreads) {
            const int row_m = idx / kBrTileN;
            if (row_m >= num_m) continue;
            const int c_loc = idx % kBrTileN;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS_K; ++w) {
                sum += s_red[w * kWarpFloats + idx];
            }
            float* dst = out + static_cast<size_t>(row_m) * num_n + n0 + c_loc;
            if constexpr (USE_ATOMIC) {
                atomicAdd(dst, sum);
            } else {
                *dst = sum;
            }
        }
    }
}

template <int M_TILES, int WARPS_K>
__host__ inline void br_launch_dispatch(
    const int num_m, const int num_n, const int num_k, const uint32_t k_splits,
    const float* input_x, const uint8_t* blob, float* out, const cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(num_n / kBrTileN), static_cast<unsigned>(k_splits) / WARPS_K);
    const size_t smem_bytes = sizeof(BrV2Smem<M_TILES, WARPS_K>);

    if (grid.y > 1u) {
        cudaMemsetAsync(out, 0, static_cast<size_t>(num_m) * static_cast<size_t>(num_n) * sizeof(float), stream);
        br_gemm_b16r_v2_kernel<M_TILES, WARPS_K, true><<<grid, WARPS_K * 32, smem_bytes, stream>>>(
            num_m, num_n, num_k, input_x, blob, out
        );
    } else {
        br_gemm_b16r_v2_kernel<M_TILES, WARPS_K, false><<<grid, WARPS_K * 32, smem_bytes, stream>>>(
            num_m, num_n, num_k, input_x, blob, out
        );
    }
}

}  // namespace

extern "C" int bf16_rans_decode_bf16_cuda_launch(
    const int num_n, const int num_k, const uint8_t* blob, uint16_t* bf16_out, const cudaStream_t stream
) {
    uint32_t k_splits = 1u;
    if (!br_check_header_host(num_n, num_k, blob, &k_splits) || bf16_out == nullptr) return -1;
    const unsigned grid = static_cast<unsigned>(num_n / kBrTileN) * static_cast<unsigned>(k_splits);
    br_decode_bf16_kernel<<<grid, 32, sizeof(BrDecodeSmem), stream>>>(num_n, num_k, blob, bf16_out);
    return 0;
}

extern "C" void bf16_rans_gemm_cuda_launch(
    const int num_m, const int num_n, const int num_k,
    const float* input_x, const uint8_t* blob, float* out, const cudaStream_t stream
) {
    if (num_m <= 0 || num_m > 32 || num_n <= 0 || num_k <= 0 || (num_k & 1) != 0) return;
    if (input_x == nullptr || blob == nullptr || out == nullptr) return;

    uint32_t k_splits = 1u;
    if (!br_check_header_host(num_n, num_k, blob, &k_splits)) {
        const unsigned grid = static_cast<unsigned>((num_n + 127) / 128);
        br_raw_fallback_kernel<<<grid, 128, 0, stream>>>(num_m, num_n, num_k, input_x, blob, out);
        return;
    }

    if (num_m <= 16) {
        if (k_splits >= 4u) br_launch_dispatch<1, 4>(num_m, num_n, num_k, k_splits, input_x, blob, out, stream);
        else if (k_splits == 2u) br_launch_dispatch<1, 2>(num_m, num_n, num_k, k_splits, input_x, blob, out, stream);
        else br_launch_dispatch<1, 1>(num_m, num_n, num_k, k_splits, input_x, blob, out, stream);
    } else {
        if (k_splits >= 4u) br_launch_dispatch<2, 4>(num_m, num_n, num_k, k_splits, input_x, blob, out, stream);
        else if (k_splits == 2u) br_launch_dispatch<2, 2>(num_m, num_n, num_k, k_splits, input_x, blob, out, stream);
        else br_launch_dispatch<2, 1>(num_m, num_n, num_k, k_splits, input_x, blob, out, stream);
    }
}
