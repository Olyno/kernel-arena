// SPDX-License-Identifier: Apache-2.0
// Adapted from the B16R v2 exponent-pair rANS BF16 design by Layr Labs.
// SM121a champion: TileN=32 warp-per-CTA (saturates all 48 SMs even at N=1664),
// register-buffered rANS + vectorized uint2 sign/mantissa streaming,
// lop3.b32(0xEA) reconstruction into mma.sync.aligned.m16n8k16 BF16 GEMM (M=1..32).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "bf16_rans_helpers.cuh"

namespace {

struct BrWarpGemmSmem {
    __align__(16) uint32_t lut[kBrRansM];            // 16,384 B
    __align__(16) uint16_t sW[kBrTileN][kBrRowStride]; // 2,176 B
    __align__(16) uint16_t sX[32][kBrRowStride];       // 2,176 B
};
// Total = 20,736 B (~20.25 KiB -> up to 4 CTAs/SM inside 99 KiB on sm_121a).

__host__ inline bool br_check_header_host(int N, int K, const uint8_t* blob) {
    if (!blob || N <= 0 || K <= 0 || (K & 1) != 0) return false;
    uint32_t hdr[8];
    if (cudaMemcpy(hdr, blob, sizeof(hdr), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    return hdr[0] == kBrMagic
        && hdr[1] == kBrVersion
        && hdr[2] == static_cast<uint32_t>(N)
        && hdr[3] == static_cast<uint32_t>(K)
        && hdr[4] >= 1u
        && hdr[4] <= 241u;
}

__global__ void __launch_bounds__(128) br_decode_bf16_kernel(
    int N, int K,
    const uint8_t* __restrict__ blob,
    uint16_t* __restrict__ bf16_out
) {
    __shared__ __align__(16) uint32_t s_lut[kBrRansM];
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < static_cast<int>(kBrRansM); i += 128) {
        s_lut[i] = br_load_u32(blob + kBrLutOff + static_cast<size_t>(i) * 4u);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 128 + tid;
    if (row >= N) return;

    const uint32_t base_exp = br_load_u32(blob + 16);
    const uint32_t sm_off = br_load_u32(blob + 20);
    const uint32_t rans_off = br_load_u32(blob + 24);
    const uint32_t esc_off = br_load_u32(blob + 28);
    const uint8_t* states_ptr = blob + kBrMetaOff;
    const uint8_t* woff_ptr = states_ptr + static_cast<size_t>(N) * 4u;
    const uint8_t* eoff_ptr = woff_ptr + (static_cast<size_t>(N) + 1u) * 4u;
    const uint8_t* sm_row = blob + sm_off + static_cast<size_t>(row) * K;
    const uint8_t* rans_words = blob + rans_off;
    const uint8_t* esc_bytes = blob + esc_off;

    uint32_t state = br_load_u32(states_ptr + static_cast<size_t>(row) * 4u);
    uint32_t wpos = br_load_u32(woff_ptr + static_cast<size_t>(row) * 4u);
    const uint32_t wend = br_load_u32(woff_ptr + (static_cast<size_t>(row) + 1u) * 4u);
    uint32_t epos = br_load_u32(eoff_ptr + static_cast<size_t>(row) * 4u);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(bf16_out + static_cast<size_t>(row) * K);
    const int pairs_per_row = K >> 1;

    for (int p = 0; p < pairs_per_row; ++p) {
        const uint32_t pair_sym = br_rans_decode_pair(s_lut, rans_words, state, wpos, wend);
        const uint32_t exp0 = br_unmap_exp(pair_sym & 0x0Fu, base_exp, esc_bytes, epos);
        const uint32_t exp1 = br_unmap_exp((pair_sym >> 4) & 0x0Fu, base_exp, esc_bytes, epos);
        dst32[p] = br_pack_bf16x2_lop3(sm_row[p * 2], sm_row[p * 2 + 1], exp0, exp1);
    }
}

// Single-warp (TileN=32) persistent-style kernel: 0 __syncthreads__ in K loop,
// 100% SM saturation at N=1664 (52 CTAs on 48 SMs), vectorized sm loads + buffered rANS.
template <int M_TILES>
__global__ void __launch_bounds__(32, 4) br_gemm_warp_mma_kernel(
    int M, int N, int K,
    const float* __restrict__ x,
    const uint8_t* __restrict__ blob,
    float* __restrict__ out
) {
    extern __shared__ __align__(16) unsigned char raw[];
    BrWarpGemmSmem& sm = *reinterpret_cast<BrWarpGemmSmem*>(raw);

    const int lane = static_cast<int>(threadIdx.x);
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int n0 = static_cast<int>(blockIdx.x) * kBrTileN;
    const int row = n0 + lane;

    const uint32_t* g_lut = reinterpret_cast<const uint32_t*>(blob + kBrLutOff);
#pragma unroll 4
    for (int i = lane; i < static_cast<int>(kBrRansM); i += 32) {
        sm.lut[i] = __ldg(g_lut + i);
    }
    __syncwarp();

    const uint32_t base_exp = br_load_u32(blob + 16);
    const uint32_t sm_off = br_load_u32(blob + 20);
    const uint32_t rans_off = br_load_u32(blob + 24);
    const uint32_t esc_off = br_load_u32(blob + 28);
    const uint8_t* states_ptr = blob + kBrMetaOff;
    const uint8_t* woff_ptr = states_ptr + static_cast<size_t>(N) * 4u;
    const uint8_t* eoff_ptr = woff_ptr + (static_cast<size_t>(N) + 1u) * 4u;
    const uint8_t* sm_row = blob + sm_off + static_cast<size_t>(row) * K;
    const uint8_t* esc_bytes = blob + esc_off;

    uint32_t state = __ldg(reinterpret_cast<const uint32_t*>(states_ptr) + row);
    uint32_t wpos = __ldg(reinterpret_cast<const uint32_t*>(woff_ptr) + row);
    const uint32_t wend = __ldg(reinterpret_cast<const uint32_t*>(woff_ptr) + row + 1);
    uint32_t epos = __ldg(reinterpret_cast<const uint32_t*>(eoff_ptr) + row);
    const uint16_t* rans_u16 = reinterpret_cast<const uint16_t*>(blob + rans_off);

    float acc[M_TILES][4][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    const int k_steps = K / kBrStepK;
    for (int ks = 0; ks < k_steps; ++ks) {
        const int k_base = ks * kBrStepK;
        // Issue all 4 uint2 sign/mantissa loads upfront for 4x MLP while rANS decodes.
        const uint2 sm_a = __ldg(reinterpret_cast<const uint2*>(sm_row + k_base));
        const uint2 sm_b = __ldg(reinterpret_cast<const uint2*>(sm_row + k_base + 8));
        const uint2 sm_c = __ldg(reinterpret_cast<const uint2*>(sm_row + k_base + 16));
        const uint2 sm_d = __ldg(reinterpret_cast<const uint2*>(sm_row + k_base + 24));
        const uint2 sm_all[4] = {sm_a, sm_b, sm_c, sm_d};

        uint32_t* w_dst = reinterpret_cast<uint32_t*>(&sm.sW[lane][0]);
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const uint2 sm8 = sm_all[chunk];
            const uint32_t smb[8] = {
                sm8.x & 0xFFu, (sm8.x >> 8) & 0xFFu, (sm8.x >> 16) & 0xFFu, (sm8.x >> 24) & 0xFFu,
                sm8.y & 0xFFu, (sm8.y >> 8) & 0xFFu, (sm8.y >> 16) & 0xFFu, (sm8.y >> 24) & 0xFFu
            };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t entry = sm.lut[state & (kBrRansM - 1u)];
                const uint32_t pair_sym = entry & 0xFFu;
                const uint32_t freq = ((entry >> 8) & 0xFFFu) + 1u;
                const uint32_t bias = entry >> 20;
                state = freq * (state >> 12) + bias;
                if (state < kBrRansL && wpos < wend) {
                    state = (state << 16) | static_cast<uint32_t>(__ldg(rans_u16 + wpos));
                    ++wpos;
                }
                const uint32_t exp0 = br_unmap_exp(pair_sym & 0x0Fu, base_exp, esc_bytes, epos);
                const uint32_t exp1 = br_unmap_exp((pair_sym >> 4) & 0x0Fu, base_exp, esc_bytes, epos);
                w_dst[chunk * 4 + q] = br_pack_bf16x2_lop3(
                    static_cast<uint8_t>(smb[q * 2]), static_cast<uint8_t>(smb[q * 2 + 1]), exp0, exp1);
            }
        }

        // Load and pack X tile [M_TILES*16, 32] -> BF16x2 via float4 coalesced loads.
        constexpr int kRows = M_TILES * 16;
        constexpr int kQuads = kRows * (kBrStepK / 4);
#pragma unroll
        for (int idx = lane; idx < kQuads; idx += 32) {
            const int m = idx / (kBrStepK / 4);
            const int c4 = (idx % (kBrStepK / 4)) << 2;
            uint2 xv = make_uint2(0u, 0u);
            if (m < M) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(m) * K + k_base + c4));
                xv.x = br_f2bf16x2(fv.x, fv.y);
                xv.y = br_f2bf16x2(fv.z, fv.w);
            }
            *reinterpret_cast<uint2*>(&sm.sX[m][c4]) = xv;
        }
        __syncwarp();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_off = sub * 16;
            uint32_t a_reg[M_TILES][4];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r0 = mt * 16 + gid;
                const int r1 = r0 + 8;
                a_reg[mt][0] = *reinterpret_cast<const uint32_t*>(&sm.sX[r0][k_off + t4 * 2]);
                a_reg[mt][1] = *reinterpret_cast<const uint32_t*>(&sm.sX[r1][k_off + t4 * 2]);
                a_reg[mt][2] = *reinterpret_cast<const uint32_t*>(&sm.sX[r0][k_off + t4 * 2 + 8]);
                a_reg[mt][3] = *reinterpret_cast<const uint32_t*>(&sm.sX[r1][k_off + t4 * 2 + 8]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_loc = nt * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sW[n_loc][k_off + t4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sW[n_loc][k_off + t4 * 2 + 8]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    br_mma_m16n8k16_bf16(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b0, b1);
                }
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n0 + nt * 8 + t4 * 2;
            if (r0 < M) {
                *reinterpret_cast<float2*>(out + static_cast<size_t>(r0) * N + c0) =
                    make_float2(acc[mt][nt][0], acc[mt][nt][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<float2*>(out + static_cast<size_t>(r1) * N + c0) =
                    make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            }
        }
    }
}

}  // namespace

extern "C" int bf16_rans_decode_bf16_cuda_launch(
    int N, int K,
    const uint8_t* blob,
    uint16_t* bf16_out,
    cudaStream_t stream
) {
    if (!br_check_header_host(N, K, blob) || !bf16_out) return -1;
    const unsigned grid = static_cast<unsigned>((N + 127) / 128);
    br_decode_bf16_kernel<<<grid, 128, 0, stream>>>(N, K, blob, bf16_out);
    return 0;
}

extern "C" void bf16_rans_gemm_cuda_launch(
    int M, int N, int K,
    const float* x, const uint8_t* blob, float* out,
    cudaStream_t stream
) {
    if (M <= 0 || M > 32 || N <= 0 || K <= 0 || (K & 1) != 0) return;
    if (!x || !blob || !out) return;

    if (!br_check_header_host(N, K, blob) || (N % kBrTileN) != 0 || (K % kBrStepK) != 0) {
        const unsigned grid = static_cast<unsigned>((N + 127) / 128);
        br_raw_fallback_kernel<<<grid, 128, 0, stream>>>(M, N, K, x, blob, out);
        return;
    }

    const unsigned grid = static_cast<unsigned>(N / kBrTileN);
    const size_t smem_bytes = sizeof(BrWarpGemmSmem);
    if (M <= 16) {
        br_gemm_warp_mma_kernel<1><<<grid, 32, smem_bytes, stream>>>(M, N, K, x, blob, out);
    } else {
        br_gemm_warp_mma_kernel<2><<<grid, 32, smem_bytes, stream>>>(M, N, K, x, blob, out);
    }
}
