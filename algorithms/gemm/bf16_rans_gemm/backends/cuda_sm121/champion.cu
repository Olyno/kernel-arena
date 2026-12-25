// SPDX-License-Identifier: Apache-2.0
// Adapted from the B16R v2 exponent-pair rANS BF16 design by Layr Labs.
// SM121a champion: bit-exact B16R v2 exponent-pair 12-bit rANS + raw (sign, mantissa)
// reconstruction via lop3.b32(0xEA) into mma.sync.aligned.m16n8k16 BF16 GEMM (M=1..32).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "bf16_rans_helpers.cuh"

namespace {

struct BrGemmSmem {
    __align__(16) uint32_t lut[kBrRansM];
    __align__(16) uint16_t sW[kBrTileN][kBrRowStride];
    __align__(16) uint16_t sX[32][kBrRowStride];
};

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
    int N,
    int K,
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

template <int M_TILES>
__global__ void __launch_bounds__(128) br_gemm_mma_kernel(
    int M,
    int N,
    int K,
    const float* __restrict__ x,
    const uint8_t* __restrict__ blob,
    float* __restrict__ out
) {
    extern __shared__ __align__(16) unsigned char raw[];
    BrGemmSmem& sm = *reinterpret_cast<BrGemmSmem*>(raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int n0 = static_cast<int>(blockIdx.x) * kBrTileN;
    const int row = n0 + tid;

    for (int i = tid; i < static_cast<int>(kBrRansM); i += 128) {
        sm.lut[i] = br_load_u32(blob + kBrLutOff + static_cast<size_t>(i) * 4u);
    }
    __syncthreads();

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
        uint32_t* w_dst = reinterpret_cast<uint32_t*>(&sm.sW[tid][0]);
        for (int p = 0; p < kBrStepK / 2; ++p) {
            const uint32_t pair_sym = br_rans_decode_pair(sm.lut, rans_words, state, wpos, wend);
            const uint32_t exp0 = br_unmap_exp(pair_sym & 0x0Fu, base_exp, esc_bytes, epos);
            const uint32_t exp1 = br_unmap_exp((pair_sym >> 4) & 0x0Fu, base_exp, esc_bytes, epos);
            const int sm_k = k_base + p * 2;
            w_dst[p] = br_pack_bf16x2_lop3(sm_row[sm_k], sm_row[sm_k + 1], exp0, exp1);
        }

        const int total_pairs = (M_TILES * 16) * (kBrStepK / 2);
        for (int idx = tid; idx < total_pairs; idx += 128) {
            const int m = idx / (kBrStepK / 2);
            const int c2 = (idx % (kBrStepK / 2)) << 1;
            uint32_t xv = 0u;
            if (m < M) {
                const float* xp = x + static_cast<size_t>(m) * K + k_base + c2;
                xv = br_f2bf16x2(__ldg(xp), __ldg(xp + 1));
            }
            *reinterpret_cast<uint32_t*>(&sm.sX[m][c2]) = xv;
        }
        __syncthreads();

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
                const int n_loc = warp * 32 + nt * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sW[n_loc][k_off + t4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sW[n_loc][k_off + t4 * 2 + 8]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    br_mma_m16n8k16_bf16(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                        b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n0 + warp * 32 + nt * 8 + t4 * 2;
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
    int N,
    int K,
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
    int M,
    int N,
    int K,
    const float* x,
    const uint8_t* blob,
    float* out,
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
    const size_t smem_bytes = sizeof(BrGemmSmem);
    if (M <= 16) {
        br_gemm_mma_kernel<1><<<grid, 128, smem_bytes, stream>>>(M, N, K, x, blob, out);
    } else {
        br_gemm_mma_kernel<2><<<grid, 128, smem_bytes, stream>>>(M, N, K, x, blob, out);
    }
}
