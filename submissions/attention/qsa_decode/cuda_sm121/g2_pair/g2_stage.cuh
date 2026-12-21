// Token-pair block-union staging tier for the SM121 `g2_pair` qsa_decode challenger: the shared
// tile layout (sQ + double-buffered K/V block unions) and the pair-granular cp.async stager.
#ifndef QSA_G2_STAGE_CUH
#define QSA_G2_STAGE_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "qsa_decode_helpers.cuh"

namespace {

// Union of one tile: sQ + K/V block unions for two alternating pipeline buffers.
template <int D>
struct G2Kv {
    __align__(16) __half sQ[8][D];
    __align__(16) int8_t sK[2][8][16][D];
    __align__(16) int8_t sV[2][8][16][D];
};

template <int D>
struct G2Red {
    float red[8 * 8 * (D + 2)];
};

template <int D>
constexpr int g2_smem_bytes = static_cast<int>(
    (sizeof(G2Kv<D>) >= sizeof(G2Red<D>)) ? sizeof(G2Kv<D>) : sizeof(G2Red<D>));

// Stage one 16-token tile into `sK`/`sV` (one pipeline buffer) as 8 adjacent token-pair block
// unions (G<=2): each guarded unit issues the K and V copies for tokens (t0+2i, t0+2i+1)
// sharing one row-offset computation, at the same swizzled slots the champion's per-token
// staging would have written. Pair members at or past the split's end are zero-filled, so the
// MMA tier consumes byte-identical tiles while global loads stay one guard per pair.
template <int D>
__device__ __forceinline__ void g2_stage_tile(
    int8_t (&sK)[16][D], int8_t (&sV)[16][D], int t0, int t_end,
    const int8_t* __restrict__ kp, const int8_t* __restrict__ vp
) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int D16 = D >> 4;
    for (int u = lane; u < 8 * D16; u += 32) {
        const int pi = u / D16;
        const int d16 = (u - pi * D16) << 4;
        const int r0 = pi << 1, r1 = r0 + 1;
        const int sl0 = qd_swz_d<D>(r0, d16), sl1 = qd_swz_d<D>(r1, d16);
        const size_t off = static_cast<size_t>(t0 + r0) * D + d16;
        if (t0 + r1 < t_end) {
            qd_cp16_ca(&sK[r0][sl0], kp + off);
            qd_cp16_ca(&sK[r1][sl1], kp + off + D);
            qd_cp16_ca(&sV[r0][sl0], vp + off);
            qd_cp16_ca(&sV[r1][sl1], vp + off + D);
        } else {
            if (t0 + r0 < t_end) {
                qd_cp16_ca(&sK[r0][sl0], kp + off);
                qd_cp16_ca(&sV[r0][sl0], vp + off);
            } else {
                *reinterpret_cast<uint4*>(&sK[r0][sl0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sV[r0][sl0]) = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(&sK[r1][sl1]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sV[r1][sl1]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

}  // namespace

#endif  // QSA_G2_STAGE_CUH
