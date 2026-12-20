/* sm_121a champion: batched speculative native MXFP4 expert verify GEMV.
 *
 * One warp owns one weight row. The 32 lanes stride the row's K/32 blocks so every
 * warp iteration pulls one 16-byte uint4 per lane (a whole 32-weight E2M1 block,
 * 512 B perfectly coalesced) plus a coalesced 32-byte UE8M0 scale window. Each block
 * is decoded once and folded into register-resident per-token accumulators for all
 * B speculative tokens; the kernel is templated on B (contract 1..12) so the
 * accumulator bank stays fully unrolled in registers with zero spill.
 *
 * Dual-path verify mask: a row whose mask byte is 0 never touches weight memory --
 * the warp writes B zeros and exits (expert already verified exact in RAM, or
 * inactive), so DRAM weight traffic follows the verified-active rows only.
 *
 * Activations: B*K floats are staged once per block into dynamic shared memory when
 * they fit; a cudaFuncSetAttribute opt-in extends past the 48 KiB default up to the
 * device opt-in cap, and whenever B*K*4 exceeds that cap (e.g. B=12, K=5120) the
 * kernel falls back to direct __ldg reads on the read-only path, which always
 * launches. Lane partial dots are folded with a warp shuffle butterfly.
 */
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

/* FP4 E2M1 magnitudes for nibble value mod 8. */
__constant__ float kE2M1Mag[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

__device__ __forceinline__ float e2m1_decode(unsigned nib) {
    const float mag = kE2M1Mag[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

/* UE8M0 scale 2^(e-127); the reserved 0xFF (NaN) byte folds to a zero block,
 * the exact rule the CPU oracle applies at the same point of the chain. */
__device__ __forceinline__ float ue8m0_scale(unsigned e) {
    if (e == 255u) return 0.0f;
    return ldexpf(1.0f, (int)e - 127);
}

/* One uint4 holds 16 packed bytes = 32 nibbles: nibble k (word k>>3, field k&7)
 * is weight k of the block, since low nibble of byte i is weight 2*i. */
template <int B>
__global__ __launch_bounds__(256) void subspec_verify_kernel(
    int N, int K,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_q4,
    const uint8_t* __restrict__ w_scale,
    const uint8_t* __restrict__ verify_mask,
    float* __restrict__ out,
    int staged)
{
    extern __shared__ float x_smem[];
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    if (staged) {
        const int n = B * K;
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_smem[i] = __ldg(&x[i]);
        __syncthreads();
    }

    if (row >= N) return;

    if (verify_mask != nullptr && verify_mask[row] == 0u) {
        if (lane < B) out[(size_t)lane * (size_t)N + (size_t)row] = 0.0f;
        return;
    }

    const int nblk = K >> 5;
    const uint4* wq = reinterpret_cast<const uint4*>(w_q4)
        + (size_t)row * (size_t)nblk;
    const uint8_t* ws = w_scale + (size_t)row * (size_t)nblk;

    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (int g = lane; g < nblk; g += 32) {
        const uint4 v = wq[g];
        float part[B];
        #pragma unroll
        for (int b = 0; b < B; ++b) part[b] = 0.0f;
        const unsigned words[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (unsigned wi = 0u; wi < 4u; ++wi) {
            unsigned word = words[wi];
            #pragma unroll 1
            for (unsigned j = 0u; j < 8u; ++j) {
                const float w = e2m1_decode(word & 0xFu);
                word >>= 4u;
                const int xk = g * 32 + (int)(wi * 8u + j);
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    const float xv = staged ? x_smem[b * K + xk] : __ldg(&x[b * K + xk]);
                    part[b] = __fmaf_rn(w, xv, part[b]);
                }
            }
        }
        const float s = ue8m0_scale(ws[g]);
        #pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = __fmaf_rn(s, part[b], acc[b]);
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[b] += __shfl_down_sync(0xFFFFFFFFu, acc[b], off);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) out[(size_t)b * (size_t)N + (size_t)row] = acc[b];
    }
}

template <int B>
void launch_tokens(
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    int N, int K, int staged,
    const float* x, const uint8_t* w_q4, const uint8_t* w_scale,
    const uint8_t* verify_mask, float* out)
{
    if (smem > 49152u) {
        static int opted = 0;
        if ((size_t)opted < smem) {
            cudaFuncSetAttribute(
                (const void*)&subspec_verify_kernel<B>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            opted = (int)smem;
        }
    }
    subspec_verify_kernel<B><<<grid, block, smem, stream>>>(
        N, K, x, w_q4, w_scale, verify_mask, out, staged);
}

}  // namespace

/* Contract: 1 <= B <= 12 (speculative token count), K a multiple of 32.
 * B outside the contract issues nothing (caller bug). */
extern "C" void subspec_verify_gemv_cuda_launch(
    int N, int K, int B,
    const float* x, const uint8_t* w_q4, const uint8_t* w_scale,
    const uint8_t* verify_mask, float* out, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;

    static unsigned smem_cap = 0u;
    if (smem_cap == 0u) {
        int cap = 0;
        if (cudaDeviceGetAttribute(
                &cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) != cudaSuccess
            || cap < 49152) {
            cap = 49152;
        }
        smem_cap = (unsigned)cap;
    }

    const size_t xbytes = (size_t)B * (size_t)K * sizeof(float);
    int staged = 1;
    size_t smem = xbytes;
    if (xbytes > smem_cap) {
        staged = 0;
        smem = 0;
    }

    const dim3 grid((unsigned)((N + 7) / 8));
    const dim3 block(256);
    switch (B) {
        case 1:  launch_tokens<1>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 2:  launch_tokens<2>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 3:  launch_tokens<3>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 4:  launch_tokens<4>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 5:  launch_tokens<5>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 6:  launch_tokens<6>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 7:  launch_tokens<7>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 8:  launch_tokens<8>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 9:  launch_tokens<9>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 10: launch_tokens<10>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 11: launch_tokens<11>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        case 12: launch_tokens<12>(grid, block, smem, stream, N, K, staged, x, w_q4, w_scale, verify_mask, out); break;
        default: break;
    }
}
