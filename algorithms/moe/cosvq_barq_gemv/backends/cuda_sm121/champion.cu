/*
 * CoS-VQ + BARQ sub-2-bit vector-quantized MoE GEMV — SM121 (sm_121a) champion.
 *
 * One block (128 threads = 4 warps) per weight row; the row's K/128 groups are
 * dealt round-robin to the warps. Inside a group lane l owns the 4 consecutive
 * weights k0 = base + 4l .. k0 + 3, so the x slice is one coalesced warp-wide
 * float4 read, the four BARQ sign bits for those weights sit in one 4-bit
 * nibble of a single res_bits byte (one coalesced byte read per warp), and the
 * four lanes sharing one 16-weight subvector broadcast the same idx byte and
 * gain nibble. The 256x16 direction codebook is served from the read-only data path
 * via __ldg (16 KiB working set stays L1-resident) and the 16-entry affine
 * radial-gain LUT (64 B) is staged into shared memory once per CTA; neither
 * spills and no dequantized weight row is ever materialized.
 *
 * The dequantized product chain ((row_scale * gain) * cb + alpha * sign) * x
 * mirrors the CPU oracle operation order bit for bit; the row reduction is a
 * fixed __shfl_down_sync butterfly plus a shared-memory warp tree (no global
 * atomics), so every replay is bitwise deterministic for the parity gate.
 */
#include <cuda_runtime.h>
#include <stdint.h>

#define COSVQ_SUBVEC 16u
#define COSVQ_LANES 32u
#define COSVQ_WARPS 4u

__global__ void __launch_bounds__(COSVQ_WARPS * COSVQ_LANES)
cosvq_barq_gemv_kernel(
    int N,
    int K,
    const float *__restrict__ x,
    const float *__restrict__ codebook,
    const uint8_t *__restrict__ idx,
    const uint8_t *__restrict__ gains_q,
    const float *__restrict__ row_scale,
    const uint8_t *__restrict__ res_bits,
    const float *__restrict__ res_alpha,
    float *__restrict__ out
)
{
    __shared__ float s_gain[COSVQ_SUBVEC];
    __shared__ float s_part[COSVQ_WARPS];

    if (threadIdx.x < COSVQ_LANES / 2u) {
        s_gain[threadIdx.x] = 0.5f + 0.25f * (float)threadIdx.x;
    }
    __syncthreads();

    const int row = (int)blockIdx.x;
    if (row >= N) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const unsigned lane4 = (unsigned)lane & 3u;
    const unsigned groups = (unsigned)K >> 7;
    const size_t svs_per_row = (size_t)K >> 4;
    const size_t row_sv0 = (size_t)row * svs_per_row;
    const size_t row_bit0 = (size_t)row * (size_t)K;
    const float rs = row_scale[row];

    float acc = 0.0f;
    for (unsigned g = (unsigned)warp; g < groups; g += COSVQ_WARPS) {
        const unsigned sv = (g << 3) + ((unsigned)lane >> 2);
        const size_t sv_global = row_sv0 + sv;
        const unsigned gain_byte = __ldg(&gains_q[sv_global >> 1]);
        const unsigned nib = (sv_global & 1u) ? (gain_byte >> 4) : (gain_byte & 0x0Fu);
        const float gain = s_gain[nib];
        const float base = rs * gain;
        const float4 cb = __ldg(reinterpret_cast<const float4 *>(codebook)
                                + ((size_t)__ldg(&idx[sv_global]) << 2) + lane4);
        const size_t k0 = ((size_t)g << 7) + ((size_t)lane << 2);
        const float4 xv = __ldg(reinterpret_cast<const float4 *>(x + k0));
        /* k0 is 4-bit aligned inside its byte, so the four sign bits of this
         * lane's weights always fit in one res_bits byte (no neighbor pull). */
        const size_t bit = row_bit0 + k0;
        const unsigned signs
            = ((unsigned)__ldg(&res_bits[bit >> 3]) >> (bit & 7u)) & 0x0Fu;
        const float alpha = __ldg(&res_alpha[(size_t)row * (size_t)groups + g]);

        acc += ((base * cb.x) + ((signs & 0x1u) ? alpha : -alpha)) * xv.x;
        acc += ((base * cb.y) + ((signs & 0x2u) ? alpha : -alpha)) * xv.y;
        acc += ((base * cb.z) + ((signs & 0x4u) ? alpha : -alpha)) * xv.z;
        acc += ((base * cb.w) + ((signs & 0x8u) ? alpha : -alpha)) * xv.w;
    }

#pragma unroll
    for (int off = (int)COSVQ_LANES >> 1; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, (unsigned)off);
    }
    if (lane == 0) {
        s_part[warp] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        out[row] = s_part[0] + s_part[1] + s_part[2] + s_part[3];
    }
}

extern "C" void cosvq_barq_gemv_cuda_launch(
    int N,
    int K,
    const float *x,
    const float *codebook,
    const uint8_t *idx,
    const uint8_t *gains_q,
    const float *row_scale,
    const uint8_t *res_bits,
    const float *res_alpha,
    float *out,
    cudaStream_t stream
)
{
    if (N <= 0 || K < 128 || (K & 127) != 0) {
        return;
    }
    cosvq_barq_gemv_kernel<<<N, COSVQ_WARPS * COSVQ_LANES, 0, stream>>>(
        N, K, x, codebook, idx, gains_q, row_scale, res_bits, res_alpha, out
    );
}
