// SM121 C12 Packed BF16 GEMV: decodes the lossless 12-bit C12 stream (m8 sign+mantissa
// byte, nibble-packed e4 exponent deltas around the per-row max exponent eb) straight into
// an FP32 GEMV. One CTA per weight row, streaming __ldcs loads of the 1.5 B/weight code
// stream, FP32 per-thread partials and a warp-shuffle block reduction. The decode rules
// (sentinel -> +0.0f, signed-zero flush, exponent saturation at 254) are bitwise identical
// to backends/cpu/champion.c, so no accumulator reordering is ever exposed as a decode diff.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kSentinel = 15u;
constexpr int kEBBias = 14;
constexpr int kBlock = 128;

__device__ __forceinline__ uint16_t c12_decode_bits_packed(uint8_t m8, uint8_t nib, uint8_t eb) {
    if (nib == kSentinel) return 0u; /* escaped value lives in the CSR table */
    const uint32_t sign = (uint32_t)(m8 & 0x80u) << 8;
    int be = (int)eb + (int)nib - kEBBias;
    if (be <= 0) return (uint16_t)sign;             /* signed zero, magnitude flushed */
    if (be > 254) be = 254;                         /* saturate to finite max exponent */
    return (uint16_t)(sign | ((uint32_t)be << 7) | (uint32_t)(m8 & 0x7Fu));
}

__device__ __forceinline__ float c12_weight_f32(uint8_t m8, uint8_t nib, uint8_t eb) {
    return __uint_as_float((uint32_t)c12_decode_bits_packed(m8, nib, eb) << 16);
}

/* One (m8 uint4, e4 uint2) register pair covers 16 consecutive weights; FMA into acc. */
__device__ __forceinline__ float c12_acc16(
    float acc, const uint4 mv, const uint2 ev, const float* __restrict__ xrow, const int base,
    const uint8_t eb
) {
    const uint32_t mword[8] = {mv.x, mv.x, mv.y, mv.y, mv.z, mv.z, mv.w, mv.w};
    const uint32_t eword[8] = {ev.x, ev.x, ev.x, ev.x, ev.y, ev.y, ev.y, ev.y};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t mshift = (uint32_t)((p & 1) * 16);
        const uint8_t m0 = (uint8_t)((mword[p] >> mshift) & 0xFFu);
        const uint8_t m1 = (uint8_t)((mword[p] >> (mshift + 8u)) & 0xFFu);
        const uint8_t ebyte = (uint8_t)((eword[p] >> (8u * (uint32_t)(p & 3))) & 0xFFu);
        acc = __fmaf_rn(c12_weight_f32(m0, (uint8_t)(ebyte & 0x0Fu), eb), xrow[base + 2 * p], acc);
        acc = __fmaf_rn(c12_weight_f32(m1, (uint8_t)(ebyte >> 4), eb), xrow[base + 2 * p + 1], acc);
    }
    return acc;
}

__global__ void __launch_bounds__(kBlock) c12_gemv_row_vec_kernel(
    int rows, int dim, const uint8_t* __restrict__ m8, const uint8_t* __restrict__ e4,
    const uint8_t* __restrict__ eb, const float* __restrict__ x, float* __restrict__ out
) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const size_t m8_base = (size_t)row * (size_t)dim;
    const uint4* __restrict__ m8v = reinterpret_cast<const uint4*>(m8 + m8_base);
    const uint2* __restrict__ e4v = reinterpret_cast<const uint2*>(e4 + (m8_base >> 1u));
    const uint8_t ref = __ldg(eb + row);
    const int chunks = dim >> 4;

    float acc = 0.0f;
    for (int c = (int)threadIdx.x; c < chunks; c += kBlock) {
        const int base = c << 4;
        const uint4 mv = __ldcs(m8v + c);
        const uint2 ev = __ldcs(e4v + c);
        acc = c12_acc16(acc, mv, ev, x, base, ref);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    __shared__ float warp_acc[kBlock / 32];
    if ((threadIdx.x & 31u) == 0u) warp_acc[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kBlock / 32; ++w) total += warp_acc[w];
        out[row] = total;
    }
}

/* Geometry-generic fallback: byte-wise decode, any even dim, any alignment. */
__global__ void c12_gemv_row_generic_kernel(
    int rows, int dim, const uint8_t* __restrict__ m8, const uint8_t* __restrict__ e4,
    const uint8_t* __restrict__ eb, const float* __restrict__ x, float* __restrict__ out
) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int cols = dim & ~1; /* contract: dim even; a malformed odd tail is ignored */
    const size_t m8_base = (size_t)row * (size_t)dim;
    const uint8_t* __restrict__ m8_row = m8 + m8_base;
    const uint8_t* __restrict__ e4_row = e4 + (m8_base >> 1u);
    const uint8_t ref = eb[row];

    float acc = 0.0f;
    for (int j = (int)threadIdx.x * 2; j < cols; j += kBlock * 2) {
        const uint8_t byte = e4_row[j >> 1];
        acc += c12_weight_f32(m8_row[j], (uint8_t)(byte & 0x0Fu), ref) * x[j];
        acc += c12_weight_f32(m8_row[j + 1], (uint8_t)(byte >> 4), ref) * x[j + 1];
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    __shared__ float warp_acc[kBlock / 32];
    if ((threadIdx.x & 31u) == 0u) warp_acc[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kBlock / 32; ++w) total += warp_acc[w];
        out[row] = total;
    }
}

}  // namespace

extern "C" void c12_bf16_gemv_cuda_launch(
    int rows, int dim, const uint8_t* m8, const uint8_t* e4, const uint8_t* eb, const float* x,
    float* out, cudaStream_t stream
) {
    if (rows <= 0 || dim <= 1) return;
    const bool vec_ok = (dim % 16 == 0)
        && ((((uintptr_t)m8 | (uintptr_t)e4 | (uintptr_t)x | (uintptr_t)out) & 15u) == 0u);
    if (vec_ok) {
        c12_gemv_row_vec_kernel<<<rows, kBlock, 0, stream>>>(rows, dim, m8, e4, eb, x, out);
    } else {
        c12_gemv_row_generic_kernel<<<rows, kBlock, 0, stream>>>(rows, dim, m8, e4, eb, x, out);
    }
}
