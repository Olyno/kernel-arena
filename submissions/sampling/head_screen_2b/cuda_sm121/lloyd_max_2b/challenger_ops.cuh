// SPDX-License-Identifier: Apache-2.0
// Device primitives for the SM121a 2-bit Lloyd-Max / MSB bitplane LM-head challenger.
// Pure geometry-parameterized helpers: exact E2M1/E4M3 decoding, evict-first streaming
// loads, carry-safe branchless bitplane-to-INT8 expansion, warp/block reductions,
// monotonic ordered keys, activation quantization, and exact NVFP4 dot product.
#ifndef HEAD_SCREEN_2B_CHALLENGER_OPS_CUH
#define HEAD_SCREEN_2B_CHALLENGER_OPS_CUH

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace hs2 {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxM = 64;
constexpr int kMaxRescore = 512;
constexpr int kRowChunk = 4;
constexpr int kMaxGrid = 192;

struct alignas(16) Top1Entry {
    int32_t id;
    float score;
    float hi;
    float second_hi;
};

__device__ __forceinline__ Top1Entry top1_empty() {
    Top1Entry entry;
    entry.id = -1;
    entry.score = -INFINITY;
    entry.hi = -INFINITY;
    entry.second_hi = -INFINITY;
    return entry;
}

__device__ __forceinline__ Top1Entry top1_merge(const Top1Entry lhs, const Top1Entry rhs) {
    if (lhs.id < 0) return rhs;
    if (rhs.id < 0) return lhs;

    const bool take_lhs = (lhs.score > rhs.score) || (lhs.score == rhs.score && lhs.id < rhs.id);
    Top1Entry merged;
    if (take_lhs) {
        merged.id = lhs.id;
        merged.score = lhs.score;
        merged.hi = lhs.hi;
        merged.second_hi = fmaxf(lhs.second_hi, fmaxf(rhs.hi, rhs.second_hi));
    } else {
        merged.id = rhs.id;
        merged.score = rhs.score;
        merged.hi = rhs.hi;
        merged.second_hi = fmaxf(rhs.second_hi, fmaxf(lhs.hi, lhs.second_hi));
    }

    return merged;
}

__device__ __forceinline__ float e2m1_to_f32(const uint32_t nib) {
    const uint32_t code = nib & 0x07u;
    const uint32_t mag = (code <= 1u)
        ? (code * 0x3F000000u)
        : ((((code >> 1) + 126u) << 23) | ((code & 1u) << 22));
    return __uint_as_float((nib & 0x08u) ? (mag | 0x80000000u) : mag);
}

__device__ __forceinline__ float e4m3_to_f32(const uint8_t byte) {
    const uint32_t exp = (static_cast<uint32_t>(byte) >> 3) & 0x0Fu;
    const uint32_t man = static_cast<uint32_t>(byte) & 0x07u;
    const uint32_t sgn = (static_cast<uint32_t>(byte) & 0x80u) << 24;
    if (exp == 15u && man == 7u) return 0.0f;

    if (exp == 0u) {
        const float sub = static_cast<float>(man) * 0x1p-9f;
        return sgn ? -sub : sub;
    }

    return __uint_as_float(((exp + 120u) << 23) | (man << 20) | sgn);
}

__device__ __forceinline__ uint64_t evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_evict_u4(const uint4* ptr, const uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 out;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(policy)
    );
    return out;
#else
    (void)policy;
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t dp4a_u32(const uint32_t lhs, const uint32_t rhs, const uint32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return static_cast<uint32_t>(__dp4a(static_cast<int>(lhs), static_cast<int>(rhs), static_cast<int>(acc)));
#else
    const int8_t* lhs_bytes = reinterpret_cast<const int8_t*>(&lhs);
    const int8_t* rhs_bytes = reinterpret_cast<const int8_t*>(&rhs);
    return acc + static_cast<uint32_t>(
        static_cast<int>(lhs_bytes[0]) * rhs_bytes[0] + static_cast<int>(lhs_bytes[1]) * rhs_bytes[1]
        + static_cast<int>(lhs_bytes[2]) * rhs_bytes[2] + static_cast<int>(lhs_bytes[3]) * rhs_bytes[3]
    );
#endif
}

// Expand 4 MSB sign bits (bit i = 1 -> -1, 0 -> +1) into 4 packed signed INT8 lanes.
__device__ __forceinline__ uint32_t expand_1b_s8(const uint32_t sign_nib) {
    const uint32_t lanes = ((sign_nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    return 0x01010101u ^ (lanes * 0xFEu);
}

// Expand 4 (sign, magnitude) bitplane pairs into 4 packed INT8 values in {-c1, -c0, +c0, +c1}.
// Carry-safe for all c0, c1 in [0..127] (including c0 == 0).
__device__ __forceinline__ uint32_t expand_2b_s8(
    const uint32_t sign_nib,
    const uint32_t mag_nib,
    const uint32_t c0_splat,
    const uint32_t d_mag
) {
    const uint32_t s_lanes = ((sign_nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m_lanes = ((mag_nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t wpos = m_lanes * d_mag + c0_splat;
    const uint32_t nonzero = ((wpos + 0x7F7F7F7Fu) & 0x80808080u) >> 7;
    const uint32_t neg = s_lanes & nonzero;
    const uint32_t mask = neg * 0xFFu;
    return (wpos ^ mask) + neg;
}

__device__ __forceinline__ float warp_sum_f32(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    return val;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    return val;
}

__device__ __forceinline__ float warp_max_f32(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        if (other > val) val = other;
    }

    return val;
}

__device__ __forceinline__ float block_sum_f32(float val, float* s_red, const int tid) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    val = warp_sum_f32(val);
    if (lane == 0) s_red[wid] = val;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total += s_red[w];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float block_max_f32(float val, float* s_red, const int tid) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    val = warp_max_f32(val);
    if (lane == 0) s_red[wid] = val;
    __syncthreads();

    float best = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (s_red[w] > best) best = s_red[w];
    }

    __syncthreads();
    return best;
}

__device__ __forceinline__ uint16_t f32_to_ord16(const float val) {
    const uint16_t bf = __bfloat16_as_ushort(__float2bfloat16(val));
    if ((bf & 0x7F80u) == 0x7F80u && (bf & 0x007Fu) != 0u) return 0u;

    const uint16_t mask = (bf & 0x8000u) ? 0xFFFFu : 0x8000u;
    return static_cast<uint16_t>(bf ^ mask);
}

__device__ __forceinline__ float ord16_upper_f32(const uint16_t ord) {
    const uint16_t hi_ord = (ord < 0xFF7Fu) ? static_cast<uint16_t>(ord + 1u) : ord;
    const uint16_t mask = (hi_ord & 0x8000u) ? 0x8000u : 0xFFFFu;
    const uint16_t bf = static_cast<uint16_t>(hi_ord ^ mask);
    const float val = __uint_as_float(static_cast<uint32_t>(bf) << 16);
    return val + fabsf(val) * (1.0f / 128.0f) + 1e-6f;
}

__device__ __forceinline__ uint32_t f32_to_ord32(float val) {
    if (!(val == val)) return 0u;
    if (val == 0.0f) val = 0.0f;
    const uint32_t bits = __float_as_uint(val);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float nvfp4_dot16(const uint32_t w0, const uint32_t w1, const float* __restrict__ xp) {
    const uint32_t words[2] = {w0, w1};
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t packed = words[i];
        const float4 xlo = __ldg(reinterpret_cast<const float4*>(xp + i * 8));
        const float4 xhi = __ldg(reinterpret_cast<const float4*>(xp + i * 8 + 4));
        sum = fmaf(e2m1_to_f32(packed), xlo.x, sum);
        sum = fmaf(e2m1_to_f32(packed >> 4), xlo.y, sum);
        sum = fmaf(e2m1_to_f32(packed >> 8), xlo.z, sum);
        sum = fmaf(e2m1_to_f32(packed >> 12), xlo.w, sum);
        sum = fmaf(e2m1_to_f32(packed >> 16), xhi.x, sum);
        sum = fmaf(e2m1_to_f32(packed >> 20), xhi.y, sum);
        sum = fmaf(e2m1_to_f32(packed >> 24), xhi.z, sum);
        sum = fmaf(e2m1_to_f32(packed >> 28), xhi.w, sum);
    }

    return sum;
}

__global__ void __launch_bounds__(kThreads) prep_x_k(
    const int hidden_dim,
    const float* __restrict__ x,
    int8_t* __restrict__ qx,
    float* __restrict__ s_x,
    float* __restrict__ x_norm,
    float* __restrict__ err_x
) {
    __shared__ float s_red[kWarps];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(hidden_dim);
    int8_t* qx_row = qx + static_cast<size_t>(row) * static_cast<size_t>(hidden_dim);

    float local_max = 0.0f;
    float local_nsq = 0.0f;
    for (int col = tid; col < hidden_dim; col += kThreads) {
        const float xv = __ldg(x_row + col);
        const float ax = fabsf(xv);
        if (ax > local_max) local_max = ax;
        local_nsq = fmaf(xv, xv, local_nsq);
    }

    const float amax = block_max_f32(local_max, s_red, tid);
    const float nsq = block_sum_f32(local_nsq, s_red, tid);
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = 1.0f / scale;

    float local_esq = 0.0f;
    for (int col = tid; col < hidden_dim; col += kThreads) {
        const float xv = __ldg(x_row + col);
        int qval = __float2int_rn(xv * inv);
        if (qval > 127) qval = 127;
        if (qval < -127) qval = -127;
        qx_row[col] = static_cast<int8_t>(qval);
        const float diff = xv - scale * static_cast<float>(qval);
        local_esq = fmaf(diff, diff, local_esq);
    }

    const float esq = block_sum_f32(local_esq, s_red, tid);
    if (tid == 0) {
        s_x[row] = scale;
        x_norm[row] = sqrtf(nsq);
        err_x[row] = sqrtf(esq) * (1.0f + 1e-4f) + 1e-6f;
    }
}

__global__ void __launch_bounds__(kThreads) max_float_k(
    const int count,
    const float* __restrict__ arr,
    float* __restrict__ out_max
) {
    __shared__ float s_red[kWarps];
    const int tid = static_cast<int>(threadIdx.x);
    float local = 0.0f;

    for (int i = tid; i < count; i += kThreads) {
        const float val = __ldg(arr + i);
        if (val > local) local = val;
    }

    const float best = block_max_f32(local, s_red, tid);
    if (tid == 0) out_max[0] = best;
}

}  // namespace hs2

#endif  // HEAD_SCREEN_2B_CHALLENGER_OPS_CUH
