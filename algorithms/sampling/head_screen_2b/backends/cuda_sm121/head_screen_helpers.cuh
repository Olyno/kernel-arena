// SPDX-License-Identifier: Apache-2.0
// Device helpers for SM121a split-bitplane 2-bit LM head screener:
// exact E2M1/E4M3 decoding, evict-first streaming loads, branchless bitplane-to-INT8
// expansion, warp/block reductions, PTX mma.sync wrappers, and ordered BF16 keys.
#ifndef HEAD_SCREEN_HELPERS_CUH
#define HEAD_SCREEN_HELPERS_CUH

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kHsThreads = 256;
constexpr int kHsWarps = kHsThreads / 32;
constexpr int kHsMaxM = 64;
constexpr int kHsHistBins = 4096;
constexpr int kHsMaxC1 = 8192;
constexpr int kHsMaxRescore = 512;

__device__ __forceinline__ float hs_e2m1_to_f32(const uint32_t nib) {
    const uint32_t q = nib & 0x07u;
    const uint32_t mag = (q <= 1u)
        ? (q * 0x3F000000u)
        : ((((q >> 1) + 126u) << 23) | ((q & 1u) << 22));
    return __uint_as_float((nib & 0x08u) ? (mag | 0x80000000u) : mag);
}

__device__ __forceinline__ float hs_e4m3_to_f32(const uint8_t byte) {
    const uint32_t exp = (static_cast<uint32_t>(byte) >> 3) & 0x0Fu;
    const uint32_t man = static_cast<uint32_t>(byte) & 0x07u;
    const uint32_t sgn = (static_cast<uint32_t>(byte) & 0x80u) << 24;
    if (exp == 15u && man == 7u) return 0.0f;

    if (exp == 0u) {
        const float val = static_cast<float>(man) * 0x1p-9f;
        return sgn ? -val : val;
    }

    return __uint_as_float(((exp + 120u) << 23) | (man << 20) | sgn);
}

__device__ __forceinline__ uint64_t hs_evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 hs_ld_evict_u4(const uint4* ptr, const uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 out;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(pol)
    );
    return out;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t hs_dp4a(const uint32_t a, const uint32_t b, const uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return static_cast<uint32_t>(__dp4a(
        static_cast<int>(a),
        static_cast<int>(b),
        static_cast<int>(c)
    ));
#else
    const int8_t* ap = reinterpret_cast<const int8_t*>(&a);
    const int8_t* bp = reinterpret_cast<const int8_t*>(&b);
    return c + static_cast<uint32_t>(
        static_cast<int>(ap[0]) * bp[0] + static_cast<int>(ap[1]) * bp[1]
        + static_cast<int>(ap[2]) * bp[2] + static_cast<int>(ap[3]) * bp[3]
    );
#endif
}

// Expand 4 sign bits (bit i = 1 -> -1, 0 -> +1) into 4 packed signed int8 bytes.
__device__ __forceinline__ uint32_t hs_exp1_s8(const uint32_t s_nib) {
    const uint32_t m = ((s_nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    return 0x01010101u ^ (m * 0xFEu);
}

// Expand 4 (sign, mag) bits into 4 packed signed int8 bytes in {-c1, -c0, +c0, +c1}.
// Carry-safe for all c0, c1 in [0..127] (including c0 == 0).
__device__ __forceinline__ uint32_t hs_exp2_s8(
    const uint32_t s_nib,
    const uint32_t m_nib,
    const uint32_t c0_splat,
    const uint32_t d_mag
) {
    const uint32_t ms = ((s_nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t mm = ((m_nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t wpos = mm * d_mag + c0_splat;
    const uint32_t nz = ((wpos + 0x7F7F7F7Fu) & 0x80808080u) >> 7;
    const uint32_t neg = ms & nz;
    const uint32_t mask = neg * 0xFFu;
    return (wpos ^ mask) + neg;
}

__device__ __forceinline__ void hs_mma_s8_m16n8k32(
    int32_t (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

__device__ __forceinline__ void hs_mma_bf16_m16n8k16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

__device__ __forceinline__ float hs_warp_sum_f32(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    return val;
}

__device__ __forceinline__ int32_t hs_warp_sum_i32(int32_t val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    return val;
}

__device__ __forceinline__ float hs_warp_max_f32(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        if (other > val) val = other;
    }
    return val;
}

__device__ __forceinline__ float hs_block_sum_f32(float val, float* s_red, const int tid) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    val = hs_warp_sum_f32(val);
    if (lane == 0) s_red[wid] = val;
    __syncthreads();

    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kHsWarps; ++w) tot += s_red[w];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float hs_block_max_f32(float val, float* s_red, const int tid) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    val = hs_warp_max_f32(val);
    if (lane == 0) s_red[wid] = val;
    __syncthreads();

    float best = 0.0f;
#pragma unroll
    for (int w = 0; w < kHsWarps; ++w) {
        if (s_red[w] > best) best = s_red[w];
    }
    __syncthreads();
    return best;
}

// Monotonic 16-bit ordered BF16 key (preserves full FP32 exponent range).
__device__ __forceinline__ uint16_t hs_f32_to_ord16(const float val) {
    const uint16_t bf = __bfloat16_as_ushort(__float2bfloat16(val));
    if ((bf & 0x7F80u) == 0x7F80u && (bf & 0x007Fu) != 0u) return 0u;

    const uint16_t mask = (bf & 0x8000u) ? 0xFFFFu : 0x8000u;
    return static_cast<uint16_t>(bf ^ mask);
}

// Upper FP32 bound for any float mapped into ordered 16-bit BF16 bucket `ord`.
// Uses the upper edge of the bucket (ord+1 -> bf16) rounded conservatively upward.
__device__ __forceinline__ float hs_ord16_upper_f32(const uint16_t ord) {
    const uint16_t hi_ord = (ord < 0xFF7Fu) ? static_cast<uint16_t>(ord + 1u) : ord;
    const uint16_t mask = (hi_ord & 0x8000u) ? 0x8000u : 0xFFFFu;
    const uint16_t bf = static_cast<uint16_t>(hi_ord ^ mask);
    const float val = __uint_as_float(static_cast<uint32_t>(bf) << 16);
    const float pad = fabsf(val) * (1.0f / 128.0f) + 1e-6f;
    return val + pad;
}

__device__ __forceinline__ uint32_t hs_pack_bf16x2_u32(const float lo, const float hi) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

__device__ __forceinline__ float hs_nvfp4_dot16(
    const uint32_t w0,
    const uint32_t w1,
    const float* __restrict__ xp
) {
    const uint32_t words[2] = {w0, w1};
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t pk = words[i];
        const float4 xlo = __ldg(reinterpret_cast<const float4*>(xp + i * 8));
        const float4 xhi = __ldg(reinterpret_cast<const float4*>(xp + i * 8 + 4));
        sum = fmaf(hs_e2m1_to_f32(pk), xlo.x, sum);
        sum = fmaf(hs_e2m1_to_f32(pk >> 4), xlo.y, sum);
        sum = fmaf(hs_e2m1_to_f32(pk >> 8), xlo.z, sum);
        sum = fmaf(hs_e2m1_to_f32(pk >> 12), xlo.w, sum);
        sum = fmaf(hs_e2m1_to_f32(pk >> 16), xhi.x, sum);
        sum = fmaf(hs_e2m1_to_f32(pk >> 20), xhi.y, sum);
        sum = fmaf(hs_e2m1_to_f32(pk >> 24), xhi.z, sum);
        sum = fmaf(hs_e2m1_to_f32(pk >> 28), xhi.w, sum);
    }
    return sum;
}

__device__ __forceinline__ void hs_topk_insert_dev(
    const int topk,
    int32_t* ids,
    float* vals,
    const int32_t cand_id,
    const float cand_val
) {
    if (ids[topk - 1] >= 0) {
        if (cand_val < vals[topk - 1]) return;
        if (cand_val == vals[topk - 1] && cand_id >= ids[topk - 1]) return;
    }

    int pos = topk - 1;
    while (pos > 0) {
        const int prev = pos - 1;
        if (
            ids[prev] >= 0
            && (cand_val < vals[prev] || (cand_val == vals[prev] && cand_id > ids[prev]))
        ) {
            break;
        }

        ids[pos] = ids[prev];
        vals[pos] = vals[prev];
        --pos;
    }

    ids[pos] = cand_id;
    vals[pos] = cand_val;
}

__global__ void __launch_bounds__(kHsThreads) hs_prep_x_k(
    const int K,
    const float* __restrict__ x,
    int8_t* __restrict__ qx,
    __nv_bfloat16* __restrict__ bx,
    float* __restrict__ s_x,
    float* __restrict__ x_norm,
    float* __restrict__ err_x
) {
    __shared__ float s_red[kHsWarps];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(K);
    int8_t* qx_row = qx + static_cast<size_t>(row) * static_cast<size_t>(K);
    __nv_bfloat16* bx_row = bx + static_cast<size_t>(row) * static_cast<size_t>(K);

    float local_max = 0.0f;
    float local_nsq = 0.0f;
    for (int col = tid; col < K; col += kHsThreads) {
        const float xv = __ldg(x_row + col);
        const float ax = fabsf(xv);
        if (ax > local_max) local_max = ax;
        local_nsq = fmaf(xv, xv, local_nsq);
        bx_row[col] = __float2bfloat16(xv);
    }

    const float amax = hs_block_max_f32(local_max, s_red, tid);
    const float nsq = hs_block_sum_f32(local_nsq, s_red, tid);
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = 1.0f / scale;

    float local_esq = 0.0f;
    for (int col = tid; col < K; col += kHsThreads) {
        const float xv = __ldg(x_row + col);
        int q = __float2int_rn(xv * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qx_row[col] = static_cast<int8_t>(q);
        const float diff = xv - scale * static_cast<float>(q);
        local_esq = fmaf(diff, diff, local_esq);
    }

    const float esq = hs_block_sum_f32(local_esq, s_red, tid);
    if (tid == 0) {
        s_x[row] = scale;
        x_norm[row] = sqrtf(nsq);
        err_x[row] = sqrtf(esq) * (1.0f + 1e-4f) + 1e-6f;
    }
}

__global__ void __launch_bounds__(kHsThreads) hs_max_float_k(
    const int n,
    const float* __restrict__ arr,
    float* __restrict__ out_max
) {
    __shared__ float s_red[kHsWarps];
    const int tid = static_cast<int>(threadIdx.x);
    float local = 0.0f;

    for (int i = tid; i < n; i += kHsThreads) {
        const float v = __ldg(arr + i);
        if (v > local) local = v;
    }

    const float best = hs_block_max_f32(local, s_red, tid);
    if (tid == 0) out_max[0] = best;
}

}  // namespace

#endif  // HEAD_SCREEN_HELPERS_CUH
