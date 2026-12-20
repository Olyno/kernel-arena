#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

/*
 * Symmetric BW16 (RM(1,4)) fixed-rate 1.600-bpw MoE GEMV — CUDA SM121 champion.
 *
 * Uses 16 warps/CTA, half2 XOR/AND dot for c=1 ({-1,+1}), and batched rem32
 * __ffs with branchless FP32 sign-XOR from SMEM for sparse c=0 ({-2,0,+2}).
 * Handles any K divisible by 160; uses coalesced SoA 2x uint4 streaming loads
 * for every full 32-tile group (5120 columns, uint4 word base rp + blk*64) and
 * packed fallback for tails.
 *
 * Fused epilogue variants (zero extra global-memory pass over `out`, decode
 * loop untouched so the proven register budget holds -> zero PTX spills):
 *   sym_bw16_gemv_sparse_cuda_launch     — per-row CSR outlier correction
 *     (row_ptr/col_idx/val) drained by the owning lane before the store.
 *   sym_bw16_topk6_sparse_cuda_launch    — TOPK=6 grouped-expert dispatch, one
 *     warp per token walking its 6 expert rows with routing weights folded
 *     into the accumulator; single write per token.
 */

namespace {

__device__ __forceinline__ uint32_t rm14_mask16(uint32_t m) {
    uint32_t c = (0u - ((m >> 4) & 1u)) & 0xFFFFu;
    c ^= (0u - (m & 1u)) & 0xAAAAu;
    c ^= (0u - ((m >> 1) & 1u)) & 0xCCCCu;
    c ^= (0u - ((m >> 2) & 1u)) & 0xF0F0u;
    c ^= (0u - ((m >> 3) & 1u)) & 0xFF00u;
    return c;
}

__device__ __forceinline__ uint32_t get_b0(const uint4& v0, const uint4& v1, int j) {
    switch (j) {
        case 0: return v0.x & 0xFFFFu;
        case 1: return v0.x >> 16;
        case 2: return v0.y & 0xFFFFu;
        case 3: return v0.y >> 16;
        case 4: return v0.z & 0xFFFFu;
        case 5: return v0.z >> 16;
        case 6: return v0.w & 0xFFFFu;
        case 7: return v0.w >> 16;
        case 8: return v1.x & 0xFFFFu;
        default: return v1.x >> 16;
    }
}

__device__ __forceinline__ uint32_t get_m5(const uint4& v1, int j) {
    if (j < 6) return (v1.y >> (j * 5)) & 0x1Fu;
    return (v1.z >> ((j - 6) * 5)) & 0x1Fu;
}

__device__ __forceinline__ void dot16_c1_h2(
    uint32_t c16,
    uint32_t b0,
    const uint4* __restrict__ xp,
    half2& h1
) {
    uint4 a = xp[0];
    uint4 b = xp[1];
    uint32_t xs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lo = 2 * i;
        int hi = 2 * i + 1;
        uint32_t s_lo = ((b0 >> lo) & 1u) ? 0x0000u : 0x8000u;
        uint32_t s_hi = ((b0 >> hi) & 1u) ? 0x00000000u : 0x80000000u;
        uint32_t c_lo = ((c16 >> lo) & 1u) ? 0xFFFFu : 0x0000u;
        uint32_t c_hi = ((c16 >> hi) & 1u) ? 0xFFFF0000u : 0x00000000u;
        uint32_t vv = (xs[i] ^ (s_lo | s_hi)) & (c_lo | c_hi);
        h1 = __hadd2(h1, *reinterpret_cast<const half2*>(&vv));
    }
}

__device__ __forceinline__ float drain_rem32(
    uint32_t rem32,
    uint32_t s2_lo,
    uint32_t s2_hi,
    uint32_t& pos,
    const uint32_t* __restrict__ xf_base
) {
    float acc = 0.0f;
    uint32_t cnt = __popc(rem32);
    if (pos + cnt <= 44u) {
        uint32_t bits = (pos < 32u) ? __funnelshift_r(s2_lo, s2_hi, pos) : (s2_hi >> (pos - 32u));
        while (rem32) {
            int idx = __ffs(rem32) - 1;
            rem32 &= rem32 - 1u;
            uint32_t xv = xf_base[idx];
            acc += __uint_as_float(xv ^ (((bits & 1u) ^ 1u) << 31));
            bits >>= 1;
        }
        pos += cnt;
    } else {
        while (rem32) {
            int idx = __ffs(rem32) - 1;
            rem32 &= rem32 - 1u;
            uint32_t bit = 0u;
            if (pos < 44u) {
                bit = (pos < 32u) ? ((s2_lo >> pos) & 1u) : ((s2_hi >> (pos - 32u)) & 1u);
                pos++;
            }
            uint32_t xv = xf_base[idx];
            acc += __uint_as_float(xv ^ (((bit & 1u) ^ 1u) << 31));
        }
    }
    return acc;
}

/* Warp-decodes weight row `row` and returns the butterfly-reduced accumulator
 * (lane 0 holds the total) without applying row_scale. */
__device__ __forceinline__ float warp_row_acc(
    int row,
    int n_tiles,
    const uint4* __restrict__ w_packed,
    const __half* sxh,
    const uint32_t* sxf,
    int lane
) {
    const size_t u4_per_row = static_cast<size_t>(n_tiles) * 2u;
    const uint4* rp = w_packed + static_cast<size_t>(row) * u4_per_row;
    const uint4* sxu = reinterpret_cast<const uint4*>(sxh);

    float f1 = 0.0f, f2 = 0.0f;

    const int full_blks = n_tiles >> 5;
    for (int blk = 0; blk < full_blks; ++blk) {
        half2 h1 = __float2half2_rn(0.0f);
        const uint4* bp = rp + static_cast<size_t>(blk) * 64u;
        uint4 v0 = __ldcs(bp + lane);
        uint4 v1 = __ldcs(bp + lane + 32);
        uint32_t s2_lo = (v1.z >> 20) | (v1.w << 12);
        uint32_t s2_hi = (v1.w >> 20);
        uint32_t pos = 0u;
        const int g0 = (blk * 32 + lane) * 10;
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int j0 = p * 2;
            int j1 = j0 + 1;
            uint32_t b0_a = get_b0(v0, v1, j0);
            uint32_t c_a = rm14_mask16(get_m5(v1, j0));
            uint32_t b0_b = get_b0(v0, v1, j1);
            uint32_t c_b = rm14_mask16(get_m5(v1, j1));
            dot16_c1_h2(c_a, b0_a, sxu + (g0 + j0) * 2, h1);
            dot16_c1_h2(c_b, b0_b, sxu + (g0 + j1) * 2, h1);
            uint32_t rem32 = ((~c_a) & b0_a) | (((~c_b) & b0_b) << 16);
            f2 += drain_rem32(rem32, s2_lo, s2_hi, pos, sxf + (g0 + j0) * 16);
        }
        float2 fh = __half22float2(h1); f1 += fh.x + fh.y;
    }

    const int tail_start = full_blks * 32;
    for (int t = tail_start + lane; t < n_tiles; t += 32) {
        half2 h1 = __float2half2_rn(0.0f);
        uint4 v0 = __ldcs(rp + t * 2);
        uint4 v1 = __ldcs(rp + t * 2 + 1);
        uint32_t s2_lo = (v1.z >> 20) | (v1.w << 12);
        uint32_t s2_hi = (v1.w >> 20);
        uint32_t pos = 0u;
        const int g0 = t * 10;
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int j0 = p * 2;
            int j1 = j0 + 1;
            uint32_t b0_a = get_b0(v0, v1, j0);
            uint32_t c_a = rm14_mask16(get_m5(v1, j0));
            uint32_t b0_b = get_b0(v0, v1, j1);
            uint32_t c_b = rm14_mask16(get_m5(v1, j1));
            dot16_c1_h2(c_a, b0_a, sxu + (g0 + j0) * 2, h1);
            dot16_c1_h2(c_b, b0_b, sxu + (g0 + j1) * 2, h1);
            uint32_t rem32 = ((~c_a) & b0_a) | (((~c_b) & b0_b) << 16);
            f2 += drain_rem32(rem32, s2_lo, s2_hi, pos, sxf + (g0 + j0) * 16);
        }
        float2 fh = __half22float2(h1); f1 += fh.x + fh.y;
    }

    float acc = f1 + 2.0f * f2;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

/* CSR outlier correction drained by the owning lane into the row accumulator. */
__device__ __forceinline__ float csr_epilogue(
    int row,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const float* __restrict__ val,
    const float* __restrict__ x
) {
    float s = 0.0f;
    const int32_t j0 = row_ptr[row];
    const int32_t j1 = row_ptr[row + 1];
    for (int32_t j = j0; j < j1; ++j) {
        s = fmaf(val[j], x[col_idx[j]], s);
    }
    return s;
}

__device__ __forceinline__ void load_x_smem(
    int K,
    const float* __restrict__ x,
    __half* sxh,
    uint32_t* sxf,
    int tid,
    int nthreads
) {
    for (int i = tid; i < K; i += nthreads) {
        __half h = __float2half(x[i]);
        sxh[i] = h;
        sxf[i] = __float_as_uint(__half2float(h));
    }
}

template <int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void sym_bw16_gemv_rem32_kernel(
    int N,
    int K,
    const float* __restrict__ x,
    const uint4* __restrict__ w_packed,
    const float* __restrict__ row_scale,
    float* __restrict__ out
) {
    extern __shared__ uint8_t smem[];
    __half* sxh = reinterpret_cast<__half*>(smem);
    const size_t sxh_bytes = ((size_t)K * sizeof(__half) + 15u) & ~size_t(15u);
    uint32_t* sxf = reinterpret_cast<uint32_t*>(smem + sxh_bytes);

    const int tid = static_cast<int>(threadIdx.y * 32u + threadIdx.x);
    load_x_smem(K, x, sxh, sxf, tid, WARPS_PER_CTA * 32);
    __syncthreads();

    const int gid = static_cast<int>(blockIdx.x * WARPS_PER_CTA + threadIdx.y);
    if (gid >= N) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float acc = warp_row_acc(gid, K / 160, w_packed, sxh, sxf, lane);
    if (lane == 0) out[gid] = acc * row_scale[gid];
}

template <int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void sym_bw16_gemv_sparse_kernel(
    int N,
    int K,
    const float* __restrict__ x,
    const uint4* __restrict__ w_packed,
    const float* __restrict__ row_scale,
    float* __restrict__ out,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const float* __restrict__ val
) {
    extern __shared__ uint8_t smem[];
    __half* sxh = reinterpret_cast<__half*>(smem);
    const size_t sxh_bytes = ((size_t)K * sizeof(__half) + 15u) & ~size_t(15u);
    uint32_t* sxf = reinterpret_cast<uint32_t*>(smem + sxh_bytes);

    const int tid = static_cast<int>(threadIdx.y * 32u + threadIdx.x);
    load_x_smem(K, x, sxh, sxf, tid, WARPS_PER_CTA * 32);
    __syncthreads();

    const int gid = static_cast<int>(blockIdx.x * WARPS_PER_CTA + threadIdx.y);
    if (gid >= N) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float acc = warp_row_acc(gid, K / 160, w_packed, sxh, sxf, lane);
    if (lane == 0) {
        const float fixed = acc + csr_epilogue(gid, row_ptr, col_idx, val, x);
        out[gid] = fixed * row_scale[gid];
    }
}

template <int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void sym_bw16_topk6_sparse_kernel(
    int T,
    int K,
    const float* __restrict__ x,
    const uint4* __restrict__ w_packed,
    const float* __restrict__ row_scale,
    float* __restrict__ out,
    const int32_t* __restrict__ expert_row,
    const float* __restrict__ route_weight,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const float* __restrict__ val
) {
    extern __shared__ uint8_t smem[];
    __half* sxh = reinterpret_cast<__half*>(smem);
    const size_t sxh_bytes = ((size_t)K * sizeof(__half) + 15u) & ~size_t(15u);
    uint32_t* sxf = reinterpret_cast<uint32_t*>(smem + sxh_bytes);

    const int tid = static_cast<int>(threadIdx.y * 32u + threadIdx.x);
    load_x_smem(K, x, sxh, sxf, tid, WARPS_PER_CTA * 32);
    __syncthreads();

    const int tok = static_cast<int>(blockIdx.x * WARPS_PER_CTA + threadIdx.y);
    if (tok >= T) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int n_tiles = K / 160;

    float token_acc = 0.0f;
    for (int k = 0; k < 6; ++k) {
        const int r = expert_row[tok * 6 + k];
        const float acc = warp_row_acc(r, n_tiles, w_packed, sxh, sxf, lane);
        if (lane == 0) {
            const float fixed = acc + csr_epilogue(r, row_ptr, col_idx, val, x);
            token_acc = fmaf(route_weight[tok * 6 + k], fixed * row_scale[r], token_acc);
        }
    }
    if (lane == 0) out[tok] = token_acc;
}

template <typename KernelFn>
inline void maybe_raise_smem(KernelFn fn, size_t smem_bytes) {
    if (smem_bytes > 49152u) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    }
}

}  // namespace

extern "C" void sym_bw16_gemv_cuda_launch(
    int N,
    int K,
    const float* x,
    const uint8_t* w_packed,
    const float* row_scale,
    float* out,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (K % 160) != 0) return;
    constexpr int kWarps = 16;
    const size_t sxh_bytes = ((size_t)K * sizeof(__half) + 15u) & ~size_t(15u);
    const size_t smem_bytes = sxh_bytes + (size_t)K * sizeof(uint32_t);
    dim3 block(32, kWarps);
    dim3 grid(static_cast<unsigned>((N + kWarps - 1) / kWarps));
    maybe_raise_smem(sym_bw16_gemv_rem32_kernel<kWarps>, smem_bytes);
    sym_bw16_gemv_rem32_kernel<kWarps><<<grid, block, smem_bytes, stream>>>(
        N, K, x, reinterpret_cast<const uint4*>(w_packed), row_scale, out
    );
}

extern "C" void sym_bw16_gemv_sparse_cuda_launch(
    int N,
    int K,
    const float* x,
    const uint8_t* w_packed,
    const float* row_scale,
    float* out,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const float* val,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (K % 160) != 0) return;
    constexpr int kWarps = 16;
    const size_t sxh_bytes = ((size_t)K * sizeof(__half) + 15u) & ~size_t(15u);
    const size_t smem_bytes = sxh_bytes + (size_t)K * sizeof(uint32_t);
    dim3 block(32, kWarps);
    dim3 grid(static_cast<unsigned>((N + kWarps - 1) / kWarps));
    maybe_raise_smem(sym_bw16_gemv_sparse_kernel<kWarps>, smem_bytes);
    sym_bw16_gemv_sparse_kernel<kWarps><<<grid, block, smem_bytes, stream>>>(
        N, K, x, reinterpret_cast<const uint4*>(w_packed), row_scale, out,
        row_ptr, col_idx, val
    );
}

extern "C" void sym_bw16_topk6_sparse_cuda_launch(
    int T,
    int K,
    const float* x,
    const uint8_t* w_packed,
    const float* row_scale,
    float* out,
    const int32_t* expert_row,
    const float* route_weight,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const float* val,
    cudaStream_t stream
) {
    if (T <= 0 || K <= 0 || (K % 160) != 0) return;
    constexpr int kWarps = 16;
    const size_t sxh_bytes = ((size_t)K * sizeof(__half) + 15u) & ~size_t(15u);
    const size_t smem_bytes = sxh_bytes + (size_t)K * sizeof(uint32_t);
    dim3 block(32, kWarps);
    dim3 grid(static_cast<unsigned>((T + kWarps - 1) / kWarps));
    maybe_raise_smem(sym_bw16_topk6_sparse_kernel<kWarps>, smem_bytes);
    sym_bw16_topk6_sparse_kernel<kWarps><<<grid, block, smem_bytes, stream>>>(
        T, K, x, reinterpret_cast<const uint4*>(w_packed), row_scale, out,
        expert_row, route_weight, row_ptr, col_idx, val
    );
}
