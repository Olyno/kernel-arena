#pragma once

// SM121a LUT-free FITQ 2.0 activation prep, cp.async-pipelined M=1 GEMV, reduce, fallback.

#include "fitq_decode.cuh"
#include "fitq_gemm_tc.cuh"

namespace fitq2 {

// Cast FP32 activations [M, K] -> XOR-swizzled FP16 [M, K] and compute FP32 row sums sum_x[M].
__global__ void __launch_bounds__(256)
fitq_prep_x_kernel(
    const int M,
    const int K,
    const float* __restrict__ x,
    __half* __restrict__ x_h,
    float* __restrict__ sum_x
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) return;

    const int tx = static_cast<int>(threadIdx.x);
    const int k4 = K >> 2;
    const float4* x_row4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * K);
    __half* xh_row = x_h + static_cast<size_t>(row) * K;
    const int swz_off = (row & 7) << 3;

    float local_sum = 0.0f;
    for (int idx4 = tx; idx4 < k4; idx4 += 256) {
        const float4 fv = __ldg(x_row4 + idx4);
        const __half2 h01 = __floats2half2_rn(fv.x, fv.y);
        const __half2 h23 = __floats2half2_rn(fv.z, fv.w);
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        local_sum += (f01.x + f01.y) + (f23.x + f23.y);

        const int aq_tot = idx4 << 2;
        const int k64 = aq_tot & ~63;
        const int aq = aq_tot & 63;
        const uint2 pair = make_uint2(
            *reinterpret_cast<const unsigned*>(&h01),
            *reinterpret_cast<const unsigned*>(&h23)
        );
        *reinterpret_cast<uint2*>(xh_row + k64 + (aq ^ swz_off)) = pair;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }

    __shared__ float s_part[8];
    if ((tx & 31) == 0) s_part[tx >> 5] = local_sum;
    __syncthreads();

    if (tx == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            total += s_part[i];
        }
        sum_x[row] = total;
    }
}

// Coalesced 3-stage cp.async.cg M=1 GEMV: 1 warp per 16-row N-tile, hoisted StepMeta, exact FP32.
template <int MODE, int WARPS, int SLAB_TILES, int STAGES, typename OutT>
__global__ void __launch_bounds__(WARPS * 32, 4)
fitq_gemv_m1_pipe_kernel(
    const int N,
    const int K,
    const float unit,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const float* __restrict__ x,
    OutT* __restrict__ out
) {
    using Cfg = ModeCfg<MODE>;
    constexpr int kThreads = WARPS * 32;
    constexpr int kTileWords = Cfg::kWords;
    constexpr int kSmemWords = (kTileWords + 3) & ~3;
    constexpr int kVecPerTile = kTileWords / 4;
    constexpr int kBVectors = SLAB_TILES * WARPS * kVecPerTile;

    __shared__ __align__(16) uint32_t sB[STAGES][SLAB_TILES][WARPS][kSmemWords];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int n_tiles = N >> 4;
    const int nt_base = static_cast<int>(blockIdx.x) * WARPS;
    if (nt_base >= n_tiles) return;

    const int k_tiles = K >> 4;
    const int n_slabs = k_tiles / SLAB_TILES;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const size_t stride_k = static_cast<size_t>(n_tiles) * kTileWords;

    const StepMeta meta0 = make_step_meta<MODE>(lane);
    const StepMeta meta1 = make_step_meta<MODE>(lane + 32);

    auto load_slab = [&](const int st) {
        const int buf = st % STAGES;
        const int kt_base = st * SLAB_TILES;
        #pragma unroll
        for (int idx = tx; idx < kBVectors; idx += kThreads) {
            const int vec_in_tile = idx % kVecPerTile;
            const int t_idx = idx / kVecPerTile;
            const int kt_loc = t_idx / WARPS;
            const int nt_loc = t_idx % WARPS;
            const int nt_glb = nt_base + nt_loc;
            if (nt_glb < n_tiles) {
                const uint32_t* src = streams
                    + static_cast<size_t>(kt_base + kt_loc) * stride_k
                    + static_cast<size_t>(nt_glb) * kTileWords
                    + vec_in_tile * 4;
                cp_async16_cg(&sB[buf][kt_loc][nt_loc][vec_in_tile * 4], src);
            }
        }
        cp_commit();
    };

    const int preload = (n_slabs < (STAGES - 1)) ? n_slabs : (STAGES - 1);
    for (int i = 0; i < preload; ++i) {
        load_slab(i);
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float sx = 0.0f;
    int cur_buf = 0;

    for (int st = 0; st < n_slabs; ++st) {
        if (st + (STAGES - 1) < n_slabs) {
            load_slab(st + (STAGES - 1));
            cp_wait<STAGES - 1>();
        } else {
            const int rem = n_slabs - 1 - st;
            if constexpr (STAGES >= 3) {
                if (rem == 1) cp_wait<1>();
                else cp_wait<0>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const int cur = cur_buf;
        cur_buf = (cur_buf + 1 == STAGES) ? 0 : (cur_buf + 1);
        const int kt_base = st * SLAB_TILES;
        const bool has_word = lane < kTileWords;
        uint32_t w_cur = has_word ? sB[cur][0][warp][lane] : 0u;

        #pragma unroll
        for (int sub = 0; sub < SLAB_TILES; ++sub) {
            uint32_t w_next = 0u;
            if (sub + 1 < SLAB_TILES && has_word) {
                w_next = sB[cur][sub + 1][warp][lane];
            }
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + ((kt_base + sub) << 4) + (tid << 2)));
            sx += (xv.x + xv.y) + (xv.z + xv.w);

            const uint32_t q0 = decode_step_meta<MODE>(w_cur, meta0);
            const uint32_t q1 = decode_step_meta<MODE>(w_cur, meta1);

            acc0 = fmaf(static_cast<float>(q0 & 0xFFu), xv.x, acc0);
            acc0 = fmaf(static_cast<float>((q0 >> 8) & 0xFFu), xv.y, acc0);
            acc0 = fmaf(static_cast<float>((q0 >> 16) & 0xFFu), xv.z, acc0);
            acc0 = fmaf(static_cast<float>((q0 >> 24) & 0xFFu), xv.w, acc0);

            acc1 = fmaf(static_cast<float>(q1 & 0xFFu), xv.x, acc1);
            acc1 = fmaf(static_cast<float>((q1 >> 8) & 0xFFu), xv.y, acc1);
            acc1 = fmaf(static_cast<float>((q1 >> 16) & 0xFFu), xv.z, acc1);
            acc1 = fmaf(static_cast<float>((q1 >> 24) & 0xFFu), xv.w, acc1);
            w_cur = w_next;
        }
        __syncthreads();
    }

    const int nt = nt_base + warp;
    if (nt >= n_tiles) return;

    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
        sx += __shfl_xor_sync(0xFFFFFFFFu, sx, off);
    }

    if (tid == 0) {
        const int r0 = (nt << 4) + gid;
        const int r1 = r0 + 8;
        store_out(out, r0, fmaf(-Cfg::kCentre, sx, acc0) * (unit * __ldg(s_row + r0)));
        store_out(out, r1, fmaf(-Cfg::kCentre, sx, acc1) * (unit * __ldg(s_row + r1)));
    }
}

// Generic warp-cooperative FP32 fallback for unaligned K % 64 != 0.
template <int MODE, typename OutT>
__global__ void __launch_bounds__(128)
fitq_gemm_generic_kernel(
    const int M,
    const int N,
    const int K,
    const float unit,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const float* __restrict__ x,
    OutT* __restrict__ out
) {
    using Cfg = ModeCfg<MODE>;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int nt = static_cast<int>(blockIdx.x) * 4 + warp;
    const int row = static_cast<int>(blockIdx.y);
    const int n_tiles = N >> 4;
    if (nt >= n_tiles || row >= M) return;

    const int k_tiles = K >> 4;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const float* x_row = x + static_cast<size_t>(row) * K;
    const size_t stride_k = static_cast<size_t>(n_tiles) * Cfg::kWords;
    const uint32_t* tile_ptr = streams + static_cast<size_t>(nt) * Cfg::kWords;
    const StepMeta meta0 = make_step_meta<MODE>(lane);
    const StepMeta meta1 = make_step_meta<MODE>(lane + 32);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float sx = 0.0f;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const uint32_t w_lane = (lane < Cfg::kWords) ? __ldg(tile_ptr + lane) : 0u;
        tile_ptr += stride_k;
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x_row + (kt << 4) + (tid << 2)));
        sx += (xv.x + xv.y) + (xv.z + xv.w);

        const uint32_t q0 = decode_step_meta<MODE>(w_lane, meta0);
        const uint32_t q1 = decode_step_meta<MODE>(w_lane, meta1);
        acc0 = fmaf(static_cast<float>(q0 & 0xFFu), xv.x, acc0);
        acc0 = fmaf(static_cast<float>((q0 >> 8) & 0xFFu), xv.y, acc0);
        acc0 = fmaf(static_cast<float>((q0 >> 16) & 0xFFu), xv.z, acc0);
        acc0 = fmaf(static_cast<float>((q0 >> 24) & 0xFFu), xv.w, acc0);
        acc1 = fmaf(static_cast<float>(q1 & 0xFFu), xv.x, acc1);
        acc1 = fmaf(static_cast<float>((q1 >> 8) & 0xFFu), xv.y, acc1);
        acc1 = fmaf(static_cast<float>((q1 >> 16) & 0xFFu), xv.z, acc1);
        acc1 = fmaf(static_cast<float>((q1 >> 24) & 0xFFu), xv.w, acc1);
    }

    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
        sx += __shfl_xor_sync(0xFFFFFFFFu, sx, off);
    }

    if (tid == 0) {
        const int r0 = (nt << 4) + gid;
        const int r1 = r0 + 8;
        const size_t base = static_cast<size_t>(row) * N;
        store_out(out, base + r0, fmaf(-Cfg::kCentre, sx, acc0) * (unit * __ldg(s_row + r0)));
        store_out(out, base + r1, fmaf(-Cfg::kCentre, sx, acc1) * (unit * __ldg(s_row + r1)));
    }
}

}  // namespace fitq2
