#pragma once

// Fused FlatQuant diagonal pre-scale + sign_hadamard FWHT prologue for SM121a.
// Applies X' = ((X / max(in_scale, 1e-8)) * signs) @ H_B^T via 1-warp
// register-only float4 butterflies (0 smem exchanges, 0 barriers inside FWHT)
// before feeding fq2 / fq2p5 / fq3 kernels with zero extra global DRAM pass.

#include "fitq_decode.cuh"
#include "fitq_gemm_tc.cuh"

namespace fitq2 {

constexpr int ROT_MAX_BLOCK = 128;
constexpr float ROT_SCALE_EPS = 1e-8f;

__host__ __device__ __forceinline__ bool is_valid_rot_block_size(const int block_size) {
    return block_size > 0 && (block_size & (block_size - 1)) == 0 && block_size <= ROT_MAX_BLOCK;
}

__host__ __device__ __forceinline__ int effective_rot_block_size(const int cols, const int max_block) {
    if (cols <= 0 || !is_valid_rot_block_size(max_block)) return 0;

    int block = 1;
    while (block * 2 <= max_block && (cols % (block * 2)) == 0) {
        block *= 2;
    }
    return block;
}

__device__ __forceinline__ float rot_inv_sqrt(const int block_size) {
    const float value = static_cast<float>(block_size);
#if defined(__CUDA_ARCH__)
    return rsqrtf(value);
#else
    return 1.0f / sqrtf(value);
#endif
}

__device__ __forceinline__ float apply_rot_prescale_sign(
    const float val, const int col, const int eff_block,
    const float* __restrict__ in_scale, const float* __restrict__ signs
) {
    float out = val;
    if (in_scale != nullptr) {
        const float raw = __ldg(in_scale + col);
        out /= (raw > ROT_SCALE_EPS) ? raw : ROT_SCALE_EPS;
    }

    if (signs != nullptr && eff_block >= 2) out *= __ldg(signs + col);
    return out;
}

// 1-warp register-only normalized Sylvester-Hadamard FWHT over 128 elements (4 per lane).
// Handles B in {1, 2, 4, 8, 16, 32, 64, 128} with zero shared-memory exchange and zero barriers.
__device__ __forceinline__ float4 fwht_block128_warp(
    float4 val, const int lane, const int eff_block
) {
    if (eff_block <= 1) return val;

    // Stage 1 (element offset 1, in-register).
    val = make_float4(val.x + val.y, val.x - val.y, val.z + val.w, val.z - val.w);

    // Stage 2 (element offset 2, in-register).
    if (eff_block >= 4) {
        val = make_float4(val.x + val.z, val.y + val.w, val.x - val.z, val.y - val.w);
    }

    // Stages 3..7 (element offsets 4, 8, 16, 32, 64 -> warp-shuffle offsets 1, 2, 4, 8, 16).
    #pragma unroll
    for (int off_lane = 1; off_lane <= 16; off_lane <<= 1) {
        if ((off_lane << 2) < eff_block) {
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, val.x, off_lane);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, val.y, off_lane);
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, val.z, off_lane);
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, val.w, off_lane);
            const bool hi = (lane & off_lane) != 0;
            val.x = hi ? (p0 - val.x) : (val.x + p0);
            val.y = hi ? (p1 - val.y) : (val.y + p1);
            val.z = hi ? (p2 - val.z) : (val.z + p2);
            val.w = hi ? (p3 - val.w) : (val.w + p3);
        }
    }

    const float inv = rot_inv_sqrt(eff_block);
    return make_float4(val.x * inv, val.y * inv, val.z * inv, val.w * inv);
}

// Warp-cooperative load (alignment-safe scalar __ldg), pre-scale, sign-flip, and FWHT-128.
__device__ __forceinline__ float4 load_rot_x128_warp(
    const int k_base, const int cols, const int eff_block, const int lane,
    const float* __restrict__ in_scale, const float* __restrict__ signs,
    const float* __restrict__ x_row
) {
    const int col = k_base + (lane << 2);
    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < cols) {
        val.x = apply_rot_prescale_sign(__ldg(x_row + col + 0), col + 0, eff_block, in_scale, signs);
        val.y = apply_rot_prescale_sign(__ldg(x_row + col + 1), col + 1, eff_block, in_scale, signs);
        val.z = apply_rot_prescale_sign(__ldg(x_row + col + 2), col + 2, eff_block, in_scale, signs);
        val.w = apply_rot_prescale_sign(__ldg(x_row + col + 3), col + 3, eff_block, in_scale, signs);
    }
    return fwht_block128_warp(val, lane, eff_block);
}

template <int MODE>
__device__ __forceinline__ void accum_rot_tile_u8x4(
    const uint32_t w_lane, const StepMeta& meta0, const StepMeta& meta1,
    const float4 xv, float& acc0, float& acc1, float& sx
) {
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

template <int MODE, typename OutT>
__device__ __forceinline__ void reduce_store_rot_tile(
    const int nt, const int gid, const int tid, const size_t row_base,
    const float unit, const float* __restrict__ s_row,
    float acc0, float acc1, float sx, OutT* __restrict__ out
) {
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
        sx += __shfl_xor_sync(0xFFFFFFFFu, sx, off);
    }

    if (tid == 0) {
        constexpr float kCentre = ModeCfg<MODE>::kCentre;
        const int r0 = (nt << 4) + gid;
        const int r1 = r0 + 8;
        store_out(out, row_base + r0, fmaf(-kCentre, sx, acc0) * (unit * __ldg(s_row + r0)));
        store_out(out, row_base + r1, fmaf(-kCentre, sx, acc1) * (unit * __ldg(s_row + r1)));
    }
}

// Fused FlatQuant + sign-Hadamard + FP32->FP16 XOR-swizzle + sum_x prep for M >= 2 TC GEMM.
// Each warp owns independent 128-element chunks: 0 barriers in K loop, 32 B shared memory total.
__global__ void __launch_bounds__(256)
fitq_prep_x_rot_kernel(
    const int M, const int K, const int eff_block,
    const float* __restrict__ in_scale, const float* __restrict__ signs,
    const float* __restrict__ x, __half* __restrict__ x_h, float* __restrict__ sum_x
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) return;

    __shared__ float s_part[8];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int swz_off = (row & 7) << 3;
    const float* x_row = x + static_cast<size_t>(row) * K;
    __half* xh_row = x_h + static_cast<size_t>(row) * K;
    float local_sum = 0.0f;

    for (int k_base = warp * 128; k_base < K; k_base += 1024) {
        const float4 fv = load_rot_x128_warp(k_base, K, eff_block, lane, in_scale, signs, x_row);
        const int col = k_base + (lane << 2);
        if (col < K) {
            const __half2 h01 = __floats2half2_rn(fv.x, fv.y);
            const __half2 h23 = __floats2half2_rn(fv.z, fv.w);
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            local_sum += (f01.x + f01.y) + (f23.x + f23.y);

            const uint2 pair = make_uint2(
                *reinterpret_cast<const unsigned*>(&h01),
                *reinterpret_cast<const unsigned*>(&h23)
            );
            *reinterpret_cast<uint2*>(xh_row + (col & ~63) + ((col & 63) ^ swz_off)) = pair;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }

    if (lane == 0) s_part[warp] = local_sum;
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

// Fused M=1 pipelined GEMV: warp 0 runs register-only FWHT-128 while cp.async prefetches sB.
template <int MODE, int WARPS, int SLAB_TILES, int STAGES, typename OutT>
__global__ void __launch_bounds__(WARPS * 32, 4)
fitq_gemv_m1_pipe_rot_kernel(
    const int N, const int K, const float unit, const int eff_block,
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const float* __restrict__ in_scale, const float* __restrict__ signs,
    const float* __restrict__ x, OutT* __restrict__ out
) {
    using Cfg = ModeCfg<MODE>;
    constexpr int kThreads = WARPS * 32;
    constexpr int kTileWords = Cfg::kWords;
    constexpr int kSmemWords = (kTileWords + 3) & ~3;
    constexpr int kVecPerTile = kTileWords / 4;
    constexpr int kBVectors = SLAB_TILES * WARPS * kVecPerTile;

    __shared__ __align__(16) uint32_t sB[STAGES][SLAB_TILES][WARPS][kSmemWords];
    __shared__ __align__(16) float4 sX[32];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int n_tiles = N >> 4;
    const int nt_base = static_cast<int>(blockIdx.x) * WARPS;
    if (nt_base >= n_tiles) return;

    const int n_slabs = (K >> 4) / SLAB_TILES;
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
        if (st + (STAGES - 1) < n_slabs) load_slab(st + (STAGES - 1));
        if ((st & 1) == 0 && warp == 0) {
            sX[lane] = load_rot_x128_warp(st << 6, K, eff_block, lane, in_scale, signs, x);
        }

        if (st + (STAGES - 1) < n_slabs) {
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
        const int x_base4 = (st & 1) << 4;
        const bool valid_warp = (nt_base + warp) < n_tiles;
        cur_buf = (cur_buf + 1 == STAGES) ? 0 : (cur_buf + 1);

        const bool has_word = valid_warp && lane < kTileWords;
        uint32_t w_cur = has_word ? sB[cur][0][warp][lane] : 0u;
        #pragma unroll
        for (int sub = 0; sub < SLAB_TILES; ++sub) {
            uint32_t w_next = 0u;
            if (sub + 1 < SLAB_TILES && has_word) {
                w_next = sB[cur][sub + 1][warp][lane];
            }
            const float4 xv = sX[x_base4 + (sub << 2) + tid];
            accum_rot_tile_u8x4<MODE>(w_cur, meta0, meta1, xv, acc0, acc1, sx);
            w_cur = w_next;
        }
        __syncthreads();
    }

    const int nt = nt_base + warp;
    if (nt >= n_tiles) return;
    reduce_store_rot_tile<MODE>(nt, gid, tid, 0u, unit, s_row, acc0, acc1, sx, out);
}

// Generic warp-cooperative FP32 rotated fallback for unaligned K % 64 != 0 or pointers.
template <int MODE, typename OutT>
__global__ void __launch_bounds__(128)
fitq_gemm_generic_rot_kernel(
    const int M, const int N, const int K, const float unit, const int eff_block,
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const float* __restrict__ in_scale, const float* __restrict__ signs,
    const float* __restrict__ x, OutT* __restrict__ out
) {
    using Cfg = ModeCfg<MODE>;
    const int row = static_cast<int>(blockIdx.y);
    if (row >= M) return;

    __shared__ __align__(16) float4 sX[32];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int nt = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_tiles = N >> 4;
    const int k_tiles = K >> 4;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const bool valid_nt = nt < n_tiles;

    const float* x_row = x + static_cast<size_t>(row) * K;
    const size_t stride_k = static_cast<size_t>(n_tiles) * Cfg::kWords;
    const uint32_t* tile_ptr = streams + static_cast<size_t>(valid_nt ? nt : 0) * Cfg::kWords;
    const StepMeta meta0 = make_step_meta<MODE>(lane);
    const StepMeta meta1 = make_step_meta<MODE>(lane + 32);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float sx = 0.0f;
    for (int k_base = 0; k_base < K; k_base += 128) {
        if (warp == 0) {
            sX[lane] = load_rot_x128_warp(k_base, K, eff_block, lane, in_scale, signs, x_row);
        }
        __syncthreads();

        if (valid_nt) {
            const int kt_start = k_base >> 4;
            const int kt_end = (kt_start + 8 < k_tiles) ? (kt_start + 8) : k_tiles;
            for (int kt = kt_start; kt < kt_end; ++kt) {
                const uint32_t w_lane = (lane < Cfg::kWords) ? __ldg(tile_ptr + lane) : 0u;
                tile_ptr += stride_k;
                const float4 xv = sX[((kt - kt_start) << 2) + tid];
                accum_rot_tile_u8x4<MODE>(w_lane, meta0, meta1, xv, acc0, acc1, sx);
            }
        }
        __syncthreads();
    }

    if (!valid_nt) return;
    reduce_store_rot_tile<MODE>(nt, gid, tid, static_cast<size_t>(row) * N, unit, s_row, acc0, acc1, sx, out);
}

}  // namespace fitq2
