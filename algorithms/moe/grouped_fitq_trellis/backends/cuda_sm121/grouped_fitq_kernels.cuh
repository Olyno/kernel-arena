#pragma once

// Five-stage rotated grouped FITQ 2.0 SM121a kernels reusing fitq_decode.cuh
// and fitq_rot_prologue.cuh directly (zero LUTs, zero spills, graph-safe).

#include "../../../../gemm/fitq_trellis_gemm/backends/cuda_sm121/fitq_decode.cuh"
#include "../../../../gemm/fitq_trellis_gemm/backends/cuda_sm121/fitq_rot_prologue.cuh"
#include "grouped_fitq_route.cuh"

namespace gfitq {

static constexpr int kRowChunk = 8;

__device__ __forceinline__ float gfitq_silu(const float v) {
    return v / (1.0f + expf(-v));
}

// Per-token FlatQuant + sign-Hadamard prep into float4-aligned rotated buffer + sum_x.
__global__ void __launch_bounds__(256) gfitq_prep_rot_x_k(
    const int tokens,
    const int K,
    const int eff_block,
    const float* __restrict__ in_scale,
    const float* __restrict__ signs,
    const float* __restrict__ x,
    float* __restrict__ x_rot,
    float* __restrict__ sum_x
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= tokens) return;

    __shared__ float s_part[8];
    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const float* x_row = x + static_cast<size_t>(row) * K;
    float* dst_row = x_rot + static_cast<size_t>(row) * K;
    float lsum = 0.0f;

    for (int kb = warp * 128; kb < K; kb += 1024) {
        const float4 fv = fitq2::load_rot_x128_warp(kb, K, eff_block, lane, in_scale, signs, x_row);
        const int col = kb + (lane << 2);
        if (col < K) {
            *reinterpret_cast<float4*>(dst_row + col) = fv;
            lsum += (fv.x + fv.y) + (fv.z + fv.w);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) s_part[warp] = lsum;
    __syncthreads();
    if (tx == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_part[i];
        sum_x[row] = tot;
    }
}

// Grouped single-projection rotated FITQ2 GEMM: loads each active expert's
// trellis tile ONCE into registers per warp and reuses decoded codes across
// up to kRowChunk assigned rows (handles tail N % 16 != 0 safely).
template <int MODE, bool USE_GROUP_TOK>
__global__ void __launch_bounds__(128, 2) gfitq_proj_grouped_k(
    const int N,
    const int K,
    const int n_experts,
    const int32_t* __restrict__ active_count,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ exp_len,
    const int32_t* __restrict__ grp_tok,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const float* __restrict__ unit,
    const float* __restrict__ x_rot,
    const float* __restrict__ sum_x,
    float* __restrict__ out_buf
) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= active_count[0]) return;
    const int e = active_experts[u];
    if (e < 0 || e >= n_experts) return;

    const int off = exp_off[u];
    const int cnt = exp_len[u];
    if (cnt <= 0) return;

    using Cfg = fitq2::ModeCfg<MODE>;
    constexpr int kWords = Cfg::kWords;
    constexpr float kCentre = Cfg::kCentre;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int n_tiles = (N + 15) >> 4;
    const int nt = static_cast<int>(blockIdx.x) * 4 + warp;
    if (nt >= n_tiles) return;

    const int k_tiles = K >> 4;
    const size_t exp_stride = static_cast<size_t>(k_tiles) * static_cast<size_t>(n_tiles) * kWords;
    const size_t kt_stride = static_cast<size_t>(n_tiles) * kWords;
    const uint32_t* w_exp = streams + static_cast<size_t>(e) * exp_stride;
    const float* sr_exp = s_row + static_cast<size_t>(e) * N;
    const float unit_e = unit[e];
    const fitq2::StepMeta meta0 = fitq2::make_step_meta<MODE>(lane);
    const fitq2::StepMeta meta1 = fitq2::make_step_meta<MODE>(lane + 32);

    const int r0 = (nt << 4) + gid;
    const int r1 = r0 + 8;
    const float sc0 = (r0 < N) ? (unit_e * __ldg(sr_exp + r0)) : 0.0f;
    const float sc1 = (r1 < N) ? (unit_e * __ldg(sr_exp + r1)) : 0.0f;

    for (int rb = 0; rb < cnt; rb += kRowChunk) {
        const int rcnt = (cnt - rb < kRowChunk) ? (cnt - rb) : kRowChunk;
        float acc0[kRowChunk];
        float acc1[kRowChunk];
        #pragma unroll
        for (int i = 0; i < kRowChunk; ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }

        int src_idx[kRowChunk];
        #pragma unroll
        for (int i = 0; i < kRowChunk; ++i) {
            src_idx[i] = (i < rcnt) ? (USE_GROUP_TOK ? grp_tok[off + rb + i] : (off + rb + i)) : 0;
        }

        for (int kt = 0; kt < k_tiles; ++kt) {
            const uint32_t* tile_ptr = w_exp + static_cast<size_t>(kt) * kt_stride + static_cast<size_t>(nt) * kWords;
            const uint32_t w_lane = (lane < kWords) ? __ldg(tile_ptr + lane) : 0u;
            const uint32_t q0 = fitq2::decode_step_meta<MODE>(w_lane, meta0);
            const uint32_t q1 = fitq2::decode_step_meta<MODE>(w_lane, meta1);
            const float f00 = static_cast<float>(q0 & 0xFFu);
            const float f01 = static_cast<float>((q0 >> 8) & 0xFFu);
            const float f02 = static_cast<float>((q0 >> 16) & 0xFFu);
            const float f03 = static_cast<float>((q0 >> 24) & 0xFFu);
            const float f10 = static_cast<float>(q1 & 0xFFu);
            const float f11 = static_cast<float>((q1 >> 8) & 0xFFu);
            const float f12 = static_cast<float>((q1 >> 16) & 0xFFu);
            const float f13 = static_cast<float>((q1 >> 24) & 0xFFu);
            const int k_col = (kt << 4) + (tid << 2);

            #pragma unroll
            for (int i = 0; i < kRowChunk; ++i) {
                if (i >= rcnt) continue;
                const float4 xv = *reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(src_idx[i]) * K + k_col);
                acc0[i] = fmaf(f00, xv.x, acc0[i]);
                acc0[i] = fmaf(f01, xv.y, acc0[i]);
                acc0[i] = fmaf(f02, xv.z, acc0[i]);
                acc0[i] = fmaf(f03, xv.w, acc0[i]);
                acc1[i] = fmaf(f10, xv.x, acc1[i]);
                acc1[i] = fmaf(f11, xv.y, acc1[i]);
                acc1[i] = fmaf(f12, xv.z, acc1[i]);
                acc1[i] = fmaf(f13, xv.w, acc1[i]);
            }
        }

        #pragma unroll
        for (int i = 0; i < kRowChunk; ++i) {
            if (i >= rcnt) continue;
            float a0 = acc0[i];
            float a1 = acc1[i];
            #pragma unroll
            for (int sh = 2; sh > 0; sh >>= 1) {
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, sh);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, sh);
            }
            if (tid == 0) {
                const int dst_row = off + rb + i;
                const float sx = __ldg(sum_x + src_idx[i]);
                if (r0 < N) out_buf[static_cast<size_t>(dst_row) * N + r0] = fmaf(-kCentre, sx, a0) * sc0;
                if (r1 < N) out_buf[static_cast<size_t>(dst_row) * N + r1] = fmaf(-kCentre, sx, a1) * sc1;
            }
        }
    }
}

// Computes silu(gate) * up followed by optional down-projection rotation + sum_mid.
__global__ void __launch_bounds__(256) gfitq_swiglu_rot_k(
    const int inter,
    const int eff_block,
    const int32_t* __restrict__ active_count,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ exp_len,
    const float* __restrict__ gate_buf,
    const float* __restrict__ up_buf,
    const float* __restrict__ in_scale_d,
    const float* __restrict__ signs_d,
    float* __restrict__ mid_rot,
    float* __restrict__ sum_mid
) {
    const int row = static_cast<int>(blockIdx.x);
    const int n_act = active_count[0];
    int total_rows = 0;
    if (n_act > 0) total_rows = exp_off[n_act - 1] + exp_len[n_act - 1];
    if (row >= total_rows) return;

    __shared__ float s_part[8];
    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const float* g_row = gate_buf + static_cast<size_t>(row) * inter;
    const float* u_row = up_buf + static_cast<size_t>(row) * inter;
    float* m_row = mid_rot + static_cast<size_t>(row) * inter;
    float lsum = 0.0f;

    for (int kb = warp * 128; kb < inter; kb += 1024) {
        const int col = kb + (lane << 2);
        float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < inter) {
            fv.x = fitq2::apply_rot_prescale_sign(gfitq_silu(g_row[col + 0]) * u_row[col + 0], col + 0, eff_block, in_scale_d, signs_d);
            fv.y = fitq2::apply_rot_prescale_sign(gfitq_silu(g_row[col + 1]) * u_row[col + 1], col + 1, eff_block, in_scale_d, signs_d);
            fv.z = fitq2::apply_rot_prescale_sign(gfitq_silu(g_row[col + 2]) * u_row[col + 2], col + 2, eff_block, in_scale_d, signs_d);
            fv.w = fitq2::apply_rot_prescale_sign(gfitq_silu(g_row[col + 3]) * u_row[col + 3], col + 3, eff_block, in_scale_d, signs_d);
        }
        fv = fitq2::fwht_block128_warp(fv, lane, eff_block);
        if (col < inter) {
            *reinterpret_cast<float4*>(m_row + col) = fv;
            lsum += (fv.x + fv.y) + (fv.z + fv.w);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) s_part[warp] = lsum;
    __syncthreads();
    if (tx == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_part[i];
        sum_mid[row] = tot;
    }
}

// Deterministic race-free weighted scatter: zero atomics, zero memset required.
__global__ void __launch_bounds__(256) gfitq_scatter_k(
    const int tokens,
    const int hidden,
    const int32_t* __restrict__ active_count,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ exp_len,
    const int32_t* __restrict__ grp_tok,
    const float* __restrict__ grp_w,
    const float* __restrict__ down_buf,
    float* __restrict__ out
) {
    const int tok = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tok >= tokens || col >= hidden) return;

    const int n_act = active_count[0];
    const int total_rows = (n_act > 0) ? (exp_off[n_act - 1] + exp_len[n_act - 1]) : 0;
    float acc = 0.0f;
    for (int r = 0; r < total_rows; ++r) {
        if (grp_tok[r] == tok) {
            acc = fmaf(grp_w[r], down_buf[static_cast<size_t>(r) * hidden + col], acc);
        }
    }
    out[static_cast<size_t>(tok) * hidden + col] = acc;
}

} // namespace gfitq
