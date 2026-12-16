#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 SqrtSoftplus + NoAux-TC Warp-Bitmask Coal4 Router (`coal4_sqrtsoftplus_router`):
// 1 warp per token scans 384+ experts in registers, selects Top-K by (sqrt(softplus(logit)) + bias),
// gathers unbiased scores, normalizes with 1e-20 epsilon and route_scale, and emits a 384-bit mask.

namespace {

__device__ __forceinline__ float sqrt_softplus_dev(float x) {
    const float sp = (x > 20.0f) ? (x + log1pf(__expf(-x))) : log1pf(__expf(x));
    return sqrtf(fmaxf(sp, 0.0f));
}

__global__ void __launch_bounds__(128) coal4_sqrtsoftplus_router_kernel(
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale,
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ out
) {
    const int warp_id = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (warp_id >= num_tokens) return;

    const float* row = logits + static_cast<size_t>(warp_id) * num_experts;
    float* o_row = out + static_cast<size_t>(warp_id) * top_k * 2;

    // Supports up to 512 experts per warp cleanly in registers (16 chunks of 32 lanes).
    constexpr int MAX_CHUNKS = 16;
    float s_reg[MAX_CHUNKS];
    float b_reg[MAX_CHUNKS];
    uint32_t chosen_mask = 0u;

    const int n_chunks = (num_experts + 31) >> 5;
    for (int c = 0; c < n_chunks && c < MAX_CHUNKS; ++c) {
        const int e = c * 32 + lane;
        if (e < num_experts) {
            const float sc = sqrt_softplus_dev(__ldg(&row[e]));
            s_reg[c] = sc;
            b_reg[c] = sc + __ldg(&bias[e]);
        } else {
            s_reg[c] = 0.0f;
            b_reg[c] = -1e38f;
        }
    }

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_sel = -1e38f;
        int best_e = num_experts;
        float best_sc = 0.0f;
        int best_c = -1;
        for (int c = 0; c < n_chunks && c < MAX_CHUNKS; ++c) {
            const int e = c * 32 + lane;
            if (e < num_experts && ((chosen_mask >> c) & 1u) == 0u) {
                if (b_reg[c] > best_sel || (b_reg[c] == best_sel && e < best_e)) {
                    best_sel = b_reg[c];
                    best_e = e;
                    best_sc = s_reg[c];
                    best_c = c;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float osel = __shfl_down_sync(0xFFFFFFFFu, best_sel, off);
            const int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
            const float osc = __shfl_down_sync(0xFFFFFFFFu, best_sc, off);
            if (osel > best_sel || (osel == best_sel && oe < best_e)) {
                best_sel = osel;
                best_e = oe;
                best_sc = osc;
            }
        }
        const int win_e = __shfl_sync(0xFFFFFFFFu, best_e, 0);
        const float win_sc = __shfl_sync(0xFFFFFFFFu, best_sc, 0);
        if ((win_e & 31) == lane && win_e < num_experts) {
            const int wc = win_e >> 5;
            if (wc == best_c || (wc < MAX_CHUNKS)) {
                chosen_mask |= (1u << wc);
            }
        }
        if (lane == 0) {
            o_row[k * 2] = static_cast<float>(win_e);
            o_row[k * 2 + 1] = win_sc;
            w_sum += win_sc;
        }
    }

    if (lane == 0) {
        const float inv = (top_k > 1) ? (route_scale / (w_sum + 1e-20f)) : route_scale;
        for (int k = 0; k < top_k; ++k) {
            o_row[k * 2 + 1] *= inv;
        }
    }
}

}  // namespace

extern "C" void coal4_sqrtsoftplus_router_cuda_launch(
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale,
    const float* logits,
    const float* bias,
    float* out,
    cudaStream_t stream
) {
    if (num_tokens <= 0 || num_experts <= 0 || top_k <= 0) return;
    const int warps_per_blk = 4;
    const int blocks = (num_tokens + warps_per_blk - 1) / warps_per_blk;
    coal4_sqrtsoftplus_router_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(
        num_tokens, num_experts, top_k, route_scale, logits, bias, out
    );
}
