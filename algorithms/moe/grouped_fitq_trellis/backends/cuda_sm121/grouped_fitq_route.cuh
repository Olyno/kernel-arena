#pragma once

// Deterministic caller-owned workspace slicing and CSR unique-expert route
// compaction (merging duplicate (token, expert) routes via 32-bit token masks).

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace gfitq {

static constexpr int kMaxTokens = 32;
static constexpr int kMaxExpertsSmem = 512;

struct Workspace {
    int32_t* active_experts;
    int32_t* exp_off;
    int32_t* exp_len;
    int32_t* active_count;
    int32_t* grp_tok;
    float* grp_w;
    float* x_rot_g;
    float* x_rot_u;
    float* sum_x_g;
    float* sum_x_u;
    float* gate_buf;
    float* up_buf;
    float* mid_rot;
    float* sum_mid;
    float* down_buf;
    int max_active;
    int routes;
};

static inline size_t align256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

static inline size_t calc_ws_bytes(int tokens, int hidden, int inter, int n_experts, int top_k) {
    const int routes = tokens * top_k;
    const int max_active = (n_experts < routes) ? n_experts : routes;
    size_t off = 0u;
    off += align256(static_cast<size_t>(max_active) * sizeof(int32_t));
    off += align256(static_cast<size_t>(max_active) * sizeof(int32_t));
    off += align256(static_cast<size_t>(max_active) * sizeof(int32_t));
    off += align256(sizeof(int32_t));
    off += align256(static_cast<size_t>(routes) * sizeof(int32_t));
    off += align256(static_cast<size_t>(routes) * sizeof(float));
    off += align256(static_cast<size_t>(tokens) * static_cast<size_t>(hidden) * sizeof(float));
    off += align256(static_cast<size_t>(tokens) * static_cast<size_t>(hidden) * sizeof(float));
    off += align256(static_cast<size_t>(tokens) * sizeof(float));
    off += align256(static_cast<size_t>(tokens) * sizeof(float));
    off += align256(static_cast<size_t>(routes) * static_cast<size_t>(inter) * sizeof(float));
    off += align256(static_cast<size_t>(routes) * static_cast<size_t>(inter) * sizeof(float));
    off += align256(static_cast<size_t>(routes) * static_cast<size_t>(inter) * sizeof(float));
    off += align256(static_cast<size_t>(routes) * sizeof(float));
    off += align256(static_cast<size_t>(routes) * static_cast<size_t>(hidden) * sizeof(float));
    return off;
}

static inline Workspace slice_ws(void* base_ptr, int tokens, int hidden, int inter, int n_experts, int top_k) {
    const int routes = tokens * top_k;
    const int max_active = (n_experts < routes) ? n_experts : routes;
    uint8_t* ptr = static_cast<uint8_t*>(base_ptr);
    size_t off = 0u;
    Workspace ws = {};
    ws.max_active = max_active;
    ws.routes = routes;
    ws.active_experts = reinterpret_cast<int32_t*>(ptr + off);
    off += align256(static_cast<size_t>(max_active) * sizeof(int32_t));
    ws.exp_off = reinterpret_cast<int32_t*>(ptr + off);
    off += align256(static_cast<size_t>(max_active) * sizeof(int32_t));
    ws.exp_len = reinterpret_cast<int32_t*>(ptr + off);
    off += align256(static_cast<size_t>(max_active) * sizeof(int32_t));
    ws.active_count = reinterpret_cast<int32_t*>(ptr + off);
    off += align256(sizeof(int32_t));
    ws.grp_tok = reinterpret_cast<int32_t*>(ptr + off);
    off += align256(static_cast<size_t>(routes) * sizeof(int32_t));
    ws.grp_w = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(routes) * sizeof(float));
    ws.x_rot_g = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(tokens) * static_cast<size_t>(hidden) * sizeof(float));
    ws.x_rot_u = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(tokens) * static_cast<size_t>(hidden) * sizeof(float));
    ws.sum_x_g = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(tokens) * sizeof(float));
    ws.sum_x_u = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(tokens) * sizeof(float));
    ws.gate_buf = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(routes) * static_cast<size_t>(inter) * sizeof(float));
    ws.up_buf = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(routes) * static_cast<size_t>(inter) * sizeof(float));
    ws.mid_rot = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(routes) * static_cast<size_t>(inter) * sizeof(float));
    ws.sum_mid = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(routes) * sizeof(float));
    ws.down_buf = reinterpret_cast<float*>(ptr + off);
    return ws;
}

// Single-CTA deterministic CSR unique-expert compactor for M<=32, n_experts<=512.
// Merges duplicate (token, expert) routes by summing weights; ignores out-of-range IDs.
__global__ void __launch_bounds__(256, 1) gfitq_compact_route_k(
    const int tokens,
    const int n_experts,
    const int top_k,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ exp_off,
    int32_t* __restrict__ exp_len,
    int32_t* __restrict__ active_count,
    int32_t* __restrict__ grp_tok,
    float* __restrict__ grp_w
) {
    __shared__ uint32_t s_tok_mask[kMaxExpertsSmem];
    const int tx = static_cast<int>(threadIdx.x);
    for (int e = tx; e < n_experts; e += 256) {
        s_tok_mask[e] = 0u;
    }
    __syncthreads();

    const int routes = tokens * top_k;
    for (int r = tx; r < routes; r += 256) {
        const int e = expert_ids[r];
        if (e >= 0 && e < n_experts) {
            const int tok = r / top_k;
            atomicOr(&s_tok_mask[e], (1u << tok));
        }
    }
    __syncthreads();

    if (tx == 0) {
        int n_act = 0;
        int cur_off = 0;
        for (int e = 0; e < n_experts; ++e) {
            uint32_t mask = s_tok_mask[e];
            if (mask == 0u) continue;

            active_experts[n_act] = e;
            exp_off[n_act] = cur_off;
            int cnt = 0;
            while (mask != 0u) {
                const int tok = __ffs(mask) - 1;
                mask &= (mask - 1u);
                grp_tok[cur_off + cnt] = tok;
                float w_sum = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int idx = tok * top_k + k;
                    if (expert_ids[idx] == e) w_sum += expert_weights[idx];
                }
                grp_w[cur_off + cnt] = w_sum;
                ++cnt;
            }
            exp_len[n_act] = cnt;
            cur_off += cnt;
            ++n_act;
        }
        active_count[0] = n_act;
    }
}

} // namespace gfitq
