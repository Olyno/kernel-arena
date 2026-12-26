// Workspace layout, deterministic unique-expert CSR grouping (merging duplicate
// (token, expert) routes via a 32-bit token mask), and fused CATS+VeRA output
// initialization kernels for the M=1..32 grouped MoE kernel.
#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace gmoe_m32 {

static constexpr int kMaxTokens = 32;

struct Workspace {
    int32_t* active_experts;
    int32_t* exp_off;
    int32_t* exp_len;
    int32_t* active_count;
    int32_t* grp_tok;
    float* grp_w;
    float* act_buf;
    float* vera_gated;
    int max_active;
};

static inline size_t align256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

static inline size_t calc_ws_bytes(
    int tokens,
    int moe_inter,
    int n_experts,
    int top_k,
    int vera_rank
) {
    const int routes = tokens * top_k;
    const int max_active = (n_experts < routes) ? n_experts : routes;
    size_t off = 0u;
    off += align256(static_cast<size_t>(max_active) * sizeof(int32_t));
    off += align256(static_cast<size_t>(max_active) * sizeof(int32_t));
    off += align256(static_cast<size_t>(max_active) * sizeof(int32_t));
    off += align256(sizeof(int32_t));
    off += align256(static_cast<size_t>(routes) * sizeof(int32_t));
    off += align256(static_cast<size_t>(routes) * sizeof(float));
    off += align256(static_cast<size_t>(routes) * static_cast<size_t>(moe_inter) * sizeof(float));
    if (vera_rank > 0) {
        off += align256(static_cast<size_t>(tokens) * static_cast<size_t>(vera_rank) * sizeof(float));
    }
    return off;
}

static inline Workspace slice_ws(
    void* base_ptr,
    int tokens,
    int moe_inter,
    int n_experts,
    int top_k,
    int vera_rank
) {
    const int routes = tokens * top_k;
    const int max_active = (n_experts < routes) ? n_experts : routes;
    uint8_t* ptr = static_cast<uint8_t*>(base_ptr);
    size_t off = 0u;

    Workspace ws = {};
    ws.max_active = max_active;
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
    ws.act_buf = reinterpret_cast<float*>(ptr + off);
    off += align256(static_cast<size_t>(routes) * static_cast<size_t>(moe_inter) * sizeof(float));
    if (vera_rank > 0) {
        ws.vera_gated = reinterpret_cast<float*>(ptr + off);
    }
    return ws;
}

// Single-CTA parallel unique-expert grouper for M<=32: stages routes in SMEM,
// counts expert occupancy in parallel, builds disjoint CSR offsets, and merges
// duplicate (token, expert) routes in parallel so each active expert weight
// tensor is loaded once per verify block (~2-4 us vs ~180 us serial).
__global__ void __launch_bounds__(256, 1) group_unique_experts_k(
    int tokens,
    int n_experts,
    int top_k,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ exp_off,
    int32_t* __restrict__ exp_len,
    int32_t* __restrict__ active_count,
    int32_t* __restrict__ grp_tok,
    float* __restrict__ grp_w
) {
    __shared__ int32_t s_eid[512];
    __shared__ float s_ew[512];
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_nact;

    const int tid = static_cast<int>(threadIdx.x);
    const int routes = tokens * top_k;

    if (routes <= 512 && n_experts <= 512) {
        for (int i = tid; i < routes; i += 256) {
            s_eid[i] = __ldg(expert_ids + i);
            s_ew[i] = __ldg(expert_weights + i);
        }
        for (int e = tid; e < n_experts; e += 256) {
            s_cnt[e] = 0;
        }
        __syncthreads();

        for (int i = tid; i < routes; i += 256) {
            const int ex = s_eid[i];
            if (ex >= 0 && ex < n_experts) atomicAdd(&s_cnt[ex], 1);
        }
        __syncthreads();

        if (tid == 0) {
            int n_act = 0;
            int cursor = 0;
            for (int e = 0; e < n_experts; ++e) {
                const int c = s_cnt[e];
                if (c > 0) {
                    active_experts[n_act] = e;
                    exp_off[n_act] = cursor;
                    n_act += 1;
                    cursor += c;
                }
            }
            s_nact = n_act;
            active_count[0] = n_act;
        }
        __syncthreads();

        const int n_act = s_nact;
        for (int g = tid; g < n_act; g += 256) {
            const int ex = active_experts[g];
            const int off = exp_off[g];
            int cnt = 0;
            for (int t = 0; t < tokens; ++t) {
                float wt_sum = 0.0f;
                bool hit = false;
                const int row = t * top_k;
                for (int slot = 0; slot < top_k; ++slot) {
                    if (s_eid[row + slot] == ex) {
                        hit = true;
                        wt_sum += s_ew[row + slot];
                    }
                }
                if (hit) {
                    grp_tok[off + cnt] = t;
                    grp_w[off + cnt] = wt_sum;
                    cnt += 1;
                }
            }
            exp_len[g] = cnt;
        }
        return;
    }

    if (tid != 0) return;
    int n_act = 0;
    for (int i = 0; i < routes; ++i) {
        const int ex = __ldg(expert_ids + i);
        if (ex < 0 || ex >= n_experts) continue;
        bool seen = false;
        for (int g = 0; g < n_act; ++g) {
            if (active_experts[g] == ex) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            active_experts[n_act] = ex;
            n_act += 1;
        }
    }
    int cursor = 0;
    for (int g = 0; g < n_act; ++g) {
        const int ex = active_experts[g];
        int cnt = 0;
        exp_off[g] = cursor;
        for (int t = 0; t < tokens; ++t) {
            float wt_sum = 0.0f;
            bool hit = false;
            for (int slot = 0; slot < top_k; ++slot) {
                const int idx = t * top_k + slot;
                if (__ldg(expert_ids + idx) == ex) {
                    hit = true;
                    wt_sum += __ldg(expert_weights + idx);
                }
            }
            if (hit) {
                grp_tok[cursor + cnt] = t;
                grp_w[cursor + cnt] = wt_sum;
                cnt += 1;
            }
        }
        exp_len[g] = cnt;
        cursor += cnt;
    }
    active_count[0] = n_act;
}

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

// Computes gated[t, r] = (x[t] . vera_v[r]) * sum_slot(w[t, slot] * vera_d[e[t, slot], r]).
__global__ void __launch_bounds__(256, 2) vera_gate_k(
    int tokens,
    int hidden,
    int n_experts,
    int top_k,
    int vera_rank,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ vera_v,
    const float* __restrict__ vera_d,
    float* __restrict__ vera_gated
) {
    const int t = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (t >= tokens || r >= vera_rank) return;

    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * hidden);
    const float4* v4 = reinterpret_cast<const float4*>(vera_v + static_cast<size_t>(r) * hidden);
    const int h4 = hidden >> 2;
    float acc = 0.0f;
    for (int i = lane; i < h4; i += 32) {
        const float4 xv = __ldg(x4 + i);
        const float4 vv = __ldg(v4 + i);
        acc = fmaf(xv.x, vv.x, acc);
        acc = fmaf(xv.y, vv.y, acc);
        acc = fmaf(xv.z, vv.z, acc);
        acc = fmaf(xv.w, vv.w, acc);
    }
    const float proj = warp_sum(acc);
    if (lane != 0) return;

    float d_acc = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int idx = t * top_k + slot;
        const int ex = __ldg(expert_ids + idx);
        if (ex < 0 || ex >= n_experts) continue;
        const float wt = __ldg(expert_weights + idx);
        d_acc = fmaf(wt, __ldg(vera_d + static_cast<size_t>(ex) * vera_rank + r), d_acc);
    }
    vera_gated[static_cast<size_t>(t) * vera_rank + r] = proj * d_acc;
}

// Initializes out[t, h] with optional cats_fold_bias[h] + optional VeRA residual
// sum_r(vera_gated[t, r] * vera_u[h, r]) so down atomicAdds fuse straight into out.
__global__ void __launch_bounds__(256, 4) init_out_fused_k(
    int tokens,
    int hidden,
    int vera_rank,
    const float* __restrict__ cats_fold_bias,
    const float* __restrict__ vera_u,
    const float* __restrict__ vera_gated,
    float* __restrict__ out
) {
    const int t = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (t >= tokens || col >= hidden) return;

    float val = (cats_fold_bias != nullptr) ? __ldg(cats_fold_bias + col) : 0.0f;
    if (vera_u != nullptr && vera_gated != nullptr && vera_rank > 0) {
        const float* g_row = vera_gated + static_cast<size_t>(t) * vera_rank;
        const float* u_row = vera_u + static_cast<size_t>(col) * vera_rank;
        for (int r = 0; r < vera_rank; ++r) {
            val = fmaf(__ldg(g_row + r), __ldg(u_row + r), val);
        }
    }
    out[static_cast<size_t>(t) * hidden + col] = val;
}

}  // namespace gmoe_m32
