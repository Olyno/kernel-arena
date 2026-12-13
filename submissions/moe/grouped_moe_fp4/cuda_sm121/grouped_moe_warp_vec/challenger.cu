// SM121 Challenger (`grouped_moe_warp_vec`) for moe/grouped_moe_fp4:
// Launches 1 CTA per (token, active_expert) pair (4x higher SM utilization on decode),
// stages token activation vector in shared memory, reads 32-bit packed uint32_t FP4 weights
// (8 nibbles/load), and accumulates weighted expert outputs via lockless atomicAdd.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float gmoe_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

__global__ void __launch_bounds__(256) gmoe_zero_out_kernel(int n, float* __restrict__ out) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) out[i] = 0.0f;
}

__global__ void __launch_bounds__(256) grouped_moe_fp4_tk_vec_kernel(
    int tokens, int hidden, int inter, int top_k, int group_size,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint8_t* __restrict__ gate_w_fp4,
    const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4,
    const float* __restrict__ up_scales,
    const uint8_t* __restrict__ down_w_fp4,
    const float* __restrict__ down_scales,
    float* __restrict__ out
) {
    extern __shared__ float smem[];
    float* smem_x = smem;
    float* smem_act = smem + hidden;

    const int t = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= tokens || k >= top_k) return;

    const float* xt = x + static_cast<size_t>(t) * hidden;
    for (int i = tid; i < hidden; i += 256) {
        smem_x[i] = __ldg(xt + i);
    }
    __syncthreads();

    const int ex = __ldg(expert_ids + t * top_k + k);
    const float wt = __ldg(expert_weights + t * top_k + k);

    const size_t gu_bytes_e = static_cast<size_t>(inter) * (hidden >> 1);
    const size_t gu_sc_e = static_cast<size_t>(inter) * (hidden / group_size);
    const size_t dn_bytes_e = static_cast<size_t>(hidden) * (inter >> 1);
    const size_t dn_sc_e = static_cast<size_t>(hidden) * (inter / group_size);

    const int groups_h = hidden / group_size;
    for (int j = tid; j < inter; j += 256) {
        const uint8_t* gp = gate_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1);
        const float* gs = gate_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;
        const uint8_t* up = up_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1);
        const float* us = up_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;

        float ga = 0.0f, ua = 0.0f;
        const uint32_t* gp4 = reinterpret_cast<const uint32_t*>(gp);
        const uint32_t* up4 = reinterpret_cast<const uint32_t*>(up);
        const int u32_per_g = group_size >> 3;
        for (int g = 0; g < groups_h; ++g) {
            float sg = 0.0f, su = 0.0f;
            const int u0 = g * u32_per_g;
            const int x0 = g * group_size;
            for (int u = 0; u < u32_per_g; ++u) {
                const uint32_t gw = __ldg(gp4 + u0 + u);
                const uint32_t uw = __ldg(up4 + u0 + u);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t gb = (gw >> (b * 8)) & 0xFFu;
                    const uint32_t ub = (uw >> (b * 8)) & 0xFFu;
                    const float xv0 = smem_x[x0 + u * 8 + b * 2 + 0];
                    const float xv1 = smem_x[x0 + u * 8 + b * 2 + 1];
                    sg = fmaf(gmoe_e2m1(gb), xv0, fmaf(gmoe_e2m1(gb >> 4), xv1, sg));
                    su = fmaf(gmoe_e2m1(ub), xv0, fmaf(gmoe_e2m1(ub >> 4), xv1, su));
                }
            }
            ga = fmaf(sg, __ldg(gs + g), ga);
            ua = fmaf(su, __ldg(us + g), ua);
        }
        smem_act[j] = (ga / (1.0f + __expf(-ga))) * ua;
    }
    __syncthreads();

    float* yt = out + static_cast<size_t>(t) * hidden;
    const int groups_i = inter / group_size;
    const int u32_per_gi = group_size >> 3;
    for (int c = tid; c < hidden; c += 256) {
        const uint8_t* dp = down_w_fp4 + static_cast<size_t>(ex) * dn_bytes_e + static_cast<size_t>(c) * (inter >> 1);
        const float* ds = down_scales + static_cast<size_t>(ex) * dn_sc_e + static_cast<size_t>(c) * groups_i;
        const uint32_t* dp4 = reinterpret_cast<const uint32_t*>(dp);
        float da = 0.0f;
        for (int g = 0; g < groups_i; ++g) {
            float sd = 0.0f;
            const int u0 = g * u32_per_gi;
            const int a0 = g * group_size;
            for (int u = 0; u < u32_per_gi; ++u) {
                const uint32_t dw = __ldg(dp4 + u0 + u);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t db = (dw >> (b * 8)) & 0xFFu;
                    sd = fmaf(gmoe_e2m1(db), smem_act[a0 + u * 8 + b * 2 + 0],
                              fmaf(gmoe_e2m1(db >> 4), smem_act[a0 + u * 8 + b * 2 + 1], sd));
                }
            }
            da = fmaf(sd, __ldg(ds + g), da);
        }
        atomicAdd(&yt[c], wt * da);
    }
}

}  // namespace

extern "C" void grouped_moe_fp4_cuda_launch(
    int tokens, int hidden, int inter, int n_experts, int top_k, int group_size,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* gate_w_fp4, const float* gate_scales,
    const uint8_t* up_w_fp4, const float* up_scales,
    const uint8_t* down_w_fp4, const float* down_scales,
    float* out, cudaStream_t stream
) {
    (void)n_experts;
    const int n_out = tokens * hidden;
    gmoe_zero_out_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(n_out, out);
    const size_t smem = static_cast<size_t>(hidden + inter) * sizeof(float);
    grouped_moe_fp4_tk_vec_kernel<<<dim3(tokens, top_k), 256, smem, stream>>>(
        tokens, hidden, inter, top_k, group_size, x, expert_ids, expert_weights,
        gate_w_fp4, gate_scales, up_w_fp4, up_scales, down_w_fp4, down_scales, out
    );
}
