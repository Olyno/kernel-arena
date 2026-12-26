// SM121a unique-expert grouped NVFP4 routed-expert SwiGLU+down kernel (M=1..32).
// Groups tokens by unique active expert so each active expert's gate, up, and
// down NVFP4 weights are streamed from HBM once per verify block, using
// bank-free padded SMEM tiles and hardware E2M1/E4M3 decode.
#include "grouped_moe_m32_union.h"
#include "grouped_moe_m32_nvfp4.cuh"
#include "grouped_moe_m32_route.cuh"

namespace gmoe_m32 {

// One active expert per blockIdx.y; 16 lanes per row (16 inter rows per CTA).
// Bank-free padded SMEM stages TM tokens x 512 cols (18 KB at TM=8, 2.25 KB at TM=1).
template <int TM>
__global__ void __launch_bounds__(256, 2) gate_up_union_k(
    int hidden,
    int moe_inter,
    const float* __restrict__ x,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ exp_len,
    const int32_t* __restrict__ active_count,
    const int32_t* __restrict__ grp_tok,
    const uint8_t* __restrict__ gate_w_fp4,
    const uint8_t* __restrict__ gate_scales_e4m3,
    const float* __restrict__ gate_scale2,
    const uint8_t* __restrict__ up_w_fp4,
    const uint8_t* __restrict__ up_scales_e4m3,
    const float* __restrict__ up_scale2,
    float* __restrict__ act_buf
) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= __ldg(active_count)) return;

    __shared__ float4 s_x[TM][kSlabPadF4];
    const int tid = static_cast<int>(threadIdx.x);
    const int sub = tid >> 4;
    const int hl = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * 16 + sub;
    const int ex = __ldg(active_experts + g);
    const int off = __ldg(exp_off + g);
    const int cnt = __ldg(exp_len + g);
    const int groups_h = hidden >> 4;
    const int groups_h2 = groups_h >> 1;
    const size_t gu_w_e = static_cast<size_t>(moe_inter) * (hidden >> 1);
    const size_t gu_s_e = static_cast<size_t>(moe_inter) * groups_h;
    const size_t row_w_off = static_cast<size_t>(ex) * gu_w_e + static_cast<size_t>(row) * (hidden >> 1);
    const size_t row_s_off = static_cast<size_t>(ex) * gu_s_e + static_cast<size_t>(row) * groups_h;

    const uint4* gp = reinterpret_cast<const uint4*>(gate_w_fp4 + row_w_off);
    const uint4* up = reinterpret_cast<const uint4*>(up_w_fp4 + row_w_off);
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(gate_scales_e4m3 + row_s_off);
    const uint16_t* us = reinterpret_cast<const uint16_t*>(up_scales_e4m3 + row_s_off);
    const float gs2 = (gate_scale2 != nullptr) ? __ldg(gate_scale2 + ex) : 1.0f;
    const float us2 = (up_scale2 != nullptr) ? __ldg(up_scale2 + ex) : 1.0f;
    const unsigned sub_mask = ((tid & 16) != 0) ? 0xffff0000u : 0x0000ffffu;

    for (int t0 = 0; t0 < cnt; t0 += TM) {
        const int n_tok = ((cnt - t0) < TM) ? (cnt - t0) : TM;
        const bool evict = (t0 + TM >= cnt);
        float ga[TM];
        float ua[TM];
#pragma unroll
        for (int ti = 0; ti < TM; ++ti) {
            ga[ti] = 0.0f;
            ua[ti] = 0.0f;
        }

        for (int k0 = 0; k0 < hidden; k0 += kSlabCols) {
            const int rem4 = ((hidden - k0) < kSlabCols) ? ((hidden - k0) >> 2) : kSlabF4;
            const int tot4 = n_tok * rem4;
            if (rem4 == kSlabF4) {
                for (int idx = tid; idx < tot4; idx += 256) {
                    const int ti = idx >> 7;
                    const int c4 = idx & 127;
                    const int tok = __ldg(grp_tok + off + t0 + ti);
                    s_x[ti][(c4 >> 3) * 9 + (c4 & 7)] = __ldg(
                        reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * hidden + k0) + c4
                    );
                }
            } else {
                for (int idx = tid; idx < tot4; idx += 256) {
                    const int ti = idx / rem4;
                    const int c4 = idx - ti * rem4;
                    const int tok = __ldg(grp_tok + off + t0 + ti);
                    s_x[ti][(c4 >> 3) * 9 + (c4 & 7)] = __ldg(
                        reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * hidden + k0) + c4
                    );
                }
            }
            __syncthreads();

            const int g2 = (k0 >> 5) + hl;
            if (row < moe_inter && g2 < groups_h2) {
                const uint4 gw = ld_stream_u4(gp + g2, evict);
                const uint4 uw = ld_stream_u4(up + g2, evict);
                const float2 gsc = e4m3x2_f2(__ldg(gs + g2));
                const float2 usc = e4m3x2_f2(__ldg(us + g2));
                acc16_e2m1_smem<TM>(make_uint2(gw.x, gw.y), s_x, hl * 9 + 0, gsc.x, ga, n_tok);
                acc16_e2m1_smem<TM>(make_uint2(gw.z, gw.w), s_x, hl * 9 + 4, gsc.y, ga, n_tok);
                acc16_e2m1_smem<TM>(make_uint2(uw.x, uw.y), s_x, hl * 9 + 0, usc.x, ua, n_tok);
                acc16_e2m1_smem<TM>(make_uint2(uw.z, uw.w), s_x, hl * 9 + 4, usc.y, ua, n_tok);
            }
            __syncthreads();
        }

        if (row < moe_inter) {
#pragma unroll
            for (int ti = 0; ti < TM; ++ti) {
                if (ti < n_tok) {
                    float gsum = ga[ti];
                    float usum = ua[ti];
#pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        gsum += __shfl_xor_sync(sub_mask, gsum, sh);
                        usum += __shfl_xor_sync(sub_mask, usum, sh);
                    }
                    if (hl == 0) {
                        act_buf[static_cast<size_t>(off + t0 + ti) * moe_inter + row] =
                            silu_mul(gsum * gs2, usum * us2);
                    }
                }
            }
        }
    }
}

// One active expert per blockIdx.y; 16 lanes per hidden row (16 rows per CTA).
// Uses the same bank-free padded SMEM slab (512 cols) so arbitrary multiples of
// 128 work, with moe_inter == 512 completing in one single weight load per lane.
template <int TM>
__global__ void __launch_bounds__(256, 2) down_union_k(
    int hidden,
    int moe_inter,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ exp_len,
    const int32_t* __restrict__ active_count,
    const int32_t* __restrict__ grp_tok,
    const float* __restrict__ grp_w,
    const float* __restrict__ act_buf,
    const uint8_t* __restrict__ down_w_fp4,
    const uint8_t* __restrict__ down_scales_e4m3,
    const float* __restrict__ down_scale2,
    float* __restrict__ out
) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= __ldg(active_count)) return;

    __shared__ float4 s_a[TM][kSlabPadF4];
    const int tid = static_cast<int>(threadIdx.x);
    const int sub = tid >> 4;
    const int hl = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * 16 + sub;
    const int ex = __ldg(active_experts + g);
    const int off = __ldg(exp_off + g);
    const int cnt = __ldg(exp_len + g);
    const int groups_i = moe_inter >> 4;
    const int groups_i2 = groups_i >> 1;
    const size_t dn_w_e = static_cast<size_t>(hidden) * (moe_inter >> 1);
    const size_t dn_s_e = static_cast<size_t>(hidden) * groups_i;
    const size_t row_w_off = static_cast<size_t>(ex) * dn_w_e + static_cast<size_t>(row) * (moe_inter >> 1);
    const size_t row_s_off = static_cast<size_t>(ex) * dn_s_e + static_cast<size_t>(row) * groups_i;

    const uint4* dp = reinterpret_cast<const uint4*>(down_w_fp4 + row_w_off);
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(down_scales_e4m3 + row_s_off);
    const float ds2 = (down_scale2 != nullptr) ? __ldg(down_scale2 + ex) : 1.0f;
    const unsigned sub_mask = ((tid & 16) != 0) ? 0xffff0000u : 0x0000ffffu;

    for (int t0 = 0; t0 < cnt; t0 += TM) {
        const int n_tok = ((cnt - t0) < TM) ? (cnt - t0) : TM;
        const bool evict = (t0 + TM >= cnt);
        float da[TM];
#pragma unroll
        for (int ti = 0; ti < TM; ++ti) da[ti] = 0.0f;

        for (int k0 = 0; k0 < moe_inter; k0 += kSlabCols) {
            const int rem4 = ((moe_inter - k0) < kSlabCols) ? ((moe_inter - k0) >> 2) : kSlabF4;
            const int tot4 = n_tok * rem4;
            if (rem4 == kSlabF4) {
                for (int idx = tid; idx < tot4; idx += 256) {
                    const int ti = idx >> 7;
                    const int c4 = idx & 127;
                    s_a[ti][(c4 >> 3) * 9 + (c4 & 7)] = __ldg(
                        reinterpret_cast<const float4*>(act_buf + static_cast<size_t>(off + t0 + ti) * moe_inter + k0) + c4
                    );
                }
            } else {
                for (int idx = tid; idx < tot4; idx += 256) {
                    const int ti = idx / rem4;
                    const int c4 = idx - ti * rem4;
                    s_a[ti][(c4 >> 3) * 9 + (c4 & 7)] = __ldg(
                        reinterpret_cast<const float4*>(act_buf + static_cast<size_t>(off + t0 + ti) * moe_inter + k0) + c4
                    );
                }
            }
            __syncthreads();

            const int g2 = (k0 >> 5) + hl;
            if (row < hidden && g2 < groups_i2) {
                const uint4 dw = ld_stream_u4(dp + g2, evict);
                const float2 dsc = e4m3x2_f2(__ldg(ds + g2));
                acc16_e2m1_smem<TM>(make_uint2(dw.x, dw.y), s_a, hl * 9 + 0, dsc.x, da, n_tok);
                acc16_e2m1_smem<TM>(make_uint2(dw.z, dw.w), s_a, hl * 9 + 4, dsc.y, da, n_tok);
            }
            if (k0 + kSlabCols < moe_inter || t0 + TM < cnt) __syncthreads();
        }

        if (row < hidden) {
#pragma unroll
            for (int ti = 0; ti < TM; ++ti) {
                if (ti < n_tok) {
                    float sum = da[ti];
#pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        sum += __shfl_xor_sync(sub_mask, sum, sh);
                    }
                    if (hl == 0) {
                        const int tok = __ldg(grp_tok + off + t0 + ti);
                        const float wt = __ldg(grp_w + off + t0 + ti) * ds2;
                        atomicAdd(&out[static_cast<size_t>(tok) * hidden + row], wt * sum);
                    }
                }
            }
        }
    }
}

static int validate_desc(const GroupedMoeM32UnionDesc* d) {
    if (d == nullptr) return -1;
    if (d->tokens < 1 || d->tokens > kMaxTokens) return -1;
    if (d->hidden <= 0 || (d->hidden & 127) != 0) return -1;
    if (d->moe_inter <= 0 || (d->moe_inter & 127) != 0) return -1;
    if (d->n_experts < 1 || d->top_k < 1 || d->vera_rank < 0) return -1;
    if (
        d->x == nullptr || d->expert_ids == nullptr || d->expert_weights == nullptr
        || d->gate_w_fp4 == nullptr || d->gate_scales_e4m3 == nullptr
        || d->up_w_fp4 == nullptr || d->up_scales_e4m3 == nullptr
        || d->down_w_fp4 == nullptr || d->down_scales_e4m3 == nullptr || d->out == nullptr
    ) {
        return -1;
    }
    if (d->vera_rank > 0 && (d->vera_u == nullptr || d->vera_v == nullptr || d->vera_d == nullptr)) {
        return -1;
    }
    return 0;
}

}  // namespace gmoe_m32

extern "C" size_t grouped_moe_m32_union_ws_bytes(
    int tokens,
    int moe_inter,
    int n_experts,
    int top_k,
    int vera_rank
) {
    if (tokens < 1 || tokens > gmoe_m32::kMaxTokens || moe_inter <= 0 || n_experts < 1 || top_k < 1) {
        return 0u;
    }
    return gmoe_m32::calc_ws_bytes(tokens, moe_inter, n_experts, top_k, (vera_rank > 0) ? vera_rank : 0);
}

extern "C" int grouped_moe_m32_union_launch(
    const GroupedMoeM32UnionDesc* desc,
    void* ws_ptr,
    size_t ws_bytes,
    void* stream_v
) {
    const int valid = gmoe_m32::validate_desc(desc);
    if (valid != 0) return valid;

    const size_t need = gmoe_m32::calc_ws_bytes(
        desc->tokens, desc->moe_inter, desc->n_experts, desc->top_k, desc->vera_rank
    );
    if (ws_ptr == nullptr || ws_bytes < need || (reinterpret_cast<uintptr_t>(ws_ptr) & 255u) != 0u) {
        return -2;
    }

    const gmoe_m32::Workspace ws = gmoe_m32::slice_ws(
        ws_ptr, desc->tokens, desc->moe_inter, desc->n_experts, desc->top_k, desc->vera_rank
    );
    const cudaStream_t st = static_cast<cudaStream_t>(stream_v);
    const bool has_vera = (desc->vera_rank > 0);
    const size_t out_bytes = static_cast<size_t>(desc->tokens) * static_cast<size_t>(desc->hidden) * sizeof(float);

    if (!has_vera && desc->cats_fold_bias == nullptr) {
        cudaMemsetAsync(desc->out, 0, out_bytes, st);
    } else {
        if (has_vera) {
            const dim3 vg_grid(static_cast<unsigned>((desc->vera_rank + 7) / 8), static_cast<unsigned>(desc->tokens));
            gmoe_m32::vera_gate_k<<<vg_grid, 256, 0, st>>>(
                desc->tokens, desc->hidden, desc->n_experts, desc->top_k, desc->vera_rank,
                desc->x, desc->expert_ids, desc->expert_weights,
                desc->vera_v, desc->vera_d, ws.vera_gated
            );
        }
        const dim3 io_grid(static_cast<unsigned>((desc->hidden + 255) / 256), static_cast<unsigned>(desc->tokens));
        gmoe_m32::init_out_fused_k<<<io_grid, 256, 0, st>>>(
            desc->tokens, desc->hidden, desc->vera_rank,
            desc->cats_fold_bias, desc->vera_u, ws.vera_gated, desc->out
        );
    }

    gmoe_m32::group_unique_experts_k<<<1, 256, 0, st>>>(
        desc->tokens, desc->n_experts, desc->top_k,
        desc->expert_ids, desc->expert_weights,
        ws.active_experts, ws.exp_off, ws.exp_len, ws.active_count,
        ws.grp_tok, ws.grp_w
    );

    const dim3 gu_grid(static_cast<unsigned>(desc->moe_inter / 16), static_cast<unsigned>(ws.max_active));
    const dim3 dn_grid(static_cast<unsigned>(desc->hidden / 16), static_cast<unsigned>(ws.max_active));
    if (desc->tokens == 1) {
        gmoe_m32::gate_up_union_k<1><<<gu_grid, 256, 0, st>>>(
            desc->hidden, desc->moe_inter, desc->x,
            ws.active_experts, ws.exp_off, ws.exp_len, ws.active_count, ws.grp_tok,
            desc->gate_w_fp4, desc->gate_scales_e4m3, desc->gate_scale2,
            desc->up_w_fp4, desc->up_scales_e4m3, desc->up_scale2,
            ws.act_buf
        );
        gmoe_m32::down_union_k<1><<<dn_grid, 256, 0, st>>>(
            desc->hidden, desc->moe_inter,
            ws.active_experts, ws.exp_off, ws.exp_len, ws.active_count, ws.grp_tok, ws.grp_w,
            ws.act_buf, desc->down_w_fp4, desc->down_scales_e4m3, desc->down_scale2,
            desc->out
        );
    } else {
        gmoe_m32::gate_up_union_k<8><<<gu_grid, 256, 0, st>>>(
            desc->hidden, desc->moe_inter, desc->x,
            ws.active_experts, ws.exp_off, ws.exp_len, ws.active_count, ws.grp_tok,
            desc->gate_w_fp4, desc->gate_scales_e4m3, desc->gate_scale2,
            desc->up_w_fp4, desc->up_scales_e4m3, desc->up_scale2,
            ws.act_buf
        );
        gmoe_m32::down_union_k<8><<<dn_grid, 256, 0, st>>>(
            desc->hidden, desc->moe_inter,
            ws.active_experts, ws.exp_off, ws.exp_len, ws.active_count, ws.grp_tok, ws.grp_w,
            ws.act_buf, desc->down_w_fp4, desc->down_scales_e4m3, desc->down_scale2,
            desc->out
        );
    }

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

extern "C" int grouped_moe_m32_union_run_cuda(
    int tokens, int hidden, int moe_inter, int n_experts, int top_k,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* gate_w_fp4, const uint8_t* gate_scales_e4m3, const float* gate_scale2,
    const uint8_t* up_w_fp4, const uint8_t* up_scales_e4m3, const float* up_scale2,
    const uint8_t* down_w_fp4, const uint8_t* down_scales_e4m3, const float* down_scale2,
    const float* cats_fold_bias, const float* vera_u, const float* vera_v, const float* vera_d,
    int vera_rank, float* out, void* ws, size_t ws_bytes, void* stream
) {
    const GroupedMoeM32UnionDesc desc = {
        tokens, hidden, moe_inter, n_experts, top_k,
        x, expert_ids, expert_weights,
        gate_w_fp4, gate_scales_e4m3, gate_scale2,
        up_w_fp4, up_scales_e4m3, up_scale2,
        down_w_fp4, down_scales_e4m3, down_scale2,
        cats_fold_bias, vera_u, vera_v, vera_d, vera_rank, out
    };
    return grouped_moe_m32_union_launch(&desc, ws, ws_bytes, stream);
}
