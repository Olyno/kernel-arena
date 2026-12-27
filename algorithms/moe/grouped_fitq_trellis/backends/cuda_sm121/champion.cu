// SM121a grouped rotated FITQ 2.0 MoE launcher (graph-capture-safe, zero allocations).

#include "grouped_fitq_kernels.cuh"
#include "grouped_fitq_trellis.h"

namespace {

int launch_mode(
    const GroupedFitqDesc* d,
    const gfitq::Workspace& ws,
    int stage_mask,
    cudaStream_t st
) {
    const int H = d->hidden;
    const int I = d->inter;
    const int M = d->tokens;
    const int E = d->n_experts;
    const int eff_k = fitq2::effective_rot_block_size(H, d->rot_block);
    const int eff_d = fitq2::effective_rot_block_size(I, d->rot_block);
    if (eff_k <= 0 || eff_d <= 0) return -1;

    const int max_act = ws.max_active;
    const bool shared_gu = (d->in_scale_g == d->in_scale_u) && (d->signs_g == d->signs_u);

    if (stage_mask & GFITQ_STAGE_ROUTE) {
        gfitq::gfitq_compact_route_k<<<1, 256, 0, st>>>(
            M, E, d->top_k, d->expert_ids, d->expert_weights,
            ws.active_experts, ws.exp_off, ws.exp_len, ws.active_count, ws.grp_tok, ws.grp_w
        );
    }

    if (stage_mask & GFITQ_STAGE_PREP) {
        gfitq::gfitq_prep_rot_x_k<<<M, 256, 0, st>>>(
            M, H, eff_k, d->in_scale_g, d->signs_g, d->x, ws.x_rot_g, ws.sum_x_g
        );
        if (!shared_gu) {
            gfitq::gfitq_prep_rot_x_k<<<M, 256, 0, st>>>(
                M, H, eff_k, d->in_scale_u, d->signs_u, d->x, ws.x_rot_u, ws.sum_x_u
            );
        }
    }

    const float* x_u = shared_gu ? ws.x_rot_g : ws.x_rot_u;
    const float* sx_u = shared_gu ? ws.sum_x_g : ws.sum_x_u;
    const int n_tiles_i = (I + 15) >> 4;
    const int n_tiles_h = (H + 15) >> 4;
    const dim3 g_gu(static_cast<unsigned>((n_tiles_i + 3) / 4), static_cast<unsigned>(max_act));
    const dim3 g_dn(static_cast<unsigned>((n_tiles_h + 3) / 4), static_cast<unsigned>(max_act));

    if (stage_mask & GFITQ_STAGE_GATE_UP) {
        if (d->mode == fitq2::MODE_FQ3) {
            gfitq::gfitq_proj_grouped_k<fitq2::MODE_FQ3, true><<<g_gu, 128, 0, st>>>(
                I, H, E, ws.active_count, ws.active_experts, ws.exp_off, ws.exp_len, ws.grp_tok,
                d->streams_g, d->s_row_g, d->unit_g, ws.x_rot_g, ws.sum_x_g, ws.gate_buf
            );
            gfitq::gfitq_proj_grouped_k<fitq2::MODE_FQ3, true><<<g_gu, 128, 0, st>>>(
                I, H, E, ws.active_count, ws.active_experts, ws.exp_off, ws.exp_len, ws.grp_tok,
                d->streams_u, d->s_row_u, d->unit_u, x_u, sx_u, ws.up_buf
            );
        } else {
            gfitq::gfitq_proj_grouped_k<fitq2::MODE_FQ2P5, true><<<g_gu, 128, 0, st>>>(
                I, H, E, ws.active_count, ws.active_experts, ws.exp_off, ws.exp_len, ws.grp_tok,
                d->streams_g, d->s_row_g, d->unit_g, ws.x_rot_g, ws.sum_x_g, ws.gate_buf
            );
            gfitq::gfitq_proj_grouped_k<fitq2::MODE_FQ2P5, true><<<g_gu, 128, 0, st>>>(
                I, H, E, ws.active_count, ws.active_experts, ws.exp_off, ws.exp_len, ws.grp_tok,
                d->streams_u, d->s_row_u, d->unit_u, x_u, sx_u, ws.up_buf
            );
        }
    }

    if (stage_mask & GFITQ_STAGE_SWIGLU) {
        gfitq::gfitq_swiglu_rot_k<<<ws.routes, 256, 0, st>>>(
            I, eff_d, ws.active_count, ws.exp_off, ws.exp_len,
            ws.gate_buf, ws.up_buf, d->in_scale_d, d->signs_d, ws.mid_rot, ws.sum_mid
        );
    }

    if (stage_mask & GFITQ_STAGE_DOWN) {
        if (d->mode == fitq2::MODE_FQ3) {
            gfitq::gfitq_proj_grouped_k<fitq2::MODE_FQ3, false><<<g_dn, 128, 0, st>>>(
                H, I, E, ws.active_count, ws.active_experts, ws.exp_off, ws.exp_len, ws.grp_tok,
                d->streams_d, d->s_row_d, d->unit_d, ws.mid_rot, ws.sum_mid, ws.down_buf
            );
        } else {
            gfitq::gfitq_proj_grouped_k<fitq2::MODE_FQ2P5, false><<<g_dn, 128, 0, st>>>(
                H, I, E, ws.active_count, ws.active_experts, ws.exp_off, ws.exp_len, ws.grp_tok,
                d->streams_d, d->s_row_d, d->unit_d, ws.mid_rot, ws.sum_mid, ws.down_buf
            );
        }
    }

    if (stage_mask & GFITQ_STAGE_SCATTER) {
        const dim3 g_sc(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(M));
        gfitq::gfitq_scatter_k<<<g_sc, 256, 0, st>>>(
            M, H, ws.active_count, ws.exp_off, ws.exp_len, ws.grp_tok, ws.grp_w, ws.down_buf, d->out
        );
    }

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

} // namespace

extern "C" size_t grouped_fitq_trellis_ws_bytes(int tokens, int hidden, int inter, int n_experts, int top_k) {
    if (tokens <= 0 || tokens > gfitq::kMaxTokens || hidden <= 0 || inter <= 0 ||
        n_experts <= 0 || n_experts > gfitq::kMaxExpertsSmem || top_k <= 0) {
        return 0u;
    }
    return gfitq::calc_ws_bytes(tokens, hidden, inter, n_experts, top_k);
}

extern "C" int grouped_fitq_trellis_launch_stages(
    const GroupedFitqDesc* desc,
    void* ws,
    size_t ws_bytes,
    int stage_mask,
    void* stream
) {
    if (desc == nullptr || ws == nullptr) return -1;
    if (desc->mode != fitq2::MODE_FQ2P5 && desc->mode != fitq2::MODE_FQ3) return -1;
    if (desc->tokens <= 0 || desc->tokens > gfitq::kMaxTokens) return -1;
    if (desc->hidden <= 0 || (desc->hidden & 15) != 0) return -1;
    if (desc->inter <= 0 || (desc->inter & 15) != 0) return -1;
    if (desc->n_experts <= 0 || desc->n_experts > gfitq::kMaxExpertsSmem || desc->top_k <= 0) return -1;
    if (!fitq2::is_valid_rot_block_size(desc->rot_block)) return -1;
    if (desc->x == nullptr || desc->expert_ids == nullptr || desc->expert_weights == nullptr ||
        desc->streams_g == nullptr || desc->streams_u == nullptr || desc->streams_d == nullptr ||
        desc->s_row_g == nullptr || desc->s_row_u == nullptr || desc->s_row_d == nullptr ||
        desc->unit_g == nullptr || desc->unit_u == nullptr || desc->unit_d == nullptr ||
        desc->out == nullptr) {
        return -1;
    }
    const size_t need = gfitq::calc_ws_bytes(desc->tokens, desc->hidden, desc->inter, desc->n_experts, desc->top_k);
    if ((reinterpret_cast<uintptr_t>(ws) & 255u) != 0u || ws_bytes < need) return -2;

    const gfitq::Workspace sliced = gfitq::slice_ws(ws, desc->tokens, desc->hidden, desc->inter, desc->n_experts, desc->top_k);
    return launch_mode(desc, sliced, stage_mask, static_cast<cudaStream_t>(stream));
}

extern "C" int grouped_fitq_trellis_launch(
    const GroupedFitqDesc* desc,
    void* ws,
    size_t ws_bytes,
    void* stream
) {
    return grouped_fitq_trellis_launch_stages(desc, ws, ws_bytes, GFITQ_STAGE_ALL, stream);
}

extern "C" int grouped_fitq_trellis_run_cuda(
    int mode, int tokens, int hidden, int inter, int n_experts, int top_k, int rot_block,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint32_t* streams_g, const uint32_t* streams_u, const uint32_t* streams_d,
    const float* s_row_g, const float* s_row_u, const float* s_row_d,
    const float* unit_g, const float* unit_u, const float* unit_d,
    const float* in_scale_g, const float* signs_g,
    const float* in_scale_u, const float* signs_u,
    const float* in_scale_d, const float* signs_d,
    float* out, void* ws, size_t ws_bytes, int stage_mask, void* stream
) {
    GroupedFitqDesc d = {};
    d.mode = mode; d.tokens = tokens; d.hidden = hidden; d.inter = inter;
    d.n_experts = n_experts; d.top_k = top_k; d.rot_block = rot_block;
    d.x = x; d.expert_ids = expert_ids; d.expert_weights = expert_weights;
    d.streams_g = streams_g; d.streams_u = streams_u; d.streams_d = streams_d;
    d.s_row_g = s_row_g; d.s_row_u = s_row_u; d.s_row_d = s_row_d;
    d.unit_g = unit_g; d.unit_u = unit_u; d.unit_d = unit_d;
    d.in_scale_g = in_scale_g; d.signs_g = signs_g;
    d.in_scale_u = in_scale_u; d.signs_u = signs_u;
    d.in_scale_d = in_scale_d; d.signs_d = signs_d;
    d.out = out;
    return grouped_fitq_trellis_launch_stages(&d, ws, ws_bytes, stage_mask, stream);
}
