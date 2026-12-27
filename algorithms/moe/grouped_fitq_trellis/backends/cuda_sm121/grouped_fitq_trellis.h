#pragma once

// Geometry-only C ABI for grouped rotated FITQ 2.0 MoE execution (M=1..32).
// Reuses existing FITQ 2.0 trellis layouts and deterministic CSR unique-expert
// route compaction with caller-owned 256-byte aligned workspace (graph-safe).

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum GroupedFitqStageMask {
    GFITQ_STAGE_ROUTE   = 1,
    GFITQ_STAGE_PREP    = 2,
    GFITQ_STAGE_GATE_UP = 4,
    GFITQ_STAGE_SWIGLU  = 8,
    GFITQ_STAGE_DOWN    = 16,
    GFITQ_STAGE_SCATTER = 32,
    GFITQ_STAGE_ALL     = 63
};

typedef struct GroupedFitqDesc {
    int mode;                       // 1 = fq2p5 (20 words/tile), 2 = fq3 (24 words/tile)
    int tokens;                     // 1..32
    int hidden;                     // H, multiple of 16
    int inter;                      // expert intermediate width, multiple of 16
    int n_experts;                  // total expert count
    int top_k;                      // routes per token
    int rot_block;                  // power-of-2 in {1,2,4,8,16,32,64,128}
    const float* x;                 // [tokens, hidden]
    const int32_t* expert_ids;      // [tokens, top_k]
    const float* expert_weights;    // [tokens, top_k]
    // Packed streams: [n_experts, k_tiles, n_tiles, mode_words]
    const uint32_t* streams_g;
    const uint32_t* streams_u;
    const uint32_t* streams_d;
    const float* s_row_g;           // [n_experts, inter]
    const float* s_row_u;           // [n_experts, inter]
    const float* s_row_d;           // [n_experts, hidden]
    const float* unit_g;            // [n_experts]
    const float* unit_u;            // [n_experts]
    const float* unit_d;            // [n_experts]
    // Optional distinct rotations (nullable; shared per projection when non-null)
    const float* in_scale_g;        // [hidden]
    const float* signs_g;           // [hidden]
    const float* in_scale_u;        // [hidden]
    const float* signs_u;           // [hidden]
    const float* in_scale_d;        // [inter]
    const float* signs_d;           // [inter]
    float* out;                     // [tokens, hidden]
} GroupedFitqDesc;

size_t grouped_fitq_trellis_ws_bytes(int tokens, int hidden, int inter, int n_experts, int top_k);

int grouped_fitq_trellis_launch_stages(
    const GroupedFitqDesc* desc,
    void* ws,
    size_t ws_bytes,
    int stage_mask,
    void* stream
);

int grouped_fitq_trellis_launch(
    const GroupedFitqDesc* desc,
    void* ws,
    size_t ws_bytes,
    void* stream
);

int grouped_fitq_trellis_run_cuda(
    int mode, int tokens, int hidden, int inter, int n_experts, int top_k, int rot_block,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint32_t* streams_g, const uint32_t* streams_u, const uint32_t* streams_d,
    const float* s_row_g, const float* s_row_u, const float* s_row_d,
    const float* unit_g, const float* unit_u, const float* unit_d,
    const float* in_scale_g, const float* signs_g,
    const float* in_scale_u, const float* signs_u,
    const float* in_scale_d, const float* signs_d,
    float* out, void* ws, size_t ws_bytes, int stage_mask, void* stream
);

#ifdef __cplusplus
}
#endif
