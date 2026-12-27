/* SPDX-License-Identifier: Apache-2.0
 * csa2_ball_prune.h — Pure C ABI for 0-ULP Cauchy-Schwarz ball-bound sparse
 * KV page pruning and exact survivor scoring. */
#ifndef CSA2_BALL_PRUNE_H
#define CSA2_BALL_PRUNE_H

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
typedef cudaStream_t csa2_bp_stream_t;
#else
typedef void* csa2_bp_stream_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CSA2_BP_MAX_SEED_TOKENS 1024

/* Build enclosing Euclidean balls for row-major keys[seq_len, dim] grouped into
 * pages of size page_size (last page may be partial).
 * Outputs:
 *   centroids: [num_pages, dim] float32 page mean vectors
 *   c_norms:   [num_pages] float32 Euclidean norm of each centroid
 *   radii:     [num_pages] float32 max ||k - c||_2 within page (FP32-safe upward bound)
 * Requires seq_len >= 1, dim >= 1, page_size >= 1. */
int csa2_ball_build_launch(
	int seq_len,
	int dim,
	int page_size,
	const float* keys,
	float* centroids,
	float* c_norms,
	float* radii,
	csa2_bp_stream_t stream
);

/* Compute required caller-owned workspace bytes for csa2_ball_prune_score_launch. */
uint64_t csa2_ball_workspace_bytes(int num_pages);

/* Exact full-scan scoring baseline: out_scores[t] = dot(q, keys[t]) for t in [0, seq_len). */
int csa2_ball_score_all_launch(
	int seq_len,
	int dim,
	const float* q,
	const float* keys,
	float* out_scores,
	csa2_bp_stream_t stream
);

/* 0-ULP Cauchy-Schwarz ball-bound prune + exact survivor scoring.
 * Uses caller-owned workspace (size >= csa2_ball_workspace_bytes(num_pages)):
 *   - out_scores[t] = exact dot(q, keys[t]) for tokens in surviving pages, -inf if pruned
 *   - out_survivors (optional): [1] int32 number of surviving pages
 *   - out_survive_mask (optional): [num_pages] uint8 (1=kept, 0=pruned)
 * Every token belonging to the global exact top_k is provably preserved with 0-ULP
 * identical FP32 score bits. */
int csa2_ball_prune_score_launch(
	int seq_len,
	int dim,
	int page_size,
	int top_k,
	const float* q,
	const float* keys,
	const float* centroids,
	const float* c_norms,
	const float* radii,
	void* workspace,
	uint64_t workspace_bytes,
	float* out_scores,
	int32_t* out_survivors,
	uint8_t* out_survive_mask,
	csa2_bp_stream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
