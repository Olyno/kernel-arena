/* SPDX-License-Identifier: Apache-2.0
 * qbox_superbox.h — Pure C ABI for clean-room QBox x KBox 4-GEMM interval
 * indexing with Higham FP32 margins and zero stride-16 blind spots. */
#ifndef QBOX_SUPERBOX_H
#define QBOX_SUPERBOX_H

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
typedef cudaStream_t qbox_sb_stream_t;
#else
typedef void* qbox_sb_stream_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Build exact axis-aligned [lo, hi] bounding boxes over contiguous blocks of
 * length block_size (every token in [0, seq_len) participates; partial tail
 * blocks are included cleanly with zero stride blind spots).
 * Outputs:
 *   box_lo: [num_boxes, dim] float32 per-dim minimum
 *   box_hi: [num_boxes, dim] float32 per-dim maximum
 * Requires seq_len >= 1, dim >= 1, block_size >= 1. */
int qbox_build_boxes_launch(
	int seq_len,
	int dim,
	int block_size,
	const float* vecs,
	float* box_lo,
	float* box_hi,
	qbox_sb_stream_t stream
);

/* Compute QBox x KBox interval upper bounds ub[num_qb, num_kb]:
 *   mode=1: exact sign-split 4-GEMM interval bound (q_hi+k_hi+ + q_hi-k_hi- - q_lo+k_lo- - q_lo-k_lo+)
 *   mode=2: exact per-coordinate 4-corner interval bound (tightest on zero-straddling boxes)
 * Higham FP32 rounding slack is added so true_max(QBox i, KBox j) <= ub[i, j] always.
 * lb_out may be NULL; when non-NULL it receives the matching sound lower bound. */
int qbox_interval_ub_launch(
	int num_qb,
	int num_kb,
	int dim,
	int mode,
	const float* q_lo,
	const float* q_hi,
	const float* k_lo,
	const float* k_hi,
	float* ub_out,
	float* lb_out,
	qbox_sb_stream_t stream
);

/* Exact baseline: block_max[i, j] = max_{q in QBox i, k in KBox j} dot(q, k). */
int qbox_exact_block_max_launch(
	int q_len,
	int k_len,
	int dim,
	int q_block_size,
	int k_block_size,
	const float* q_vecs,
	const float* k_vecs,
	float* block_max_out,
	qbox_sb_stream_t stream
);

/* Retain every KBox j whose ub[i, j] >= tau[i] (strict `<` prune preserves ties).
 * out_counts[i] receives the number of retained KBoxes for QBox i (may be NULL). */
int qbox_select_blocks_launch(
	int num_qb,
	int num_kb,
	const float* ub,
	const float* tau,
	uint8_t* retain_mask,
	int32_t* out_counts,
	qbox_sb_stream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
