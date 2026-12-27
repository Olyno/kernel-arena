/* SPDX-License-Identifier: Apache-2.0
 * mxfp4_indexer_mma.h — Pure C ABI for SM121 MXFP4 (e2m1 + ue8m0) block-scaled
 * indexer MMA scoring and flat SoA HistoryIndex hash-chain lookup kernels. */
#ifndef MXFP4_INDEXER_MMA_H
#define MXFP4_INDEXER_MMA_H

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
typedef cudaStream_t mxfp4_idx_stream_t;
#else
typedef void* mxfp4_idx_stream_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MXFP4_IDX_BLOCK_SIZE 32
#define MXFP4_IDX_K_TILE 64
#define MXFP4_IDX_EMPTY_SLOT (-1)

/* Quantize row-major float32 [rows, dim] into OCP MXFP4:
 *   data:     [rows, dim / 2] packed e2m1 nibbles (low nibble = even index)
 *   sf_ue8m0: [rows, dim / 32] unsigned power-of-two exponents (bias 127)
 * Requires rows >= 1, dim >= 64, (dim % 64) == 0. */
int mxfp4_indexer_quant_launch(
	int rows,
	int dim,
	const float* src,
	uint8_t* data,
	uint8_t* sf_ue8m0,
	mxfp4_idx_stream_t stream
);

/* Compute indexer dot-product scores[M, N] = Q_mxfp4[M, D] @ K_mxfp4[N, D]^T.
 *   mode=0: scalar FP32-dequantized MXFP4 warp baseline
 *   mode=1: SM121 native kind::mxf4.block_scale.scale_vec::2X.m16n8k64 MMA
 * Requires M >= 1, N >= 1, D >= 64, (D % 64) == 0. */
int mxfp4_indexer_scores_launch(
	int m,
	int n,
	int d,
	int mode,
	const uint8_t* q_data,
	const uint8_t* q_sf,
	const uint8_t* k_data,
	const uint8_t* k_sf,
	float* scores,
	mxfp4_idx_stream_t stream
);

/* Build flat SoA HistoryIndex hash chains in parallel via atomicExch prepend.
 * Caller initializes buckets[0..num_buckets-1] to -1 (e.g. memset 0xFF) beforehand. */
int history_index_build_launch(
	int num_entries,
	int num_buckets,
	int capacity,
	const uint64_t* in_keys,
	const int32_t* in_values,
	int32_t* buckets,
	uint64_t* keys,
	int32_t* values,
	int32_t* next,
	mxfp4_idx_stream_t stream
);

/* Batch flat SoA HistoryIndex lookup with bounded chain-step guard.
 *   mode=0: plain global loads baseline
 *   mode=1: __ldg read-only cache path with power-of-two bucket mask fast path
 * out_values[i] receives matched value or -1 if absent / max_chain_steps exceeded.
 * out_probes may be NULL; when non-NULL it receives steps traversed per query. */
int history_index_lookup_launch(
	int num_queries,
	int num_buckets,
	int capacity,
	int max_chain_steps,
	int mode,
	const uint64_t* query_keys,
	const int32_t* buckets,
	const uint64_t* keys,
	const int32_t* values,
	const int32_t* next,
	int32_t* out_values,
	int32_t* out_probes,
	mxfp4_idx_stream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
