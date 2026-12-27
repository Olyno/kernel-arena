// SPDX-License-Identifier: Apache-2.0
// SM121a OCP MXFP4 indexer MMA scoring and flat SoA HistoryIndex hash chains.
#include "mxfp4_indexer_mma.h"
#include "mxfp4_indexer_ops.cuh"

namespace mxfp4_idx {

// One warp encodes one 32-element MXFP4 block (1 element per lane).
__global__ void __launch_bounds__(256, 4) mxfp4_idx_quant_k(
	int num_blocks,
	const float* __restrict__ src,
	uint8_t* __restrict__ data,
	uint8_t* __restrict__ sf_ue8m0
) {
	const int warp_global = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
	const int lane = static_cast<int>(threadIdx.x) & 31;
	if (warp_global >= num_blocks) return;

	const float x = __ldg(src + static_cast<size_t>(warp_global) * 32u + lane);
	const float amax = warp_max(fabsf(x));
	const uint8_t sf_code = amax_to_ue8m0(amax);
	const float scale = ue8m0_to_f32(sf_code);
	const float inv = (amax > 0.0f && scale > 0.0f) ? (1.0f / scale) : 0.0f;
	const float q = x * inv;
	const float hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);

	if ((lane & 1) == 0) {
		const uint8_t packed = static_cast<uint8_t>(pack_e2m1x2(q, hi) & 0xFFu);
		data[static_cast<size_t>(warp_global) * 16u + (lane >> 1)] = packed;
	}
	if (lane == 0) sf_ue8m0[warp_global] = sf_code;
}

// Baseline scalar FP32-dequantized MXFP4 indexer dot product: one warp per (m, n).
__global__ void __launch_bounds__(256, 4) mxfp4_idx_scores_ref_k(
	int m,
	int n,
	int d,
	const uint8_t* __restrict__ q_data,
	const uint8_t* __restrict__ q_sf,
	const uint8_t* __restrict__ k_data,
	const uint8_t* __restrict__ k_sf,
	float* __restrict__ scores
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
	const int64_t total = static_cast<int64_t>(m) * static_cast<int64_t>(n);
	if (idx >= total) return;

	const int row = static_cast<int>(idx / n);
	const int col = static_cast<int>(idx - static_cast<int64_t>(row) * n);
	const int row_bytes = d >> 1;
	const int row_sfs = d >> 5;
	const uint8_t* qb = q_data + static_cast<size_t>(row) * row_bytes;
	const uint8_t* qs = q_sf + static_cast<size_t>(row) * row_sfs;
	const uint8_t* kb = k_data + static_cast<size_t>(col) * row_bytes;
	const uint8_t* ks = k_sf + static_cast<size_t>(col) * row_sfs;

	float acc = 0.0f;
	for (int b = 0; b < row_sfs; ++b) {
		const float sc = ue8m0_to_f32(__ldg(qs + b)) * ue8m0_to_f32(__ldg(ks + b));
		float blk = 0.0f;
		if (lane < 16) {
			const uint32_t qv = static_cast<uint32_t>(__ldg(qb + b * 16 + lane));
			const uint32_t kv = static_cast<uint32_t>(__ldg(kb + b * 16 + lane));
			blk = fmaf(e2m1_to_f32(qv & 0xFu), e2m1_to_f32(kv & 0xFu), blk);
			blk = fmaf(e2m1_to_f32((qv >> 4) & 0xFu), e2m1_to_f32((kv >> 4) & 0xFu), blk);
		}
		acc = fmaf(sc, blk, acc);
	}
	acc = warp_sum(acc);
	if (lane == 0) scores[idx] = acc;
}

// SM121a native m16n8k64 kind::mxf4.block_scale.scale_vec::2X indexer kernel.
// 4 warps/CTA; each warp computes 16 x (8 * NT) output scores reusing Q fragments.
template <int NT>
__global__ void __launch_bounds__(128, 4) mxfp4_idx_scores_mma_k(
	int m,
	int n,
	int d,
	const uint8_t* __restrict__ q_data,
	const uint8_t* __restrict__ q_sf,
	const uint8_t* __restrict__ k_data,
	const uint8_t* __restrict__ k_sf,
	float* __restrict__ scores
) {
	const int warp = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int gid = lane >> 2;
	const int tid = lane & 3;

	const int m0 = static_cast<int>(blockIdx.y) * 16;
	const int n_warp_base = static_cast<int>(blockIdx.x) * (4 * 8 * NT) + warp * (8 * NT);
	if (m0 >= m || n_warp_base >= n) return;

	const int row_words = d >> 3;     // uint32 count per row (4 bytes = 8 e2m1)
	const int row_pairs = d >> 6;     // number of k=64 steps (2 ue8m0 bytes each)
	const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_data);
	const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_data);
	const uint16_t* q_sf16 = reinterpret_cast<const uint16_t*>(q_sf);
	const uint16_t* k_sf16 = reinterpret_cast<const uint16_t*>(k_sf);

	const int qr0 = (m0 + gid < m) ? (m0 + gid) : (m - 1);
	const int qr1 = (m0 + gid + 8 < m) ? (m0 + gid + 8) : (m - 1);
	const int qs_row = ((tid & 1) != 0) ? qr1 : qr0;

	int kr[NT];
#pragma unroll
	for (int nt = 0; nt < NT; ++nt) {
		const int c = n_warp_base + nt * 8 + gid;
		kr[nt] = (c < n) ? c : (n - 1);
	}

	float acc[NT][4];
#pragma unroll
	for (int nt = 0; nt < NT; ++nt) {
		acc[nt][0] = 0.0f;
		acc[nt][1] = 0.0f;
		acc[nt][2] = 0.0f;
		acc[nt][3] = 0.0f;
	}

	const uint32_t* qp0 = q_u32 + static_cast<size_t>(qr0) * row_words;
	const uint32_t* qp1 = q_u32 + static_cast<size_t>(qr1) * row_words;
	const uint16_t* qsp = q_sf16 + static_cast<size_t>(qs_row) * row_pairs;

	for (int kp = 0; kp < row_pairs; ++kp) {
		const int w0 = kp * 8 + tid;
		const uint32_t a0 = __ldg(qp0 + w0);
		const uint32_t a1 = __ldg(qp1 + w0);
		const uint32_t a2 = __ldg(qp0 + w0 + 4);
		const uint32_t a3 = __ldg(qp1 + w0 + 4);
		const uint32_t sfa = static_cast<uint32_t>(__ldg(qsp + kp));

#pragma unroll
		for (int nt = 0; nt < NT; ++nt) {
			const uint32_t* krow = k_u32 + static_cast<size_t>(kr[nt]) * row_words + w0;
			const uint32_t b0 = __ldg(krow);
			const uint32_t b1 = __ldg(krow + 4);
			const uint32_t sfb = static_cast<uint32_t>(__ldg(k_sf16 + static_cast<size_t>(kr[nt]) * row_pairs + kp));
			mma_mxf4_m16n8k64(acc[nt], a0, a1, a2, a3, b0, b1, sfa, sfb);
		}
	}

	const int out_r0 = m0 + gid;
	const int out_r1 = out_r0 + 8;
#pragma unroll
	for (int nt = 0; nt < NT; ++nt) {
		const int out_c0 = n_warp_base + nt * 8 + tid * 2;
		const int out_c1 = out_c0 + 1;
		if (out_r0 < m) {
			float* row_ptr = scores + static_cast<int64_t>(out_r0) * n;
			if (out_c0 < n) row_ptr[out_c0] = acc[nt][0];
			if (out_c1 < n) row_ptr[out_c1] = acc[nt][1];
		}
		if (out_r1 < m) {
			float* row_ptr = scores + static_cast<int64_t>(out_r1) * n;
			if (out_c0 < n) row_ptr[out_c0] = acc[nt][2];
			if (out_c1 < n) row_ptr[out_c1] = acc[nt][3];
		}
	}
}

// Parallel flat SoA HistoryIndex builder using atomicExch head-prepend chaining.
__global__ void __launch_bounds__(256, 4) history_index_build_k(
	int num_entries,
	int num_buckets,
	int capacity,
	bool is_pow2,
	uint32_t bucket_mask,
	const uint64_t* __restrict__ in_keys,
	const int32_t* __restrict__ in_values,
	int32_t* __restrict__ buckets,
	uint64_t* __restrict__ keys,
	int32_t* __restrict__ values,
	int32_t* __restrict__ next
) {
	const int slot = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
	if (slot >= num_entries || slot >= capacity) return;

	const uint64_t key = __ldg(in_keys + slot);
	const int32_t val = __ldg(in_values + slot);
	keys[slot] = key;
	values[slot] = val;

	const uint32_t bucket = bucket_for_key(key, num_buckets, is_pow2, bucket_mask);
	const int32_t prev = atomicExch(buckets + bucket, slot);
	next[slot] = prev;
}

// Flat SoA HistoryIndex batch lookup (no pointer chasing, bounded step guard).
template <bool USE_LDG>
__global__ void __launch_bounds__(256, 4) history_index_lookup_k(
	int num_queries,
	int num_buckets,
	int capacity,
	int max_chain_steps,
	bool is_pow2,
	uint32_t bucket_mask,
	const uint64_t* __restrict__ query_keys,
	const int32_t* __restrict__ buckets,
	const uint64_t* __restrict__ keys,
	const int32_t* __restrict__ values,
	const int32_t* __restrict__ next,
	int32_t* __restrict__ out_values,
	int32_t* __restrict__ out_probes
) {
	const int qid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
	if (qid >= num_queries) return;

	const uint64_t key = USE_LDG ? __ldg(query_keys + qid) : query_keys[qid];
	const uint32_t bucket = bucket_for_key(key, num_buckets, is_pow2, bucket_mask);
	int32_t slot = USE_LDG ? __ldg(buckets + bucket) : buckets[bucket];
	int32_t found = MXFP4_IDX_EMPTY_SLOT;
	int32_t steps = 0;

	while (slot >= 0 && slot < capacity && steps < max_chain_steps) {
		++steps;
		const uint64_t slot_key = USE_LDG ? __ldg(keys + slot) : keys[slot];
		if (slot_key == key) {
			found = USE_LDG ? __ldg(values + slot) : values[slot];
			break;
		}
		slot = USE_LDG ? __ldg(next + slot) : next[slot];
	}

	out_values[qid] = found;
	if (out_probes != nullptr) out_probes[qid] = steps;
}

}  // namespace mxfp4_idx

extern "C" int mxfp4_indexer_quant_launch(
	int rows, int dim, const float* src, uint8_t* data, uint8_t* sf_ue8m0, mxfp4_idx_stream_t stream
) {
	if (rows < 1 || dim < MXFP4_IDX_K_TILE || (dim & 63) != 0 || !src || !data || !sf_ue8m0) {
		return -1;
	}
	const int num_blocks = rows * (dim >> 5);
	mxfp4_idx::mxfp4_idx_quant_k<<<(num_blocks + 7) / 8, 256, 0, stream>>>(
		num_blocks, src, data, sf_ue8m0
	);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int mxfp4_indexer_scores_launch(
	int m, int n, int d, int mode,
	const uint8_t* q_data, const uint8_t* q_sf,
	const uint8_t* k_data, const uint8_t* k_sf,
	float* scores, mxfp4_idx_stream_t stream
) {
	if (m < 1 || n < 1 || d < MXFP4_IDX_K_TILE || (d & 63) != 0) return -1;
	if (!q_data || !q_sf || !k_data || !k_sf || !scores) return -1;

	if (mode == 0) {
		const int64_t total = static_cast<int64_t>(m) * static_cast<int64_t>(n);
		const int blocks = static_cast<int>((total + 7) / 8);
		mxfp4_idx::mxfp4_idx_scores_ref_k<<<blocks, 256, 0, stream>>>(
			m, n, d, q_data, q_sf, k_data, k_sf, scores
		);
	} else {
		const int grid_y = (m + 15) / 16;
		if (n >= 256) {
			const dim3 grid((n + 127) / 128, grid_y);
			mxfp4_idx::mxfp4_idx_scores_mma_k<4><<<grid, 128, 0, stream>>>(
				m, n, d, q_data, q_sf, k_data, k_sf, scores
			);
		} else {
			const dim3 grid((n + 63) / 64, grid_y);
			mxfp4_idx::mxfp4_idx_scores_mma_k<2><<<grid, 128, 0, stream>>>(
				m, n, d, q_data, q_sf, k_data, k_sf, scores
			);
		}
	}
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int history_index_build_launch(
	int num_entries, int num_buckets, int capacity,
	const uint64_t* in_keys, const int32_t* in_values,
	int32_t* buckets, uint64_t* keys, int32_t* values, int32_t* next,
	mxfp4_idx_stream_t stream
) {
	if (num_entries < 0 || num_buckets < 1 || capacity < 0 || num_entries > capacity) return -1;
	if (num_entries == 0) return 0;
	if (!in_keys || !in_values || !buckets || !keys || !values || !next) return -1;

	const bool is_pow2 = (num_buckets & (num_buckets - 1)) == 0;
	const uint32_t mask = is_pow2 ? static_cast<uint32_t>(num_buckets - 1) : 0u;
	mxfp4_idx::history_index_build_k<<<(num_entries + 255) / 256, 256, 0, stream>>>(
		num_entries, num_buckets, capacity, is_pow2, mask,
		in_keys, in_values, buckets, keys, values, next
	);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int history_index_lookup_launch(
	int num_queries, int num_buckets, int capacity, int max_chain_steps, int mode,
	const uint64_t* query_keys, const int32_t* buckets, const uint64_t* keys,
	const int32_t* values, const int32_t* next, int32_t* out_values, int32_t* out_probes,
	mxfp4_idx_stream_t stream
) {
	if (num_queries < 0 || num_buckets < 1 || capacity < 0 || max_chain_steps < 1) return -1;
	if (num_queries == 0) return 0;
	if (!query_keys || !buckets || !keys || !values || !next || !out_values) return -1;

	const bool is_pow2 = (num_buckets & (num_buckets - 1)) == 0;
	const uint32_t mask = is_pow2 ? static_cast<uint32_t>(num_buckets - 1) : 0u;
	const int blocks = (num_queries + 255) / 256;
	if (mode == 0) {
		mxfp4_idx::history_index_lookup_k<false><<<blocks, 256, 0, stream>>>(
			num_queries, num_buckets, capacity, max_chain_steps, is_pow2, mask,
			query_keys, buckets, keys, values, next, out_values, out_probes
		);
	} else {
		mxfp4_idx::history_index_lookup_k<true><<<blocks, 256, 0, stream>>>(
			num_queries, num_buckets, capacity, max_chain_steps, is_pow2, mask,
			query_keys, buckets, keys, values, next, out_values, out_probes
		);
	}
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}
