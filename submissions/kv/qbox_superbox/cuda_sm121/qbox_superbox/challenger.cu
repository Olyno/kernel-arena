// SPDX-License-Identifier: Apache-2.0
// SM121a clean-room QBox x KBox 4-GEMM interval indexer and exact block selector.
#include "qbox_superbox.h"
#include "qbox_superbox_ops.cuh"

namespace qbox_sb {

// Build axis-aligned [lo, hi] boxes covering every contiguous block (zero stride blind spots).
__global__ void __launch_bounds__(256, 4) qbox_build_boxes_k(
	int seq_len,
	int dim,
	int block_size,
	int num_boxes,
	const float* __restrict__ vecs,
	float* __restrict__ box_lo,
	float* __restrict__ box_hi
) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
	const int64_t total = static_cast<int64_t>(num_boxes) * static_cast<int64_t>(dim);
	if (idx >= total) return;

	const int box = static_cast<int>(idx / dim);
	const int d = static_cast<int>(idx - static_cast<int64_t>(box) * dim);
	const int start = box * block_size;
	const int end = (start + block_size < seq_len) ? (start + block_size) : seq_len;

	float lo = __ldg(vecs + static_cast<size_t>(start) * dim + d);
	float hi = lo;
	for (int t = start + 1; t < end; ++t) {
		const float v = __ldg(vecs + static_cast<size_t>(t) * dim + d);
		lo = fminf(lo, v);
		hi = fmaxf(hi, v);
	}
	box_lo[idx] = lo;
	box_hi[idx] = hi;
}

// Mode 1: Exact sign-split 4-GEMM interval UB/LB with Higham FP32 margin.
// One warp handles 4 consecutive KBoxes for a given QBox to reuse QBox loads.
template <int NT>
__global__ void __launch_bounds__(256, 4) qbox_superbox_ub_4gemm_k(
	int num_qb,
	int num_kb,
	int dim,
	float gamma,
	const float* __restrict__ q_lo,
	const float* __restrict__ q_hi,
	const float* __restrict__ k_lo,
	const float* __restrict__ k_hi,
	float* __restrict__ ub_out,
	float* __restrict__ lb_out
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int kb_base = (static_cast<int>(blockIdx.x) * 8 + warp_id) * NT;
	const int qb = static_cast<int>(blockIdx.y);
	if (qb >= num_qb || kb_base >= num_kb) return;

	const float* ql_p = q_lo + static_cast<size_t>(qb) * dim;
	const float* qh_p = q_hi + static_cast<size_t>(qb) * dim;

	float pp_hi[NT], nn_hi[NT], pn_lo[NT], np_lo[NT];
	float pp_lo[NT], nn_lo[NT], pn_hi[NT], np_hi[NT];
#pragma unroll
	for (int i = 0; i < NT; ++i) {
		pp_hi[i] = 0.0f;
		nn_hi[i] = 0.0f;
		pn_lo[i] = 0.0f;
		np_lo[i] = 0.0f;
		pp_lo[i] = 0.0f;
		nn_lo[i] = 0.0f;
		pn_hi[i] = 0.0f;
		np_hi[i] = 0.0f;
	}

	for (int d = lane; d < dim; d += 32) {
		const float ql = __ldg(ql_p + d);
		const float qh = __ldg(qh_p + d);
#pragma unroll
		for (int i = 0; i < NT; ++i) {
			const int kb = kb_base + i;
			if (kb < num_kb) {
				const size_t off = static_cast<size_t>(kb) * dim + d;
				sign_split_accum(
					ql, qh, __ldg(k_lo + off), __ldg(k_hi + off),
					pp_hi[i], nn_hi[i], pn_lo[i], np_lo[i],
					pp_lo[i], nn_lo[i], pn_hi[i], np_hi[i]
				);
			}
		}
	}

#pragma unroll
	for (int i = 0; i < NT; ++i) {
		const int kb = kb_base + i;
		if (kb >= num_kb) continue;
		const float pos_hi = warp_sum(pp_hi[i] + nn_hi[i]);
		const float neg_lo = warp_sum(pn_lo[i] + np_lo[i]);
		const float pos_lo = warp_sum(pp_lo[i] + nn_lo[i]);
		const float neg_hi = warp_sum(pn_hi[i] + np_hi[i]);
		if (lane == 0) {
			const float abs_ub = pos_hi + neg_lo;
			const float abs_lb = pos_lo + neg_hi;
			const float slack_u = gamma * fmaxf(abs_ub, pos_hi + neg_hi);
			const float slack_l = gamma * fmaxf(abs_lb, pos_hi + neg_hi);
			const int64_t out_i = static_cast<int64_t>(qb) * num_kb + kb;
			ub_out[out_i] = round_up_4ulp((pos_hi - neg_lo) + slack_u);
			if (lb_out != nullptr) lb_out[out_i] = round_dn_4ulp((pos_lo - neg_hi) - slack_l);
		}
	}
}

// Mode 2: Exact per-coordinate 4-corner interval UB/LB with Higham FP32 margin.
template <int NT>
__global__ void __launch_bounds__(256, 4) qbox_superbox_ub_exact_k(
	int num_qb,
	int num_kb,
	int dim,
	float gamma,
	const float* __restrict__ q_lo,
	const float* __restrict__ q_hi,
	const float* __restrict__ k_lo,
	const float* __restrict__ k_hi,
	float* __restrict__ ub_out,
	float* __restrict__ lb_out
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int kb_base = (static_cast<int>(blockIdx.x) * 8 + warp_id) * NT;
	const int qb = static_cast<int>(blockIdx.y);
	if (qb >= num_qb || kb_base >= num_kb) return;

	const float* ql_p = q_lo + static_cast<size_t>(qb) * dim;
	const float* qh_p = q_hi + static_cast<size_t>(qb) * dim;

	float ub[NT], lb[NT], ab[NT];
#pragma unroll
	for (int i = 0; i < NT; ++i) {
		ub[i] = 0.0f;
		lb[i] = 0.0f;
		ab[i] = 0.0f;
	}

	for (int d = lane; d < dim; d += 32) {
		const float ql = __ldg(ql_p + d);
		const float qh = __ldg(qh_p + d);
#pragma unroll
		for (int i = 0; i < NT; ++i) {
			const int kb = kb_base + i;
			if (kb < num_kb) {
				const size_t off = static_cast<size_t>(kb) * dim + d;
				corner_exact_accum(ql, qh, __ldg(k_lo + off), __ldg(k_hi + off), ub[i], lb[i], ab[i]);
			}
		}
	}

#pragma unroll
	for (int i = 0; i < NT; ++i) {
		const int kb = kb_base + i;
		if (kb >= num_kb) continue;
		const float u_s = warp_sum(ub[i]);
		const float l_s = warp_sum(lb[i]);
		const float a_s = warp_sum(ab[i]);
		if (lane == 0) {
			const float slack = gamma * a_s;
			const int64_t out_i = static_cast<int64_t>(qb) * num_kb + kb;
			ub_out[out_i] = round_up_4ulp(u_s + slack);
			if (lb_out != nullptr) lb_out[out_i] = round_dn_4ulp(l_s - slack);
		}
	}
}

// Baseline exact block-pair max dot product: max_{q in QBox i, k in KBox j} dot(q, k).
__global__ void __launch_bounds__(256, 4) qbox_exact_block_max_k(
	int q_len,
	int k_len,
	int dim,
	int q_block_size,
	int k_block_size,
	int num_qb,
	int num_kb,
	const float* __restrict__ q_vecs,
	const float* __restrict__ k_vecs,
	float* __restrict__ block_max_out
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int kb = static_cast<int>(blockIdx.x) * 8 + warp_id;
	const int qb = static_cast<int>(blockIdx.y);
	if (qb >= num_qb || kb >= num_kb) return;

	const int qs = qb * q_block_size;
	const int qe = (qs + q_block_size < q_len) ? (qs + q_block_size) : q_len;
	const int ks = kb * k_block_size;
	const int ke = (ks + k_block_size < k_len) ? (ks + k_block_size) : k_len;

	float best = -INFINITY;
	for (int qi = qs; qi < qe; ++qi) {
		const float* qp = q_vecs + static_cast<size_t>(qi) * dim;
		for (int ki = ks; ki < ke; ++ki) {
			const float* kp = k_vecs + static_cast<size_t>(ki) * dim;
			float acc = 0.0f;
			for (int d = lane; d < dim; d += 32) {
				acc = fmaf(__ldg(qp + d), __ldg(kp + d), acc);
			}
			const float s = warp_sum(acc);
			best = fmaxf(best, s);
		}
	}
	if (lane == 0) block_max_out[static_cast<int64_t>(qb) * num_kb + kb] = best;
}

// Retain every KBox j with ub[i, j] >= tau[i] (strict `<` prune preserves ties).
__global__ void __launch_bounds__(256, 4) qbox_select_blocks_k(
	int num_qb,
	int num_kb,
	const float* __restrict__ ub,
	const float* __restrict__ tau,
	uint8_t* __restrict__ retain_mask,
	int32_t* __restrict__ out_counts
) {
	const int qb = static_cast<int>(blockIdx.y);
	if (qb >= num_qb) return;
	const float th = __ldg(tau + qb);
	const int kb = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
	int keep = 0;
	if (kb < num_kb) {
		const int64_t idx = static_cast<int64_t>(qb) * num_kb + kb;
		keep = !(__ldg(ub + idx) < th) ? 1 : 0;
		retain_mask[idx] = static_cast<uint8_t>(keep);
	}
	if (out_counts != nullptr) {
		const unsigned mask = __activemask();
		const int cnt = __popc(__ballot_sync(mask, keep != 0));
		if ((threadIdx.x & 31) == 0 && cnt > 0) {
			atomicAdd(out_counts + qb, cnt);
		}
	}
}

}  // namespace qbox_sb

extern "C" int qbox_build_boxes_launch(
	int seq_len, int dim, int block_size, const float* vecs,
	float* box_lo, float* box_hi, qbox_sb_stream_t stream
) {
	if (seq_len < 1 || dim < 1 || block_size < 1 || !vecs || !box_lo || !box_hi) return -1;
	const int num_boxes = (seq_len + block_size - 1) / block_size;
	const int64_t total = static_cast<int64_t>(num_boxes) * dim;
	const int blocks = static_cast<int>((total + 255) / 256);
	qbox_sb::qbox_build_boxes_k<<<blocks, 256, 0, stream>>>(
		seq_len, dim, block_size, num_boxes, vecs, box_lo, box_hi
	);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int qbox_interval_ub_launch(
	int num_qb, int num_kb, int dim, int mode,
	const float* q_lo, const float* q_hi, const float* k_lo, const float* k_hi,
	float* ub_out, float* lb_out, qbox_sb_stream_t stream
) {
	if (num_qb < 1 || num_kb < 1 || dim < 1 || (mode != 1 && mode != 2)) return -1;
	if (!q_lo || !q_hi || !k_lo || !k_hi || !ub_out) return -1;
	const float gamma = qbox_sb::higham_gamma(dim);
	const int nt = (num_kb >= 32) ? 4 : 1;
	const dim3 grid((num_kb + 8 * nt - 1) / (8 * nt), num_qb);
	if (mode == 1) {
		if (nt == 4) {
			qbox_sb::qbox_superbox_ub_4gemm_k<4><<<grid, 256, 0, stream>>>(
				num_qb, num_kb, dim, gamma, q_lo, q_hi, k_lo, k_hi, ub_out, lb_out
			);
		} else {
			qbox_sb::qbox_superbox_ub_4gemm_k<1><<<grid, 256, 0, stream>>>(
				num_qb, num_kb, dim, gamma, q_lo, q_hi, k_lo, k_hi, ub_out, lb_out
			);
		}
	} else {
		if (nt == 4) {
			qbox_sb::qbox_superbox_ub_exact_k<4><<<grid, 256, 0, stream>>>(
				num_qb, num_kb, dim, gamma, q_lo, q_hi, k_lo, k_hi, ub_out, lb_out
			);
		} else {
			qbox_sb::qbox_superbox_ub_exact_k<1><<<grid, 256, 0, stream>>>(
				num_qb, num_kb, dim, gamma, q_lo, q_hi, k_lo, k_hi, ub_out, lb_out
			);
		}
	}
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int qbox_exact_block_max_launch(
	int q_len, int k_len, int dim, int q_block_size, int k_block_size,
	const float* q_vecs, const float* k_vecs, float* block_max_out, qbox_sb_stream_t stream
) {
	if (q_len < 1 || k_len < 1 || dim < 1 || q_block_size < 1 || k_block_size < 1) return -1;
	if (!q_vecs || !k_vecs || !block_max_out) return -1;
	const int num_qb = (q_len + q_block_size - 1) / q_block_size;
	const int num_kb = (k_len + k_block_size - 1) / k_block_size;
	const dim3 grid((num_kb + 7) / 8, num_qb);
	qbox_sb::qbox_exact_block_max_k<<<grid, 256, 0, stream>>>(
		q_len, k_len, dim, q_block_size, k_block_size, num_qb, num_kb, q_vecs, k_vecs, block_max_out
	);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int qbox_select_blocks_launch(
	int num_qb, int num_kb, const float* ub, const float* tau,
	uint8_t* retain_mask, int32_t* out_counts, qbox_sb_stream_t stream
) {
	if (num_qb < 1 || num_kb < 1 || !ub || !tau || !retain_mask) return -1;
	if (out_counts != nullptr) cudaMemsetAsync(out_counts, 0, static_cast<size_t>(num_qb) * sizeof(int32_t), stream);
	const dim3 grid((num_kb + 255) / 256, num_qb);
	qbox_sb::qbox_select_blocks_k<<<grid, 256, 0, stream>>>(num_qb, num_kb, ub, tau, retain_mask, out_counts);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}
