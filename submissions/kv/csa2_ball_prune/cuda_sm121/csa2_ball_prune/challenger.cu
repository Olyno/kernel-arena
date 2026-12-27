// SPDX-License-Identifier: Apache-2.0
// SM121a 0-ULP Cauchy-Schwarz ball-bound sparse KV page pruning and exact scorer.
#include "csa2_ball_prune.h"
#include "csa2_ball_prune_ops.cuh"

namespace csa2_bp {

// Build enclosing Euclidean ball (centroid, ||centroid||, radius) per KV page.
// One warp per page; FP64 accumulation + upward FP32 rounding guarantees 0-ULP safety.
__global__ void __launch_bounds__(256, 4) csa2_ball_build_k(
	int seq_len,
	int dim,
	int page_size,
	int num_pages,
	const float* __restrict__ keys,
	float* __restrict__ centroids,
	float* __restrict__ c_norms,
	float* __restrict__ radii
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int page = static_cast<int>(blockIdx.x) * 8 + warp_id;
	if (page >= num_pages) return;

	const int start = page * page_size;
	const int end = (start + page_size < seq_len) ? (start + page_size) : seq_len;
	const int count = end - start;
	const double inv_count = 1.0 / static_cast<double>(count);
	float* c_ptr = centroids + static_cast<size_t>(page) * dim;

	// Pass 1: exact page centroid in FP64, stored in FP32.
	double cn_sq = 0.0;
	for (int d = lane; d < dim; d += 32) {
		double sum = 0.0;
		for (int t = start; t < end; ++t) {
			sum += static_cast<double>(__ldg(keys + static_cast<size_t>(t) * dim + d));
		}
		const float mean_f = static_cast<float>(sum * inv_count);
		c_ptr[d] = mean_f;
		const double md = static_cast<double>(mean_f);
		cn_sq = fma(md, md, cn_sq);
	}
	const float c_norm = nextafterf(static_cast<float>(sqrt(warp_sum_f64(cn_sq))), INFINITY);

	// Pass 2: max Euclidean distance from the *stored* FP32 centroid to every key.
	float r_max = 0.0f;
	for (int t = start; t < end; ++t) {
		const float* k_ptr = keys + static_cast<size_t>(t) * dim;
		double d_sq = 0.0;
		for (int d = lane; d < dim; d += 32) {
			const double diff = static_cast<double>(__ldg(k_ptr + d)) - static_cast<double>(c_ptr[d]);
			d_sq = fma(diff, diff, d_sq);
		}
		const float dist = static_cast<float>(sqrt(warp_sum_f64(d_sq)));
		r_max = fmaxf(r_max, dist);
	}
	if (lane == 0) {
		c_norms[page] = c_norm;
		radii[page] = (r_max > 0.0f) ? nextafterf(r_max, INFINITY) : 0.0f;
	}
}

// Baseline exact full-scan dot product: one warp per token.
__global__ void __launch_bounds__(256, 4) csa2_ball_score_all_k(
	int seq_len,
	int dim,
	const float* __restrict__ q,
	const float* __restrict__ keys,
	float* __restrict__ out_scores
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int tok = static_cast<int>(blockIdx.x) * 8 + warp_id;
	if (tok >= seq_len) return;
	const float s = warp_dot_f32(q, keys + static_cast<size_t>(tok) * dim, dim, lane);
	if (lane == 0) out_scores[tok] = s;
}

// Compute ||q||_2 (rounded upward in FP32) once per query.
__global__ void __launch_bounds__(32, 1) csa2_q_norm_k(
	int dim,
	const float* __restrict__ q,
	float* __restrict__ q_norm_out
) {
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const float qn = warp_norm_up_f32(q, dim, lane);
	if (lane == 0) q_norm_out[0] = qn;
}

// Compute centroid score and 0-ULP Cauchy-Schwarz upper bound per page.
__global__ void __launch_bounds__(256, 4) csa2_ball_ub_k(
	int dim,
	int num_pages,
	float gamma,
	const float* __restrict__ q,
	const float* __restrict__ q_norm_ptr,
	const float* __restrict__ centroids,
	const float* __restrict__ c_norms,
	const float* __restrict__ radii,
	float* __restrict__ c_scores,
	float* __restrict__ ub_scores,
	uint8_t* __restrict__ is_seed
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int page = static_cast<int>(blockIdx.x) * 8 + warp_id;
	if (page >= num_pages) return;

	const float qn = __ldg(q_norm_ptr);
	const float cs = warp_dot_f32(q, centroids + static_cast<size_t>(page) * dim, dim, lane);
	if (lane == 0) {
		const float cn = __ldg(c_norms + page);
		const float r = __ldg(radii + page);
		c_scores[page] = cs;
		ub_scores[page] = ball_upper_bound(cs, qn, cn, r, gamma);
		is_seed[page] = 0u;
	}
}

// Single-block seed selector: pick top-S pages by centroid score, score them exactly,
// and extract the exact top_k-th largest seed score as threshold tau.
// Guarantees tau <= true global top_k-th score (zero false prunes).
__global__ void __launch_bounds__(256, 1) csa2_seed_tau_k(
	int seq_len,
	int dim,
	int page_size,
	int num_pages,
	int top_k,
	int seed_pages,
	const float* __restrict__ q,
	const float* __restrict__ keys,
	const float* __restrict__ c_scores,
	uint8_t* __restrict__ is_seed,
	float* __restrict__ out_scores,
	float* __restrict__ tau_out,
	int32_t* __restrict__ survivor_count
) {
	__shared__ float s_seed_vals[CSA2_BP_MAX_SEED_TOKENS];
	__shared__ float s_best_val[8];
	__shared__ int s_best_idx[8];
	__shared__ int s_seed_pages[CSA2_BP_MAX_SEED_TOKENS];
	__shared__ int s_seed_tok_count;
	__shared__ float s_tau;

	const int tid = static_cast<int>(threadIdx.x);
	const int warp = tid >> 5;
	const int lane = tid & 31;

	if (tid == 0) {
		survivor_count[0] = 0;
		s_seed_tok_count = 0;
		s_tau = -INFINITY;
	}
	__syncthreads();

	// Pick seed_pages with highest centroid score (greedy argmax with visited flag).
	int chosen = 0;
	for (int s = 0; s < seed_pages; ++s) {
		float local_v = -INFINITY;
		int local_i = -1;
		for (int p = tid; p < num_pages; p += 256) {
			if (is_seed[p] == 0u) {
				const float v = c_scores[p];
				if (v > local_v) {
					local_v = v;
					local_i = p;
				}
			}
		}
#pragma unroll
		for (int off = 16; off > 0; off >>= 1) {
			const float ov = __shfl_xor_sync(0xFFFFFFFFu, local_v, off);
			const int oi = __shfl_xor_sync(0xFFFFFFFFu, local_i, off);
			if (ov > local_v || (ov == local_v && oi >= 0 && (local_i < 0 || oi < local_i))) {
				local_v = ov;
				local_i = oi;
			}
		}
		if (lane == 0) {
			s_best_val[warp] = local_v;
			s_best_idx[warp] = local_i;
		}
		__syncthreads();
		if (tid == 0) {
			float bv = -INFINITY;
			int bi = -1;
			for (int w = 0; w < 8; ++w) {
				if (s_best_val[w] > bv || (s_best_val[w] == bv && s_best_idx[w] >= 0 && (bi < 0 || s_best_idx[w] < bi))) {
					bv = s_best_val[w];
					bi = s_best_idx[w];
				}
			}
			if (bi >= 0) {
				is_seed[bi] = 1u;
				s_seed_pages[chosen] = bi;
				++chosen;
			}
		}
		__syncthreads();
	}
	chosen = __shfl_sync(0xFFFFFFFFu, chosen, 0);
	if (tid == 0) s_seed_tok_count = chosen;
	__syncthreads();
	const int n_chosen = s_seed_tok_count;

	// Score all tokens in chosen seed pages using the exact warp_dot_f32 reduction.
	int m = 0;
	for (int ci = 0; ci < n_chosen; ++ci) {
		const int p = s_seed_pages[ci];
		const int start = p * page_size;
		const int end = (start + page_size < seq_len) ? (start + page_size) : seq_len;
		const int count = end - start;
		for (int off = warp; off < count; off += 8) {
			const int tok = start + off;
			const float sc = warp_dot_f32(q, keys + static_cast<size_t>(tok) * dim, dim, lane);
			if (lane == 0) {
				out_scores[tok] = sc;
				if (m + off < CSA2_BP_MAX_SEED_TOKENS) s_seed_vals[m + off] = sc;
			}
		}
		m += count;
	}
	__syncthreads();
	if (m > CSA2_BP_MAX_SEED_TOKENS) m = CSA2_BP_MAX_SEED_TOKENS;

	// Find exact top_k-th largest value among seed scores (handles ties strictly).
	if (top_k > 0 && m >= top_k) {
		for (int idx = tid; idx < m; idx += 256) {
			const float cand = s_seed_vals[idx];
			int gt = 0;
			int ge = 0;
			for (int j = 0; j < m; ++j) {
				const float v = s_seed_vals[j];
				if (v > cand) ++gt;
				if (v >= cand) ++ge;
			}
			if (gt < top_k && ge >= top_k) s_tau = cand;
		}
	}
	__syncthreads();
	if (tid == 0) tau_out[0] = s_tau;
}

// Mark pages surviving the 0-ULP bound: survive iff is_seed[p] || ub[p] >= tau.
__global__ void __launch_bounds__(256, 4) csa2_mark_survivors_k(
	int seq_len,
	int page_size,
	int num_pages,
	const float* __restrict__ ub_scores,
	const float* __restrict__ tau_ptr,
	const uint8_t* __restrict__ is_seed,
	int32_t* __restrict__ survivor_ids,
	int32_t* __restrict__ survivor_count,
	uint8_t* __restrict__ out_survive_mask,
	float* __restrict__ out_scores
) {
	const int p = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
	if (p >= num_pages) return;

	const float tau = __ldg(tau_ptr);
	const uint8_t seed = is_seed[p];
	const bool keep = (seed != 0u) || !(ub_scores[p] < tau);
	if (out_survive_mask != nullptr) out_survive_mask[p] = keep ? 1u : 0u;

	if (keep) {
		if (seed == 0u) {
			const int dst = atomicAdd(survivor_count, 1);
			survivor_ids[dst] = p;
		}
	} else {
		const int start = p * page_size;
		const int end = (start + page_size < seq_len) ? (start + page_size) : seq_len;
		for (int t = start; t < end; ++t) out_scores[t] = -INFINITY;
	}
}

// Exact dot-product scoring for non-seed surviving pages only (zero key DRAM on pruned pages).
__global__ void __launch_bounds__(256, 4) csa2_score_survivors_k(
	int seq_len,
	int dim,
	int page_size,
	const float* __restrict__ q,
	const float* __restrict__ keys,
	const int32_t* __restrict__ survivor_ids,
	const int32_t* __restrict__ survivor_count,
	float* __restrict__ out_scores
) {
	const int s_idx = static_cast<int>(blockIdx.x);
	if (s_idx >= __ldg(survivor_count)) return;
	const int page = __ldg(survivor_ids + s_idx);
	const int start = page * page_size;
	const int end = (start + page_size < seq_len) ? (start + page_size) : seq_len;
	const int count = end - start;
	const int warp = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;

	for (int off = warp; off < count; off += 8) {
		const int tok = start + off;
		const float sc = warp_dot_f32(q, keys + static_cast<size_t>(tok) * dim, dim, lane);
		if (lane == 0) out_scores[tok] = sc;
	}
}

}  // namespace csa2_bp

extern "C" uint64_t csa2_ball_workspace_bytes(int num_pages) {
	return csa2_bp::workspace_bytes_calc(num_pages);
}

extern "C" int csa2_ball_build_launch(
	int seq_len, int dim, int page_size, const float* keys,
	float* centroids, float* c_norms, float* radii, csa2_bp_stream_t stream
) {
	if (seq_len < 1 || dim < 1 || page_size < 1 || !keys || !centroids || !c_norms || !radii) return -1;
	const int num_pages = (seq_len + page_size - 1) / page_size;
	csa2_bp::csa2_ball_build_k<<<(num_pages + 7) / 8, 256, 0, stream>>>(
		seq_len, dim, page_size, num_pages, keys, centroids, c_norms, radii
	);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int csa2_ball_score_all_launch(
	int seq_len, int dim, const float* q, const float* keys, float* out_scores, csa2_bp_stream_t stream
) {
	if (seq_len < 1 || dim < 1 || !q || !keys || !out_scores) return -1;
	csa2_bp::csa2_ball_score_all_k<<<(seq_len + 7) / 8, 256, 0, stream>>>(seq_len, dim, q, keys, out_scores);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int csa2_ball_prune_score_launch(
	int seq_len, int dim, int page_size, int top_k,
	const float* q, const float* keys, const float* centroids, const float* c_norms, const float* radii,
	void* workspace, uint64_t workspace_bytes, float* out_scores,
	int32_t* out_survivors, uint8_t* out_survive_mask, csa2_bp_stream_t stream
) {
	if (seq_len < 1 || dim < 1 || page_size < 1 || top_k < 1) return -1;
	if (!q || !keys || !centroids || !c_norms || !radii || !workspace || !out_scores) return -1;
	const int num_pages = (seq_len + page_size - 1) / page_size;
	const uint64_t need = csa2_bp::workspace_bytes_calc(num_pages);
	if (workspace_bytes < need || (reinterpret_cast<uintptr_t>(workspace) & (csa2_bp::kAlign - 1ull)) != 0ull) {
		return -1;
	}
	const csa2_bp::WorkspaceView ws = csa2_bp::bind_workspace(workspace, num_pages);
	const int p_blocks_8 = (num_pages + 7) / 8;
	const int p_blocks_256 = (num_pages + 255) / 256;
	const int max_seed_pages = (page_size <= CSA2_BP_MAX_SEED_TOKENS) ? (CSA2_BP_MAX_SEED_TOKENS / page_size) : 0;
	int seed_pages = (top_k + page_size - 1) / page_size;
	if (seed_pages > num_pages) seed_pages = num_pages;
	if (seed_pages > max_seed_pages) seed_pages = max_seed_pages;
	const float gamma = csa2_bp::fp32_round_gamma(dim);

	csa2_bp::csa2_q_norm_k<<<1, 32, 0, stream>>>(dim, q, ws.q_norm);
	csa2_bp::csa2_ball_ub_k<<<p_blocks_8, 256, 0, stream>>>(
		dim, num_pages, gamma, q, ws.q_norm, centroids, c_norms, radii, ws.c_scores, ws.ub_scores, ws.is_seed
	);
	csa2_bp::csa2_seed_tau_k<<<1, 256, 0, stream>>>(
		seq_len, dim, page_size, num_pages, top_k, seed_pages, q, keys,
		ws.c_scores, ws.is_seed, out_scores, ws.tau, ws.survivor_count
	);
	csa2_bp::csa2_mark_survivors_k<<<p_blocks_256, 256, 0, stream>>>(
		seq_len, page_size, num_pages, ws.ub_scores, ws.tau, ws.is_seed,
		ws.survivor_ids, ws.survivor_count, out_survive_mask, out_scores
	);
	csa2_bp::csa2_score_survivors_k<<<num_pages, 256, 0, stream>>>(
		seq_len, dim, page_size, q, keys, ws.survivor_ids, ws.survivor_count, out_scores
	);
	if (out_survivors != nullptr) {
		cudaMemcpyAsync(out_survivors, ws.survivor_count, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
	}
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}
