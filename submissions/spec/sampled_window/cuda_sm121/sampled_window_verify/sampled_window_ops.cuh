/* sampled_window_ops.cuh — internal host+device math helpers for SampledWindow. */
#ifndef SAMPLED_WINDOW_OPS_CUH
#define SAMPLED_WINDOW_OPS_CUH

#include "sampled_window_verify.h"

#include <math.h>

namespace sw_spec {

__device__ __constant__ float kDefaultRelCostDev[SW_MAX_WIDTH + 1] = {
	1.00f, 1.00f, 1.04f, 1.08f, 1.12f, 1.16f, 1.20f, 1.24f, 1.28f
};

static constexpr float kDefaultRelCost[SW_MAX_WIDTH + 1] = {
	1.00f, 1.00f, 1.04f, 1.08f, 1.12f, 1.16f, 1.20f, 1.24f, 1.28f
};

static inline int conf_bucket(float prob) {
	const float clamped = (prob < 0.0f) ? 0.0f : ((prob > 0.999999f) ? 0.999999f : prob);
	const int idx = static_cast<int>(clamped * static_cast<float>(SW_NUM_BINS));
	return (idx < 0) ? 0 : ((idx >= SW_NUM_BINS) ? (SW_NUM_BINS - 1) : idx);
}

static inline float keep_rate_host(const SwSampledWindow* w, float prob) {
	const int bin = conf_bucket(prob);
	const float prior = SW_PRIOR_WEIGHT * powf((prob < 0.0f) ? 0.0f : prob, SW_PRIOR_EXP);
	return (w->hits[bin] + prior) / (w->seen[bin] + SW_PRIOR_WEIGHT);
}

static inline float width_cost_host(const SwSampledWindow* w, int n) {
	const int idx = (n < 0) ? 0 : ((n > SW_MAX_WIDTH) ? SW_MAX_WIDTH : n);
	if (w->unit > 0.0f) {
		return (w->cost[idx] > 0.0f) ? w->cost[idx] : (w->unit * w->rel_cost[idx]);
	}
	return w->rel_cost[idx];
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
	for (int off = 16; off > 0; off >>= 1) {
		v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
	}
	return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
	for (int off = 16; off > 0; off >>= 1) {
		v += __shfl_xor_sync(0xffffffffu, v, off);
	}
	return v;
}

/* Single-warp causal SampledWindow cutoff + SHARPEN=0.85 nucleus scaling.
 * Supports steps in 1..7 and topk in 1..32 with zero barriers and zero spills. */
__global__ void __launch_bounds__(32, 1) sampled_window_cut_k(
	int steps,
	int topk,
	float target_temp,
	float top_p,
	const float* __restrict__ draft_logits,
	const float* __restrict__ bin_hits,
	const float* __restrict__ bin_seen,
	const float* __restrict__ cost_table,
	int32_t* __restrict__ out_keep_len,
	float* __restrict__ out_probs
) {
	const int lane = static_cast<int>(threadIdx.x);
	const float eff_temp = (target_temp > 0.0f) ? (target_temp * SW_SHARPEN) : 1.0f;
	const float inv_temp = 1.0f / eff_temp;
	const float p_lim = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;

	float survival = 1.0f;
	float expected = 1.0f;
	int keep_len = 0;
	bool active = true;

	for (int s = 0; s < steps; ++s) {
		const size_t row_off = static_cast<size_t>(s) * topk;
		const bool in_k = (lane < topk);
		const float lg = in_k ? __ldg(draft_logits + row_off + lane) : -3.402823466e+38f;

		if (!active) {
			if (in_k) out_probs[row_off + lane] = 0.0f;
			continue;
		}

		/* Step 1: untempered T=1.0 confidence max_k softmax(logits, 1.0). */
		const float max_lg = warp_max(lg);
		const float e1 = in_k ? expf(lg - max_lg) : 0.0f;
		const float z1 = warp_sum(e1);
		const float p1 = (in_k && z1 > 0.0f) ? (e1 / z1) : 0.0f;
		const float conf = warp_max(p1);

		/* Step 2: calibrated causal continue/stop rule (independent of token draw). */
		const float clamped = fminf(fmaxf(conf, 0.0f), 0.999999f);
		const int bin = min(max(static_cast<int>(clamped * static_cast<float>(SW_NUM_BINS)), 0), SW_NUM_BINS - 1);
		const float hits = (bin_hits != nullptr) ? __ldg(bin_hits + bin) : 0.0f;
		const float seen = (bin_seen != nullptr) ? __ldg(bin_seen + bin) : 0.0f;
		const float hit = (hits + SW_PRIOR_WEIGHT * powf(fmaxf(conf, 0.0f), SW_PRIOR_EXP))
			/ (seen + SW_PRIOR_WEIGHT);

		float proj_s = survival;
		float proj_e = expected;
		float best_rate = 0.0f;
		for (int m = s; m < steps; ++m) {
			proj_s *= (m == s) ? hit : SW_AHEAD;
			proj_e += proj_s;
			const float c_next = (cost_table != nullptr) ? __ldg(cost_table + (m + 1)) : kDefaultRelCostDev[m + 1];
			best_rate = fmaxf(best_rate, proj_e / fmaxf(c_next, 1e-6f));
		}
		const float c_cur = (cost_table != nullptr) ? __ldg(cost_table + s) : kDefaultRelCostDev[s];
		if (best_rate <= expected / fmaxf(c_cur, 1e-6f)) {
			active = false;
			if (in_k) out_probs[row_off + lane] = 0.0f;
			continue;
		}

		survival *= hit;
		expected += survival;
		keep_len = s + 1;

		/* Step 3: SHARPEN=0.85 nucleus distribution truncated at top_p. */
		const float es = in_k ? expf((lg - max_lg) * inv_temp) : 0.0f;
		const float zs = warp_sum(es);
		float ps = (in_k && zs > 0.0f) ? (es / zs) : 0.0f;
		if (p_lim < 1.0f) {
			bool used = !in_k;
			float cum = 0.0f;
			float keep_p = 0.0f;
			for (int r = 0; r < topk; ++r) {
				const float cand = used ? -1.0f : ps;
				const float best = warp_max(cand);
				const unsigned winners = __ballot_sync(0xffffffffu, !used && ps == best);
				if (winners == 0u) break;
				const int pick = __ffs(static_cast<int>(winners)) - 1;
				if (lane == pick) {
					used = true;
					if (r == 0 || cum < p_lim) keep_p = ps;
				}
				cum += best;
			}
			ps = keep_p;
			const float zp = warp_sum(ps);
			ps = (in_k && zp > 0.0f) ? (ps / zp) : 0.0f;
		}
		if (in_k) out_probs[row_off + lane] = ps;
	}

	if (lane == 0) out_keep_len[0] = keep_len;
}

}  // namespace sw_spec

#endif
