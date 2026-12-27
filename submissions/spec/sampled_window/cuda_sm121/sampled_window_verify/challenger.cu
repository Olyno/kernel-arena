// SM121a calibrated SampledWindow cutoff + per-width (2..8) verify projection kernels.
// Supports SPLIT={1,2,4} warps per output row for narrow projections and single-pass
// coalesced float4 weight reuse across WIDTH register accumulators. Zero PTX spills.
#include "sampled_window_verify.h"
#include "sampled_window_ops.cuh"

#include <stdlib.h>

namespace sw_spec {

// Per-width specialized matvec: single coalesced float4 weight load reused across WIDTH tokens.
template <int WIDTH, int SPLIT>
__global__ void __launch_bounds__(256) verify_matvec_spec_k(
	int rows,
	int cols,
	const float* __restrict__ x,
	const float* __restrict__ w,
	float* __restrict__ out
) {
	constexpr int kWarpsPerCta = 8;
	constexpr int kRowsPerCta = kWarpsPerCta / SPLIT;

	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int local_row = warp_id / SPLIT;
	const int split_id = warp_id - local_row * SPLIT;
	const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + local_row;
	const bool valid_row = (row < rows);
	if (SPLIT == 1 && !valid_row) return;

	const int cols4 = cols >> 2;
	const int stride = 32 * SPLIT;
	const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * cols);

	float acc[WIDTH];
#pragma unroll
	for (int t = 0; t < WIDTH; ++t) acc[t] = 0.0f;

	if (valid_row) {
		for (int k = split_id * 32 + lane; k < cols4; k += stride) {
			const float4 wv = __ldg(w4 + k);
#pragma unroll
			for (int t = 0; t < WIDTH; ++t) {
				const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * cols);
				const float4 xv = __ldg(x4 + k);
				acc[t] = fmaf(xv.x, wv.x, acc[t]);
				acc[t] = fmaf(xv.y, wv.y, acc[t]);
				acc[t] = fmaf(xv.z, wv.z, acc[t]);
				acc[t] = fmaf(xv.w, wv.w, acc[t]);
			}
		}

#pragma unroll
		for (int t = 0; t < WIDTH; ++t) acc[t] = warp_sum(acc[t]);
	}

	if (SPLIT == 1) {
		if (lane == 0) {
#pragma unroll
			for (int t = 0; t < WIDTH; ++t) {
				out[static_cast<size_t>(t) * rows + row] = acc[t];
			}
		}
		return;
	}

	__shared__ float sh_part[kRowsPerCta][SPLIT][WIDTH];
	if (valid_row && lane == 0) {
#pragma unroll
		for (int t = 0; t < WIDTH; ++t) sh_part[local_row][split_id][t] = acc[t];
	}
	__syncthreads();

	if (valid_row && split_id == 0 && lane < WIDTH) {
		float sum = 0.0f;
#pragma unroll
		for (int s = 0; s < SPLIT; ++s) sum += sh_part[local_row][s][lane];
		out[static_cast<size_t>(lane) * rows + row] = sum;
	}
}

// Dynamic-width baseline matvec (1 warp per row, runtime width loop).
__global__ void __launch_bounds__(256, 4) verify_matvec_generic_k(
	int width,
	int rows,
	int cols,
	const float* __restrict__ x,
	const float* __restrict__ w,
	float* __restrict__ out
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int row = static_cast<int>(blockIdx.x) * 8 + warp_id;
	if (row >= rows) return;

	const int cols4 = cols >> 2;
	const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * cols);

	for (int t = 0; t < width; ++t) {
		const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * cols);
		float acc = 0.0f;
		for (int k = lane; k < cols4; k += 32) {
			const float4 xv = __ldg(x4 + k);
			const float4 wv = __ldg(w4 + k);
			acc = fmaf(xv.x, wv.x, acc);
			acc = fmaf(xv.y, wv.y, acc);
			acc = fmaf(xv.z, wv.z, acc);
			acc = fmaf(xv.w, wv.w, acc);
		}
		acc = warp_sum(acc);
		if (lane == 0) out[static_cast<size_t>(t) * rows + row] = acc;
	}
}

template <int WIDTH>
static void dispatch_split(
	int split, int rows, int cols, const float* x, const float* w, float* out, cudaStream_t st
) {
	if (split == 4) {
		verify_matvec_spec_k<WIDTH, 4><<<(rows + 1) / 2, 256, 0, st>>>(rows, cols, x, w, out);
	} else if (split == 2) {
		verify_matvec_spec_k<WIDTH, 2><<<(rows + 3) / 4, 256, 0, st>>>(rows, cols, x, w, out);
	} else {
		verify_matvec_spec_k<WIDTH, 1><<<(rows + 7) / 8, 256, 0, st>>>(rows, cols, x, w, out);
	}
}

}  // namespace sw_spec

extern "C" void sw_window_init(SwSampledWindow* w, const float* rel_costs_opt) {
	if (w == nullptr) return;
	for (int b = 0; b < SW_NUM_BINS; ++b) {
		w->hits[b] = 0.0f;
		w->seen[b] = 0.0f;
	}
	for (int i = 0; i <= SW_MAX_WIDTH; ++i) {
		w->cost[i] = 0.0f;
		w->rel_cost[i] = (rel_costs_opt != nullptr && rel_costs_opt[i] > 0.0f)
			? rel_costs_opt[i]
			: sw_spec::kDefaultRelCost[i];
	}
	w->unit = 0.0f;
	w->survival = 1.0f;
	w->expected = 1.0f;
	w->selected_len = 0;
}

extern "C" void sw_window_start(SwSampledWindow* w) {
	if (w == nullptr) return;
	w->survival = 1.0f;
	w->expected = 1.0f;
	w->selected_len = 0;
}

extern "C" int sw_window_draw(SwSampledWindow* w, float conf_t1) {
	if (w == nullptr || w->selected_len >= SW_MAX_STEPS) return 0;
	const int i = w->selected_len;
	const float hit = sw_spec::keep_rate_host(w, conf_t1);
	float surv = w->survival;
	float exp_acc = w->expected;
	float best_rate = 0.0f;
	for (int m = i; m < SW_MAX_STEPS; ++m) {
		surv *= (m == i) ? hit : SW_AHEAD;
		exp_acc += surv;
		const float rate = exp_acc / fmaxf(sw_spec::width_cost_host(w, m + 1), 1e-6f);
		if (rate > best_rate) best_rate = rate;
	}
	if (best_rate <= w->expected / fmaxf(sw_spec::width_cost_host(w, i), 1e-6f)) return 0;
	w->survival *= hit;
	w->expected += w->survival;
	w->selected[i] = conf_t1;
	w->selected_len = i + 1;
	return 1;
}

extern "C" void sw_window_observe(SwSampledWindow* w, int accepted, float round_cost_ms) {
	if (w == nullptr) return;
	const int sel = w->selected_len;
	const int lim = (accepted + 1 < sel) ? (accepted + 1) : sel;
	for (int k = 0; k < lim; ++k) {
		const int bin = sw_spec::conf_bucket(w->selected[k]);
		w->seen[bin] += 1.0f;
		if (k < accepted) w->hits[bin] += 1.0f;
	}
	if (round_cost_ms > 0.0f && sel >= 0 && sel < SW_MAX_WIDTH) {
		const int width = sel + 1;
		w->cost[width] = (w->cost[width] > 0.0f)
			? (0.8f * w->cost[width] + 0.2f * round_cost_ms)
			: round_cost_ms;
		const float est = round_cost_ms / fmaxf(w->rel_cost[width], 1e-6f);
		w->unit = (w->unit > 0.0f) ? (0.8f * w->unit + 0.2f * est) : est;
	}
}

extern "C" int sw_sharpen_nucleus_f32(
	int count, const float* logits, float target_temp, float top_p, float* out_probs
) {
	if (count < 1 || count > 256 || logits == nullptr || out_probs == nullptr) return -1;
	int order[256];
	for (int i = 0; i < count; ++i) order[i] = i;
	for (int i = 1; i < count; ++i) {
		const int key = order[i];
		const float kv = logits[key];
		int j = i - 1;
		while (j >= 0 && logits[order[j]] < kv) {
			order[j + 1] = order[j];
			--j;
		}
		order[j + 1] = key;
	}
	const float inv_t = 1.0f / ((target_temp > 0.0f) ? (target_temp * SW_SHARPEN) : 1.0f);
	const float max_lg = logits[order[0]];
	float probs[256];
	float z = 0.0f;
	for (int i = 0; i < count; ++i) {
		probs[i] = expf((logits[order[i]] - max_lg) * inv_t);
		z += probs[i];
	}
	const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
	for (int i = 0; i < count; ++i) probs[i] *= inv_z;

	const float p_lim = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
	float cum = 0.0f;
	float kept_sum = 0.0f;
	for (int i = 0; i < count; ++i) out_probs[i] = 0.0f;
	for (int i = 0; i < count; ++i) {
		if (i > 0 && cum >= p_lim) break;
		out_probs[order[i]] = probs[i];
		kept_sum += probs[i];
		cum += probs[i];
	}
	if (kept_sum > 0.0f) {
		const float renorm = 1.0f / kept_sum;
		for (int i = 0; i < count; ++i) out_probs[i] *= renorm;
	}
	return 0;
}

extern "C" int sw_sampled_window_cut_launch(
	int steps, int topk, float target_temp, float top_p,
	const float* draft_logits, const float* bin_hits, const float* bin_seen,
	const float* cost_table, int32_t* out_keep_len, float* out_probs, sw_stream_t st
) {
	if (
		steps < 1 || steps > SW_MAX_STEPS || topk < 1 || topk > 32
		|| draft_logits == nullptr || out_keep_len == nullptr || out_probs == nullptr
	) return -1;
	sw_spec::sampled_window_cut_k<<<1, 32, 0, st>>>(
		steps, topk, target_temp, top_p, draft_logits, bin_hits, bin_seen, cost_table,
		out_keep_len, out_probs);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int sw_verify_matvec_specialized_launch(
	int width, int split, int rows, int cols,
	const float* x, const float* w, float* out, sw_stream_t st
) {
	if (
		width < 2 || width > SW_MAX_WIDTH || rows < 1 || cols < 4 || (cols & 3) != 0
		|| (split != 0 && split != 1 && split != 2 && split != 4)
		|| x == nullptr || w == nullptr || out == nullptr
		|| ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) != 0u
	) return -1;
	int eff_split = split;
	if (eff_split == 0) {
		if (rows <= 260 && cols >= 8192) eff_split = 4;
		else if (rows <= 260 && cols >= 2048) eff_split = 2;
		else eff_split = 1;
	}
	switch (width) {
		case 2: sw_spec::dispatch_split<2>(eff_split, rows, cols, x, w, out, st); break;
		case 3: sw_spec::dispatch_split<3>(eff_split, rows, cols, x, w, out, st); break;
		case 4: sw_spec::dispatch_split<4>(eff_split, rows, cols, x, w, out, st); break;
		case 5: sw_spec::dispatch_split<5>(eff_split, rows, cols, x, w, out, st); break;
		case 6: sw_spec::dispatch_split<6>(eff_split, rows, cols, x, w, out, st); break;
		case 7: sw_spec::dispatch_split<7>(eff_split, rows, cols, x, w, out, st); break;
		case 8: sw_spec::dispatch_split<8>(eff_split, rows, cols, x, w, out, st); break;
		default: return -1;
	}
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int sw_verify_matvec_generic_launch(
	int width, int rows, int cols,
	const float* x, const float* w, float* out, sw_stream_t st
) {
	if (
		width < 1 || width > SW_MAX_WIDTH || rows < 1 || cols < 4 || (cols & 3) != 0
		|| x == nullptr || w == nullptr || out == nullptr
		|| ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) != 0u
	) return -1;
	sw_spec::verify_matvec_generic_k<<<(rows + 7) / 8, 256, 0, st>>>(width, rows, cols, x, w, out);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}
