/* sampled_window_verify.h — C ABI for calibrated T>0 SampledWindow cutoff,
 * SHARPEN=0.85 nucleus scaling, and per-width (2..8) verify projection kernels. */
#ifndef SAMPLED_WINDOW_VERIFY_H
#define SAMPLED_WINDOW_VERIFY_H

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
typedef cudaStream_t sw_stream_t;
#else
typedef void* sw_stream_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SW_MAX_WIDTH 8
#define SW_MAX_STEPS 7
#define SW_NUM_BINS 10
#define SW_AHEAD 0.8f
#define SW_SHARPEN 0.85f
#define SW_PRIOR_WEIGHT 6.0f
#define SW_PRIOR_EXP 1.4f

typedef struct {
	float hits[SW_NUM_BINS];
	float seen[SW_NUM_BINS];
	float cost[SW_MAX_WIDTH + 1];
	float rel_cost[SW_MAX_WIDTH + 1];
	float unit;
	float survival;
	float expected;
	float selected[SW_MAX_STEPS];
	int32_t selected_len;
} SwSampledWindow;

void sw_window_init(SwSampledWindow* w, const float* rel_costs_opt);
void sw_window_start(SwSampledWindow* w);
int sw_window_draw(SwSampledWindow* w, float conf_t1);
void sw_window_observe(SwSampledWindow* w, int accepted, float round_cost_ms);

/* Sort candidates descending, apply softmax at temp*0.85, truncate to top_p, renormalize. */
int sw_sharpen_nucleus_f32(
	int count,
	const float* logits,
	float target_temp,
	float top_p,
	float* out_probs
);

/* Single-CTA GPU SampledWindow cutoff + SHARPEN=0.85 nucleus distribution.
 * Input: draft_logits [steps, topk] (1 <= steps <= 7, 1 <= topk <= 32).
 * Output: out_keep_len [1], out_probs [steps, topk] (zeroed beyond out_keep_len). */
int sw_sampled_window_cut_launch(
	int steps,
	int topk,
	float target_temp,
	float top_p,
	const float* draft_logits,
	const float* bin_hits,
	const float* bin_seen,
	const float* cost_table,
	int32_t* out_keep_len,
	float* out_probs,
	sw_stream_t stream
);

/* Per-width specialized verify matvec: out[t, r] = dot(x[t], w[r]).
 * width in 2..8; split in {0(auto), 1, 2, 4}; cols must be multiple of 4. */
int sw_verify_matvec_specialized_launch(
	int width,
	int split,
	int rows,
	int cols,
	const float* x,
	const float* w,
	float* out,
	sw_stream_t stream
);

/* Dynamic-width baseline verify matvec for head-to-head benchmarking. */
int sw_verify_matvec_generic_launch(
	int width,
	int rows,
	int cols,
	const float* x,
	const float* w,
	float* out,
	sw_stream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
