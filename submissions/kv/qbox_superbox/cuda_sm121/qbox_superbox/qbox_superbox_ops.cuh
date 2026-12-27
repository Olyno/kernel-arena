// SPDX-License-Identifier: Apache-2.0
// Device helpers for exact QBox x KBox sign-split 4-GEMM and per-coordinate
// 4-corner interval bounds with Higham FP32 rounding margins.
#ifndef QBOX_SUPERBOX_OPS_CUH
#define QBOX_SUPERBOX_OPS_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace qbox_sb {

__device__ __forceinline__ float warp_sum(float v) {
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
	return v;
}

__device__ __forceinline__ float warp_min(float v) {
	v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
	v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
	v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
	v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
	v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
	return v;
}

__device__ __forceinline__ float warp_max(float v) {
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
	return v;
}

// Higham FP32 rounding slack: covers worst-case dot-product rounding across dim.
__host__ __device__ __forceinline__ float higham_gamma(int dim) {
	const double nu = static_cast<double>(dim) * 5.960464477539063e-8;  // 2^-24
	const double g = (nu < 0.25) ? (nu / (1.0 - nu)) : 0.5;
	return static_cast<float>(4.0 * g + 2.384185791015625e-7);  // + 4 * 2^-24
}

__device__ __forceinline__ float round_up_4ulp(float x) {
	if (!isfinite(x)) return x;
	x = nextafterf(x, INFINITY);
	x = nextafterf(x, INFINITY);
	x = nextafterf(x, INFINITY);
	return nextafterf(x, INFINITY);
}

__device__ __forceinline__ float round_dn_4ulp(float x) {
	if (!isfinite(x)) return x;
	x = nextafterf(x, -INFINITY);
	x = nextafterf(x, -INFINITY);
	x = nextafterf(x, -INFINITY);
	return nextafterf(x, -INFINITY);
}

// Accumulate 4 non-negative sign-split terms for exact QBox x KBox 4-GEMM interval bounds.
// Every coordinate uses:
//   q = q+ - q-,  q+ in [q_lo+, q_hi+], q- in [q_lo-, q_hi-]
//   k = k+ - k-,  k+ in [k_lo+, k_hi+], k- in [k_lo-, k_hi-]
//   UB = (q_hi+ . k_hi+) + (q_hi- . k_hi-) - (q_lo+ . k_lo-) - (q_lo- . k_lo+)
//   LB = (q_lo+ . k_lo+) + (q_lo- . k_lo-) - (q_hi+ . k_hi-) - (q_hi- . k_hi+)
__device__ __forceinline__ void sign_split_accum(
	float ql, float qh, float kl, float kh,
	float& pp_hi, float& nn_hi, float& pn_lo, float& np_lo,
	float& pp_lo, float& nn_lo, float& pn_hi, float& np_hi
) {
	const float qp_h = fmaxf(qh, 0.0f);
	const float qp_l = fmaxf(ql, 0.0f);
	const float qn_h = fmaxf(-ql, 0.0f);
	const float qn_l = fmaxf(-qh, 0.0f);
	const float kp_h = fmaxf(kh, 0.0f);
	const float kp_l = fmaxf(kl, 0.0f);
	const float kn_h = fmaxf(-kl, 0.0f);
	const float kn_l = fmaxf(-kh, 0.0f);

	pp_hi = fmaf(qp_h, kp_h, pp_hi);
	nn_hi = fmaf(qn_h, kn_h, nn_hi);
	pn_lo = fmaf(qp_l, kn_l, pn_lo);
	np_lo = fmaf(qn_l, kp_l, np_lo);

	pp_lo = fmaf(qp_l, kp_l, pp_lo);
	nn_lo = fmaf(qn_l, kn_l, nn_lo);
	pn_hi = fmaf(qp_h, kn_h, pn_hi);
	np_hi = fmaf(qn_h, kp_h, np_hi);
}

// Per-coordinate exact 4-corner interval product (tightest on zero-straddling boxes).
__device__ __forceinline__ void corner_exact_accum(
	float ql, float qh, float kl, float kh,
	float& ub_acc, float& lb_acc, float& abs_acc
) {
	const float p00 = ql * kl;
	const float p01 = ql * kh;
	const float p10 = qh * kl;
	const float p11 = qh * kh;
	const float c_hi = fmaxf(fmaxf(p00, p01), fmaxf(p10, p11));
	const float c_lo = fminf(fminf(p00, p01), fminf(p10, p11));
	ub_acc += c_hi;
	lb_acc += c_lo;
	abs_acc += fmaxf(fabsf(c_hi), fabsf(c_lo));
}

}  // namespace qbox_sb

#endif
