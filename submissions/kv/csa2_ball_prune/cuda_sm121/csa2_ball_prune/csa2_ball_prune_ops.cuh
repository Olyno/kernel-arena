// SPDX-License-Identifier: Apache-2.0
// Device primitives and workspace layout for 0-ULP Cauchy-Schwarz ball-bound
// sparse KV page pruning.
#ifndef CSA2_BALL_PRUNE_OPS_CUH
#define CSA2_BALL_PRUNE_OPS_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace csa2_bp {

constexpr uint64_t kAlign = 256ull;

static inline uint64_t align_up(uint64_t v, uint64_t a) {
	return (v + (a - 1ull)) & ~(a - 1ull);
}

struct WorkspaceView {
	float* c_scores;         // [num_pages]
	float* ub_scores;        // [num_pages]
	int32_t* survivor_ids;   // [num_pages]
	int32_t* survivor_count; // [1]
	float* q_norm;           // [1]
	float* tau;              // [1]
	uint8_t* is_seed;        // [num_pages]
};

static inline uint64_t workspace_bytes_calc(int num_pages) {
	if (num_pages <= 0) return 0ull;
	const uint64_t p = static_cast<uint64_t>(num_pages);
	uint64_t off = 0ull;
	off = align_up(off + p * sizeof(float), kAlign);     // c_scores
	off = align_up(off + p * sizeof(float), kAlign);     // ub_scores
	off = align_up(off + p * sizeof(int32_t), kAlign);   // survivor_ids
	off = align_up(off + sizeof(int32_t), kAlign);       // survivor_count
	off = align_up(off + sizeof(float), kAlign);         // q_norm
	off = align_up(off + sizeof(float), kAlign);         // tau
	off = align_up(off + p * sizeof(uint8_t), kAlign);   // is_seed
	return off;
}

static inline WorkspaceView bind_workspace(void* base, int num_pages) {
	uint8_t* ptr = static_cast<uint8_t*>(base);
	const uint64_t p = static_cast<uint64_t>(num_pages);
	uint64_t off = 0ull;
	WorkspaceView v{};
	v.c_scores = reinterpret_cast<float*>(ptr + off);
	off = align_up(off + p * sizeof(float), kAlign);
	v.ub_scores = reinterpret_cast<float*>(ptr + off);
	off = align_up(off + p * sizeof(float), kAlign);
	v.survivor_ids = reinterpret_cast<int32_t*>(ptr + off);
	off = align_up(off + p * sizeof(int32_t), kAlign);
	v.survivor_count = reinterpret_cast<int32_t*>(ptr + off);
	off = align_up(off + sizeof(int32_t), kAlign);
	v.q_norm = reinterpret_cast<float*>(ptr + off);
	off = align_up(off + sizeof(float), kAlign);
	v.tau = reinterpret_cast<float*>(ptr + off);
	off = align_up(off + sizeof(float), kAlign);
	v.is_seed = ptr + off;
	return v;
}

__device__ __forceinline__ float warp_sum(float v) {
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
	return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
	v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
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

// Conservative FP32 rounding slack factor: covers worst-case dot-product and norm
// rounding error (both in fl(dot(q, k)) rounding up and fl(dot(q, c)) rounding down).
__host__ __device__ __forceinline__ float fp32_round_gamma(int dim) {
	// Higham gamma_n with safety margin 4x for reduction + norm + sqrt rounding.
	const double nu = static_cast<double>(dim) * 5.960464477539063e-8;  // 2^-24
	const double g = (nu < 0.25) ? (nu / (1.0 - nu)) : 0.5;
	return static_cast<float>(4.0 * g + 2.384185791015625e-7);  // + 4 * 2^-24
}

// Exact upper bound on fl(dot(q, k)) for any k in ball(c, r):
//   ub = dot(q, c) + ||q|| * r + gamma(dim) * ||q|| * (||c|| + r) + ulp slack.
__device__ __forceinline__ float ball_upper_bound(
	float c_score, float q_norm, float c_norm, float radius, float gamma
) {
	const float qr = q_norm * radius;
	const float slack = gamma * q_norm * (c_norm + radius);
	const float raw = (c_score + qr) + slack;
	// Round upward by 4 ULPs so strict `<` prune is immune to final add rounding.
	return nextafterf(nextafterf(nextafterf(nextafterf(raw, INFINITY), INFINITY), INFINITY), INFINITY);
}

// Coalesced FP32 dot product across one warp (exact same reduction as baseline).
__device__ __forceinline__ float warp_dot_f32(
	const float* __restrict__ a, const float* __restrict__ b, int dim, int lane
) {
	float acc = 0.0f;
	for (int d = lane; d < dim; d += 32) {
		acc = fmaf(__ldg(a + d), __ldg(b + d), acc);
	}
	return warp_sum(acc);
}

// Coalesced FP64-accumulated Euclidean norm returned rounded up slightly in FP32.
__device__ __forceinline__ float warp_norm_up_f32(const float* __restrict__ a, int dim, int lane) {
	double acc = 0.0;
	for (int d = lane; d < dim; d += 32) {
		const double x = static_cast<double>(__ldg(a + d));
		acc = fma(x, x, acc);
	}
	const double s = warp_sum_f64(acc);
	const float n = static_cast<float>(sqrt(s));
	return nextafterf(n, INFINITY);
}

}  // namespace csa2_bp

#endif
