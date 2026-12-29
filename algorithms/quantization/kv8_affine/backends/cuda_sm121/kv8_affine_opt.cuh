/* SPDX-License-Identifier: Apache-2.0
 * kv8_affine_opt.cuh — internal device primitives for 8.5-bit affine KV8
 * (UseStepU32 + 0x4B000000 zero-I2F magic) and tanh.approx.f32 SwiGLU.
 * Provenance: independent implementation; KV8/affine metadata lineage is MIT
 * ROCm/plasm. */
#ifndef KV8_AFFINE_OPT_CUH
#define KV8_AFFINE_OPT_CUH

#include "kv8_affine_opt.h"

#include <cuda_fp16.h>
#include <math.h>

namespace kv8_opt {

static constexpr uint32_t kF32MagicBase = 0x4B000000u; /* 2^23 = 8388608.0f */
static constexpr float kF32MagicSub = 8388608.0f;

/* Exact zero-I2F byte->float conversion for q in [0, 255]. */
__device__ __forceinline__ float u8_to_f32_magic(uint32_t q_byte) {
	return __uint_as_float(kF32MagicBase | (q_byte & 0xFFu)) - kF32MagicSub;
}

__device__ __forceinline__ float2 unpack_meta_h2(uint32_t raw_h2) {
	const __half2 h2 = *reinterpret_cast<const __half2*>(&raw_h2);
	return __half22float2(h2);
}

__device__ __forceinline__ uint32_t pack_meta_h2(float lo, float scale) {
	const __half2 h2 = __floats2half2_rn(lo, scale);
	return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float silu_baseline(float g) {
	return g / (1.0f + expf(-g));
}

__device__ __forceinline__ float silu_tanh_approx(float g) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
	float th = 0.0f;
	asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * g));
	return fmaf(0.5f, th, 0.5f) * g;
#else
	return fmaf(0.5f, tanhf(0.5f * g), 0.5f) * g;
#endif
}

__device__ __forceinline__ float warp_min(float v) {
#pragma unroll
	for (int off = 16; off > 0; off >>= 1) {
		v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
	}
	return v;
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

__device__ __forceinline__ float clamp_u8_rn(float val) {
	const float c = fminf(fmaxf(val, 0.0f), 255.0f);
	return rintf(c);
}

}  // namespace kv8_opt

#endif
