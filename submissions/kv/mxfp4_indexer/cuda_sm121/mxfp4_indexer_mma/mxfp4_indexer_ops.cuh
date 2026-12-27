// SPDX-License-Identifier: Apache-2.0
// Device primitives for OCP MXFP4 (e2m1 + ue8m0) encoding/decoding,
// SM121a m16n8k64 block-scaled MMA, and flat SoA HistoryIndex hashing.
#ifndef MXFP4_INDEXER_OPS_CUH
#define MXFP4_INDEXER_OPS_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace mxfp4_idx {

// Exact OCP E2M1 magnitude-sign decode for a 4-bit nibble.
__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
	const uint32_t exp = (nib >> 1) & 0x3u;
	const uint32_t man = nib & 0x1u;
	const uint32_t mag = (exp == 0u) ? (man * 0x3F000000u) : (((126u + exp) << 23) | (man << 22));
	return __uint_as_float(mag | ((nib & 0x8u) ? 0x80000000u : 0u));
}

// Exact OCP UE8M0 power-of-two scale decode: 2^(code - 127), 0xFF reserved as NaN -> 0.
__device__ __forceinline__ float ue8m0_to_f32(uint8_t code) {
	if (code == 0xFFu) return 0.0f;
	if (code == 0u) return 5.877471754111438e-39f;  // 2^-127
	return __uint_as_float(static_cast<uint32_t>(code) << 23);
}

// Encode a positive block max into the smallest UE8M0 exponent s = 2^(e-127)
// such that 6.0 * s >= amax (within representable [2^-127, 2^127] range).
__device__ __forceinline__ uint8_t amax_to_ue8m0(float amax) {
	if (!(amax > 0.0f)) return 127u;
	const float ratio = amax * (1.0f / 6.0f);
	const uint32_t bits = __float_as_uint(ratio);
	int exp = static_cast<int>((bits >> 23) & 0xFFu);
	// Round up to next power of two when mantissa is non-zero so ratio <= scale.
	if ((bits & 0x007FFFFFu) != 0u) exp += 1;
	if (exp < 0) exp = 0;
	if (exp > 254) exp = 254;
	return static_cast<uint8_t>(exp);
}

// Software fallback / reference E2M1 round-to-nearest-even encoder for 1 value.
__device__ __forceinline__ uint32_t f32_to_e2m1_sw(float x) {
	const uint32_t sign = (x < 0.0f) ? 8u : 0u;
	const float a = fabsf(x);
	uint32_t mag = 0u;
	if (a > 5.0f) {
		mag = 7u;
	} else if (a >= 3.5f) {
		mag = 6u;
	} else if (a > 2.5f) {
		mag = 5u;
	} else if (a >= 1.75f) {
		mag = 4u;
	} else if (a > 1.25f) {
		mag = 3u;
	} else if (a >= 0.75f) {
		mag = 2u;
	} else if (a > 0.25f) {
		mag = 1u;
	}
	return sign | mag;
}

// Pack two FP32 values (lo -> bits 0..3, hi -> bits 4..7) into one E2M1x2 byte.
__device__ __forceinline__ uint32_t pack_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM121_ALL)
	uint32_t dst = 0u;
	asm volatile(
		"{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }"
		: "=r"(dst)
		: "f"(hi), "f"(lo)
	);
	return dst;
#else
	return f32_to_e2m1_sw(lo) | (f32_to_e2m1_sw(hi) << 4);
#endif
}

// Native SM121a OCP MXFP4 m16n8k64 block-scaled TensorCore MMA (scale_vec::2X, ue8m0).
// A: [16, 64] row-major e2m1, B: [64, 8] col-major (= [8, 64] row-major) e2m1.
// sfa / sfb carry packed (sf_k0 | (sf_k1 << 8)) in low 16 bits for active lanes.
__device__ __forceinline__ void mma_mxf4_m16n8k64(
	float (&acc)[4],
	uint32_t a0,
	uint32_t a1,
	uint32_t a2,
	uint32_t a3,
	uint32_t b0,
	uint32_t b1,
	uint32_t sfa,
	uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM121_ALL)
	const uint16_t zero = 0u;
	asm volatile(
		"mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col."
		"f32.e2m1.e2m1.f32.ue8m0 "
		"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
		"{%10}, {%11,%12}, {%13}, {%14,%15};\n"
		: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
		  "r"(sfa), "h"(zero), "h"(zero), "r"(sfb), "h"(zero), "h"(zero)
	);
#else
	(void)acc;
	(void)a0;
	(void)a1;
	(void)a2;
	(void)a3;
	(void)b0;
	(void)b1;
	(void)sfa;
	(void)sfb;
#endif
}

__device__ __forceinline__ float warp_max(float v) {
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
	v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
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

// Public-domain splitmix64 finalizer for uniform hash-bucket distribution.
__device__ __forceinline__ uint64_t hash_key_mix64(uint64_t k) {
	k ^= k >> 30;
	k *= 0xBF58476D1CE4E5B9ull;
	k ^= k >> 27;
	k *= 0x94D049BB133111EBull;
	k ^= k >> 31;
	return k;
}

__device__ __forceinline__ uint32_t bucket_for_key(uint64_t key, int num_buckets, bool is_pow2, uint32_t mask) {
	const uint64_t h = hash_key_mix64(key);
	if (is_pow2) return static_cast<uint32_t>(h) & mask;
	return static_cast<uint32_t>(h % static_cast<uint64_t>(num_buckets));
}

}  // namespace mxfp4_idx

#endif
