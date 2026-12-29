/* SPDX-License-Identifier: Apache-2.0
 * kv8_affine_opt.h — C ABI for 8.5-bit affine KV8 cache (group=64, 68 B/group)
 * with UseStepU32 / 0x4B000000 zero-I2F decode and tanh.approx.f32 SwiGLU
 * kernels. Provenance: independent implementation; KV8/affine metadata lineage
 * is MIT ROCm/plasm. */
#ifndef KV8_AFFINE_OPT_H
#define KV8_AFFINE_OPT_H

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
typedef cudaStream_t kv8_stream_t;
#else
typedef void* kv8_stream_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define KV8_GROUP_SIZE 64
#define KV8_GROUP_META_BYTES 4 /* half2(lo, scale) */
#define KV8_GROUP_BYTES (KV8_GROUP_SIZE + KV8_GROUP_META_BYTES) /* 68 B / 64 elems = 8.5 bits/elem */

/* Quantize float32 [rows, head_dim] into packed 8.5-bit affine KV8 groups:
 * codes [rows, head_dim] uint8 and meta [rows, head_dim / 64] packed half2 (lo, scale). */
int kv8_affine_quant_launch(
	int rows,
	int head_dim,
	const float* src,
	uint8_t* codes,
	uint32_t* meta_h2,
	kv8_stream_t stream
);

/* Dequantize 8.5-bit affine KV8 back to float32.
 * mode=0: scalar u8 + I2F baseline; mode=1: UseStepU32 + 0x4B000000 zero-I2F magic. */
int kv8_affine_dequant_launch(
	int rows,
	int head_dim,
	int mode,
	const uint8_t* codes,
	const uint32_t* meta_h2,
	float* dst,
	kv8_stream_t stream
);

/* Compute attention dot-product scores[s] = dot(q, K_kv8[s]) for s in [0, seq_len).
 * mode=0: baseline scalar u8 + I2F; mode=1: UseStepU32 + 0x4B000000 magic + hoisted affine lo. */
int kv8_affine_scores_launch(
	int seq_len,
	int head_dim,
	int mode,
	const float* q,
	const uint8_t* k_codes,
	const uint32_t* k_meta_h2,
	float* scores,
	kv8_stream_t stream
);

/* SwiGLU micro-benchmark: out[i] = silu(gate[i]) * up[i].
 * mode=0: baseline g / (1 + expf(-g)) * u; mode=1: hardware tanh.approx.f32 identity. */
int swiglu_opt_launch(
	int64_t count,
	int mode,
	const float* gate,
	const float* up,
	float* out,
	kv8_stream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
