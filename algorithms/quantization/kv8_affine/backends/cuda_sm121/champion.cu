// SPDX-License-Identifier: Apache-2.0
// SM121a champion for quantization/kv8_affine: 8.5-bit affine KV8 cache
// (group=64, 68 B/group = 8.5 bpw) with half2(lo, scale) metadata, scalar I2F
// baseline (mode 0), UseStepU32/0x4B000000 zero-I2F magic decode and hoisted
// affine-group scoring (mode 1), plus tanh.approx.f32 SwiGLU micro-opt.
// Provenance: independent implementation; KV8/affine metadata lineage is MIT
// ROCm/plasm (no code from unlicensed sources).
#include "kv8_affine_opt.h"
#include "kv8_affine_opt.cuh"

namespace kv8_opt {

// One warp handles one 64-element group (2 elements/lane).
__global__ void __launch_bounds__(256, 4) kv8_quant_k(
	int num_groups,
	const float* __restrict__ src,
	uint8_t* __restrict__ codes,
	uint32_t* __restrict__ meta_h2
) {
	const int warp_global = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
	const int lane = static_cast<int>(threadIdx.x) & 31;
	if (warp_global >= num_groups) return;

	const size_t base = static_cast<size_t>(warp_global) * KV8_GROUP_SIZE;
	const float2 v2 = __ldg(reinterpret_cast<const float2*>(src + base) + lane);
	const float g_lo = warp_min(fminf(v2.x, v2.y));
	const float g_hi = warp_max(fmaxf(v2.x, v2.y));
	const float span = g_hi - g_lo;
	const float scale = (span > 0.0f) ? (span / 255.0f) : 0.0f;
	const float inv_scale = (span > 0.0f) ? (255.0f / span) : 0.0f;

	// Store metadata quantized to half2, then reconstruct exact stored lo/scale
	// so quantization matches the decoder's rounded metadata closely.
	const uint32_t packed_meta = pack_meta_h2(g_lo, scale);
	const float2 meta = unpack_meta_h2(packed_meta);
	const float lo_q = meta.x;
	const float inv_q = (meta.y > 0.0f) ? (1.0f / meta.y) : inv_scale;

	const uint8_t q0 = static_cast<uint8_t>(clamp_u8_rn((v2.x - lo_q) * inv_q));
	const uint8_t q1 = static_cast<uint8_t>(clamp_u8_rn((v2.y - lo_q) * inv_q));
	const uint16_t pair = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
	reinterpret_cast<uint16_t*>(codes + base)[lane] = pair;
	if (lane == 0) meta_h2[warp_global] = packed_meta;
}

// Baseline dequant: scalar u8 loads + integer-to-float conversion.
__global__ void __launch_bounds__(256, 4) kv8_dequant_base_k(
	int num_groups,
	const uint8_t* __restrict__ codes,
	const uint32_t* __restrict__ meta_h2,
	float* __restrict__ dst
) {
	const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
	const int total = num_groups * KV8_GROUP_SIZE;
	if (idx >= total) return;
	const int grp = idx >> 6;
	const float2 meta = unpack_meta_h2(__ldg(meta_h2 + grp));
	dst[idx] = fmaf(static_cast<float>(__ldg(codes + idx)), meta.y, meta.x);
}

// Optimized dequant: UseStepU32 packed load + 0x4B000000 zero-I2F magic bias.
__global__ void __launch_bounds__(256, 4) kv8_dequant_magic_u32_k(
	int num_groups,
	const uint8_t* __restrict__ codes,
	const uint32_t* __restrict__ meta_h2,
	float* __restrict__ dst
) {
	const int g_u32 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
	const int total_u32 = num_groups * (KV8_GROUP_SIZE / 4);
	if (g_u32 >= total_u32) return;
	const int grp = g_u32 >> 4;
	const float2 meta = unpack_meta_h2(__ldg(meta_h2 + grp));
	const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(codes) + g_u32);

	float4 out4;
	out4.x = fmaf(u8_to_f32_magic(packed), meta.y, meta.x);
	out4.y = fmaf(u8_to_f32_magic(packed >> 8), meta.y, meta.x);
	out4.z = fmaf(u8_to_f32_magic(packed >> 16), meta.y, meta.x);
	out4.w = fmaf(u8_to_f32_magic(packed >> 24), meta.y, meta.x);
	reinterpret_cast<float4*>(dst)[g_u32] = out4;
}

// Baseline KV8 dot-product scores: scalar u8 + I2F per element.
__global__ void __launch_bounds__(256, 4) kv8_scores_base_k(
	int seq_len,
	int head_dim,
	const float* __restrict__ q,
	const uint8_t* __restrict__ k_codes,
	const uint32_t* __restrict__ k_meta_h2,
	float* __restrict__ scores
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int tok = static_cast<int>(blockIdx.x) * 8 + warp_id;
	if (tok >= seq_len) return;

	const int groups_per_tok = head_dim >> 6;
	const uint8_t* row_c = k_codes + static_cast<size_t>(tok) * head_dim;
	const uint32_t* row_m = k_meta_h2 + static_cast<size_t>(tok) * groups_per_tok;

	float acc = 0.0f;
	for (int d = lane; d < head_dim; d += 32) {
		const float2 meta = unpack_meta_h2(__ldg(row_m + (d >> 6)));
		const float kv = fmaf(static_cast<float>(__ldg(row_c + d)), meta.y, meta.x);
		acc = fmaf(__ldg(q + d), kv, acc);
	}
	acc = warp_sum(acc);
	if (lane == 0) scores[tok] = acc;
}

// Optimized KV8 dot-product scores: UseStepU32 + 0x4B000000 zero-I2F magic +
// hoisted affine group metadata (scale * dot(q, q_byte) + lo * sum(q)).
__global__ void __launch_bounds__(256, 4) kv8_scores_magic_u32_k(
	int seq_len,
	int head_dim,
	const float* __restrict__ q,
	const uint8_t* __restrict__ k_codes,
	const uint32_t* __restrict__ k_meta_h2,
	float* __restrict__ scores
) {
	const int warp_id = static_cast<int>(threadIdx.x) >> 5;
	const int lane = static_cast<int>(threadIdx.x) & 31;
	const int tok = static_cast<int>(blockIdx.x) * 8 + warp_id;
	if (tok >= seq_len) return;

	const int groups_per_tok = head_dim >> 6;
	const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(k_codes + static_cast<size_t>(tok) * head_dim);
	const uint32_t* row_m = k_meta_h2 + static_cast<size_t>(tok) * groups_per_tok;
	const float4* q4_ptr = reinterpret_cast<const float4*>(q);

	float acc = 0.0f;
	for (int g = 0; g < groups_per_tok; ++g) {
		const float2 meta = unpack_meta_h2(__ldg(row_m + g));
		float dot_q = 0.0f;
		float sum_q = 0.0f;
		if (lane < 16) {
			const int step = g * 16 + lane;
			const uint32_t packed = __ldg(row_u32 + step);
			const float4 qv = __ldg(q4_ptr + step);
			dot_q = fmaf(qv.x, u8_to_f32_magic(packed), dot_q);
			dot_q = fmaf(qv.y, u8_to_f32_magic(packed >> 8), dot_q);
			dot_q = fmaf(qv.z, u8_to_f32_magic(packed >> 16), dot_q);
			dot_q = fmaf(qv.w, u8_to_f32_magic(packed >> 24), dot_q);
			sum_q = (qv.x + qv.y) + (qv.z + qv.w);
		}
		acc = fmaf(meta.y, dot_q, fmaf(meta.x, sum_q, acc));
	}
	acc = warp_sum(acc);
	if (lane == 0) scores[tok] = acc;
}

template <bool USE_TANH_APPROX>
__global__ void __launch_bounds__(256, 4) swiglu_vec4_k(
	int64_t count4,
	const float4* __restrict__ gate,
	const float4* __restrict__ up,
	float4* __restrict__ out
) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
	if (idx >= count4) return;
	const float4 gv = __ldg(gate + idx);
	const float4 uv = __ldg(up + idx);
	float4 res;
	if (USE_TANH_APPROX) {
		res.x = silu_tanh_approx(gv.x) * uv.x;
		res.y = silu_tanh_approx(gv.y) * uv.y;
		res.z = silu_tanh_approx(gv.z) * uv.z;
		res.w = silu_tanh_approx(gv.w) * uv.w;
	} else {
		res.x = silu_baseline(gv.x) * uv.x;
		res.y = silu_baseline(gv.y) * uv.y;
		res.z = silu_baseline(gv.z) * uv.z;
		res.w = silu_baseline(gv.w) * uv.w;
	}
	out[idx] = res;
}

}  // namespace kv8_opt

extern "C" int kv8_affine_quant_launch(
	int rows, int head_dim, const float* src, uint8_t* codes, uint32_t* meta_h2, kv8_stream_t st
) {
	if (rows < 1 || head_dim < KV8_GROUP_SIZE || (head_dim & 63) != 0 || !src || !codes || !meta_h2) {
		return -1;
	}
	const int num_groups = rows * (head_dim >> 6);
	kv8_opt::kv8_quant_k<<<(num_groups + 7) / 8, 256, 0, st>>>(num_groups, src, codes, meta_h2);
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int kv8_affine_dequant_launch(
	int rows, int head_dim, int mode, const uint8_t* codes, const uint32_t* meta_h2, float* dst, kv8_stream_t st
) {
	if (rows < 1 || head_dim < KV8_GROUP_SIZE || (head_dim & 63) != 0 || !codes || !meta_h2 || !dst) {
		return -1;
	}
	const int num_groups = rows * (head_dim >> 6);
	if (mode == 0) {
		const int total = num_groups * KV8_GROUP_SIZE;
		kv8_opt::kv8_dequant_base_k<<<(total + 255) / 256, 256, 0, st>>>(num_groups, codes, meta_h2, dst);
	} else {
		const int total_u32 = num_groups * (KV8_GROUP_SIZE / 4);
		kv8_opt::kv8_dequant_magic_u32_k<<<(total_u32 + 255) / 256, 256, 0, st>>>(num_groups, codes, meta_h2, dst);
	}
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int kv8_affine_scores_launch(
	int seq_len, int head_dim, int mode, const float* q, const uint8_t* k_codes,
	const uint32_t* k_meta_h2, float* scores, kv8_stream_t st
) {
	if (seq_len < 1 || head_dim < KV8_GROUP_SIZE || (head_dim & 63) != 0 || !q || !k_codes || !k_meta_h2 || !scores) {
		return -1;
	}
	const int blocks = (seq_len + 7) / 8;
	if (mode == 0) {
		kv8_opt::kv8_scores_base_k<<<blocks, 256, 0, st>>>(seq_len, head_dim, q, k_codes, k_meta_h2, scores);
	} else {
		kv8_opt::kv8_scores_magic_u32_k<<<blocks, 256, 0, st>>>(seq_len, head_dim, q, k_codes, k_meta_h2, scores);
	}
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

extern "C" int swiglu_opt_launch(
	int64_t count, int mode, const float* gate, const float* up, float* out, kv8_stream_t st
) {
	if (count < 4 || (count & 3) != 0 || !gate || !up || !out) return -1;
	const int64_t count4 = count >> 2;
	const int blocks = static_cast<int>((count4 + 255) / 256);
	const float4* g4 = reinterpret_cast<const float4*>(gate);
	const float4* u4 = reinterpret_cast<const float4*>(up);
	float4* o4 = reinterpret_cast<float4*>(out);
	if (mode == 0) {
		kv8_opt::swiglu_vec4_k<false><<<blocks, 256, 0, st>>>(count4, g4, u4, o4);
	} else {
		kv8_opt::swiglu_vec4_k<true><<<blocks, 256, 0, st>>>(count4, g4, u4, o4);
	}
	return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

// Arena ABI: quantize to packed 8.5-bit groups inside caller-owned workspace
// (codes then half2 group metadata), then dequantize with mode 0 scalar I2F or
// mode 1 UseStepU32/0x4B000000 zero-I2F magic. Both modes are bit-exact.
extern "C" void kv8_affine_cuda_launch(
	int rows, int head_dim, int mode, const float* k_src, float* out,
	void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
	if (rows < 1 || head_dim < KV8_GROUP_SIZE || (head_dim & 63) != 0 || !k_src || !out || !ws) return;
	const unsigned long long codes_bytes =
		static_cast<unsigned long long>(rows) * static_cast<unsigned long long>(head_dim);
	const unsigned long long meta_bytes =
		static_cast<unsigned long long>(rows) * static_cast<unsigned long long>(head_dim / KV8_GROUP_SIZE) * 4ull;
	if (ws_bytes < codes_bytes + meta_bytes || (reinterpret_cast<uintptr_t>(ws) & 255u) != 0u) return;
	uint8_t* codes = static_cast<uint8_t*>(ws);
	uint32_t* meta_h2 = reinterpret_cast<uint32_t*>(codes + codes_bytes);
	if (kv8_affine_quant_launch(rows, head_dim, k_src, codes, meta_h2, stream) != 0) return;
	(void)kv8_affine_dequant_launch(rows, head_dim, mode, codes, meta_h2, out, stream);
}
