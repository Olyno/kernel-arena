// SPDX-License-Identifier: Apache-2.0
// TurboQuant helpers: Gaussian Lloyd-Max codebooks, deterministic Rademacher signs,
// online warp FWHT-32/64/128 transforms, and LSB-first bit packing/unpacking.
#ifndef TURBOQUANT_KV_HELPERS_CUH
#define TURBOQUANT_KV_HELPERS_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kTqWarpsPerBlock = 4;
constexpr int kTqThreads = kTqWarpsPerBlock * 32;
constexpr int kTqMaxDim = 256;
constexpr int kTqMode2p5 = 0;
constexpr int kTqMode3p5 = 2;
constexpr float kTqPiHalfSqrt = 1.2533141373f;

__device__ __constant__ float kTqDevCb1[2] = {
    -0.79788456f, 0.79788456f
};

__device__ __constant__ float kTqDevCb2[4] = {
    -1.51041761f, -0.45278003f, 0.45278003f, 1.51041761f
};

__device__ __constant__ float kTqDevCb3[8] = {
    -2.15194570f, -1.34390928f, -0.75600528f, -0.24509418f,
    0.24509418f, 0.75600528f, 1.34390928f, 2.15194570f
};

__device__ __constant__ float kTqDevCb4[16] = {
    -2.73258958f, -2.06901723f, -1.61804639f, -1.25623120f,
    -0.94234046f, -0.65675912f, -0.38804830f, -0.12839503f,
    0.12839503f, 0.38804830f, 0.65675912f, 0.94234046f,
    1.25623120f, 1.61804639f, 2.06901723f, 2.73258958f
};

__host__ __device__ __forceinline__ bool tq_valid_dim(const int head_dim) {
    return head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256;
}

__host__ __device__ __forceinline__ void tq_mode_bits(
    const int mode,
    int& k_lo,
    int& k_hi,
    int& v_lo,
    int& v_hi
) {
    if (mode == kTqMode2p5) {
        k_lo = 2;
        k_hi = 1;
        v_lo = 3;
        v_hi = 2;
        return;
    }

    if (mode == kTqMode3p5) {
        k_lo = 3;
        k_hi = 2;
        v_lo = 4;
        v_hi = 3;
        return;
    }

    k_lo = 2;
    k_hi = 2;
    v_lo = 3;
    v_hi = 3;
}

__host__ __device__ __forceinline__ int tq_packed_bytes(const int head_dim, const int b_lo, const int b_hi) {
    const int half = head_dim / 2;
    return (half * b_lo) / 8 + (half * b_hi) / 8;
}

__device__ __forceinline__ const float* tq_dev_codebook(const int bits) {
    if (bits == 1) return kTqDevCb1;
    if (bits == 2) return kTqDevCb2;
    if (bits == 3) return kTqDevCb3;
    return kTqDevCb4;
}

__device__ __forceinline__ int tq_quantize_scalar(const float val, const int bits) {
    const float* const cb = tq_dev_codebook(bits);
    const int levels = 1 << bits;
    int best_idx = 0;
    float best_dist = fabsf(val - cb[0]);

    for (int i = 1; i < levels; ++i) {
        const float dist = fabsf(val - cb[i]);
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = i;
        }
    }

    return best_idx;
}

__device__ __forceinline__ float tq_rademacher_sign(const uint32_t seed, const uint32_t stream_id, const int idx) {
    uint32_t hash = seed ^ (stream_id * 0x9E3779B9u) ^ (static_cast<uint32_t>(idx) * 0x85EBCA6Bu);
    hash ^= hash >> 16;
    hash *= 0x7FEB352Du;
    hash ^= hash >> 15;
    hash *= 0x846CA68Bu;
    hash ^= hash >> 16;
    return (hash & 1u) == 0u ? 1.0f : -1.0f;
}

__device__ __forceinline__ float tq_warp_sum(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }

    return val;
}

// Butterfly over one 32/64/128-element FWHT block mapped contiguously across 32 lanes.
template <int BLOCK_VEC>
__device__ __forceinline__ void tq_warp_fwht_block(float* const vals, const int lane) {
    if constexpr (BLOCK_VEC >= 2) {
#pragma unroll
        for (int i = 0; i < BLOCK_VEC; i += 2) {
            const float lhs = vals[i];
            const float rhs = vals[i + 1];
            vals[i] = lhs + rhs;
            vals[i + 1] = lhs - rhs;
        }
    }

    if constexpr (BLOCK_VEC >= 4) {
#pragma unroll
        for (int i = 0; i < BLOCK_VEC; i += 4) {
            const float a0 = vals[i + 0];
            const float a1 = vals[i + 1];
            const float a2 = vals[i + 2];
            const float a3 = vals[i + 3];
            vals[i + 0] = a0 + a2;
            vals[i + 1] = a1 + a3;
            vals[i + 2] = a0 - a2;
            vals[i + 3] = a1 - a3;
        }
    }

#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const bool is_hi = (lane & off) != 0;

#pragma unroll
        for (int i = 0; i < BLOCK_VEC; ++i) {
            const float partner = __shfl_xor_sync(0xffffffffu, vals[i], off);
            vals[i] = is_hi ? (partner - vals[i]) : (vals[i] + partner);
        }
    }

    const float norm = rsqrtf(static_cast<float>(32 * BLOCK_VEC));

#pragma unroll
    for (int i = 0; i < BLOCK_VEC; ++i) {
        vals[i] *= norm;
    }
}

template <int HEAD_DIM>
__device__ __forceinline__ void tq_warp_rht_forward(
    float* const vals,
    const int lane,
    const uint32_t seed,
    const uint32_t stream_id
) {
    constexpr int kBlocks = (HEAD_DIM >= 128) ? (HEAD_DIM / 128) : 1;
    constexpr int kBlockLen = HEAD_DIM / kBlocks;
    constexpr int kBlockVec = kBlockLen / 32;

#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
        for (int i = 0; i < kBlockVec; ++i) {
            vals[blk * kBlockVec + i] *= tq_rademacher_sign(seed, stream_id, base + i);
        }

        tq_warp_fwht_block<kBlockVec>(vals + blk * kBlockVec, lane);
    }
}

template <int HEAD_DIM>
__device__ __forceinline__ void tq_warp_rht_inverse(
    float* const vals,
    const int lane,
    const uint32_t seed,
    const uint32_t stream_id
) {
    constexpr int kBlocks = (HEAD_DIM >= 128) ? (HEAD_DIM / 128) : 1;
    constexpr int kBlockLen = HEAD_DIM / kBlocks;
    constexpr int kBlockVec = kBlockLen / 32;

#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        tq_warp_fwht_block<kBlockVec>(vals + blk * kBlockVec, lane);
        const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
        for (int i = 0; i < kBlockVec; ++i) {
            vals[blk * kBlockVec + i] *= tq_rademacher_sign(seed, stream_id, base + i);
        }
    }
}

__device__ __forceinline__ int tq_read_bits(
    const uint8_t* __restrict__ src,
    const int coord,
    const int bits
) {
    const int bit_pos = coord * bits;
    const int byte_idx = bit_pos >> 3;
    const int bit_off = bit_pos & 7;
    uint32_t raw = static_cast<uint32_t>(src[byte_idx]);

    if (bit_off + bits > 8) {
        raw |= static_cast<uint32_t>(src[byte_idx + 1]) << 8;
    }

    return static_cast<int>((raw >> bit_off) & ((1u << bits) - 1u));
}

__device__ __forceinline__ void tq_pack_bits_warp(
    const uint8_t* const shared_codes,
    const int count,
    const int bits,
    const int lane,
    uint8_t* const dst
) {
    const int total_bytes = (count * bits) / 8;

    for (int byte_idx = lane; byte_idx < total_bytes; byte_idx += 32) {
        const int bit_start = byte_idx * 8;
        const int bit_end = bit_start + 8;
        int coord = bit_start / bits;
        uint8_t packed = 0u;

        while (coord * bits < bit_end && coord < count) {
            const int coord_bit = coord * bits;
            const int code_val = static_cast<int>(shared_codes[coord]);
            if (coord_bit >= bit_start) {
                packed |= static_cast<uint8_t>(code_val << (coord_bit - bit_start));
            } else {
                packed |= static_cast<uint8_t>(code_val >> (bit_start - coord_bit));
            }
            ++coord;
        }

        dst[byte_idx] = packed;
    }
}

}  // namespace

#endif  // TURBOQUANT_KV_HELPERS_CUH
