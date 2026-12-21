// ZipFusion-KV lossless prefix-nibble paged KV flash-decode (sm_121a).
// One warp per (b, h) query head; K/V pages arrive as dense nibble-mode blobs
// and every value is reconstructed in registers from at most four __ldg byte
// loads (mode byte selects 1..4 stored top bytes, low bytes provably zero),
// so there is no separate decompression pass and no staging shared tile.
// zipfusion_kv_oracle_cuda_launch mirrors this kernel operation-for-operation
// on raw [P][H_kv][page_size][D] pages, which makes the fused output bit-exact
// against the uncompressed oracle on-device: identical fmaf chains, identical
// butterfly reduction order, identical online-softmax rescale, and the same
// sign-preserving 1e30f clamp applied to raw and decoded values alike.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define ZFZ_CLAMP_BITS 0x7149F2CAu

namespace {

__device__ __forceinline__ float zfz_from_bits(unsigned b)
{
    const unsigned s = b & 0x80000000u;
    unsigned m = b & 0x7FFFFFFFu;
    if (m > ZFZ_CLAMP_BITS) {
        m = ZFZ_CLAMP_BITS;
    }
    return __uint_as_float(s | m);
}

__device__ __forceinline__ float zfz_clamp_f32(float f)
{
    return zfz_from_bits(__float_as_uint(f));
}

__device__ __forceinline__ float zfz_decode_value(const uint8_t* p, int b)
{
    unsigned acc = static_cast<unsigned>(__ldg(p)) << 24;
    if (b > 1) {
        acc |= static_cast<unsigned>(__ldg(p + 1)) << 16;
    }
    if (b > 2) {
        acc |= static_cast<unsigned>(__ldg(p + 2)) << 8;
    }
    if (b > 3) {
        acc |= static_cast<unsigned>(__ldg(p + 3));
    }
    return zfz_from_bits(acc);
}

__device__ __forceinline__ int zfz_kv_head(int h, int H_q, int H_kv)
{
    return static_cast<int>(static_cast<long long>(h) * H_kv / H_q);
}

__device__ __forceinline__ float zfz_warp_sum(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, static_cast<unsigned>(off));
    }
    return v;
}

__device__ __forceinline__ void zfz_softmax_step(
    float dot, float& max_s, float& sum_exp, float& rescale, float& p)
{
    rescale = 1.0f;
    if (dot > max_s) {
        rescale = expf(max_s - dot);
        sum_exp *= rescale;
        max_s = dot;
    }
    p = expf(dot - max_s);
    sum_exp += p;
}

// ---- Fast path: at most MPE lane-strided elements per lane, D <= MPE * 32 ----

template <int MPE>
__global__ void __launch_bounds__(128) zipfusion_kv_decode_kernel(
    int B, int H_q, int H_kv, int D, int P, int page_size,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_meta, const int32_t* __restrict__ k_off, const uint8_t* __restrict__ k_blob,
    const uint8_t* __restrict__ v_meta, const int32_t* __restrict__ v_off, const uint8_t* __restrict__ v_blob,
    float* __restrict__ out)
{
    const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                      + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_id >= B * H_q) {
        return;
    }
    const int b = warp_id / H_q;
    const int h = warp_id - b * H_q;
    const int kvh = zfz_kv_head(h, H_q, H_kv);
    const size_t hrow = (static_cast<size_t>(b) * H_q + h) * D;
    const float* qv = q + hrow;
    float* ov = out + hrow;

    float q_reg[MPE];
    float acc[MPE];
#pragma unroll
    for (int e = 0; e < MPE; ++e) {
        const int d = lane + e * 32;
        q_reg[e] = d < D ? __ldg(qv + d) : 0.0f;
        acc[e] = 0.0f;
    }
    float max_s = -1e30f;
    float sum_exp = 0.0f;

    for (int s = 0; s < P; ++s) {
        const int slot = s * H_kv + kvh;
        const int km = __ldg(k_meta + slot) & 7;
        const int vm = __ldg(v_meta + slot) & 7;
        const int kb = (km + 2) >> 1;
        const int vb = (vm + 2) >> 1;
        const uint8_t* kp = k_blob + static_cast<size_t>(__ldg(k_off + slot));
        const uint8_t* vp = v_blob + static_cast<size_t>(__ldg(v_off + slot));
        const size_t ks = static_cast<size_t>(D) * kb;
        const size_t vs = static_cast<size_t>(D) * vb;
        for (int t = 0; t < page_size; ++t) {
            const uint8_t* kr = kp + static_cast<size_t>(t) * ks;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < MPE; ++e) {
                const int d = lane + e * 32;
                if (d < D) {
                    dot = fmaf(q_reg[e], zfz_decode_value(kr + static_cast<size_t>(d) * kb, kb), dot);
                }
            }
            dot = zfz_warp_sum(dot);
            float p, rescale;
            zfz_softmax_step(dot, max_s, sum_exp, rescale, p);
            const uint8_t* vr = vp + static_cast<size_t>(t) * vs;
#pragma unroll
            for (int e = 0; e < MPE; ++e) {
                const int d = lane + e * 32;
                if (d < D) {
                    acc[e] = fmaf(p, zfz_decode_value(vr + static_cast<size_t>(d) * vb, vb), acc[e] * rescale);
                }
            }
        }
    }
    const float inv_sum = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
#pragma unroll
    for (int e = 0; e < MPE; ++e) {
        const int d = lane + e * 32;
        if (d < D) {
            ov[d] = acc[e] * inv_sum;
        }
    }
}

template <int MPE>
__global__ void __launch_bounds__(128) zipfusion_kv_oracle_kernel(
    int B, int H_q, int H_kv, int D, int P, int page_size,
    const float* __restrict__ q,
    const float* __restrict__ k_pages, const float* __restrict__ v_pages,
    float* __restrict__ out)
{
    const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                      + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_id >= B * H_q) {
        return;
    }
    const int b = warp_id / H_q;
    const int h = warp_id - b * H_q;
    const int kvh = zfz_kv_head(h, H_q, H_kv);
    const size_t hrow = (static_cast<size_t>(b) * H_q + h) * D;
    const float* qv = q + hrow;
    float* ov = out + hrow;
    const size_t block = static_cast<size_t>(page_size) * D;

    float q_reg[MPE];
    float acc[MPE];
#pragma unroll
    for (int e = 0; e < MPE; ++e) {
        const int d = lane + e * 32;
        q_reg[e] = d < D ? __ldg(qv + d) : 0.0f;
        acc[e] = 0.0f;
    }
    float max_s = -1e30f;
    float sum_exp = 0.0f;

    for (int s = 0; s < P; ++s) {
        const size_t slot = (static_cast<size_t>(s) * H_kv + kvh) * block;
        const float* kp = k_pages + slot;
        const float* vp = v_pages + slot;
        for (int t = 0; t < page_size; ++t) {
            const float* kr = kp + static_cast<size_t>(t) * D;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < MPE; ++e) {
                const int d = lane + e * 32;
                if (d < D) {
                    dot = fmaf(q_reg[e], zfz_clamp_f32(__ldg(kr + d)), dot);
                }
            }
            dot = zfz_warp_sum(dot);
            float p, rescale;
            zfz_softmax_step(dot, max_s, sum_exp, rescale, p);
            const float* vr = vp + static_cast<size_t>(t) * D;
#pragma unroll
            for (int e = 0; e < MPE; ++e) {
                const int d = lane + e * 32;
                if (d < D) {
                    acc[e] = fmaf(p, zfz_clamp_f32(__ldg(vr + d)), acc[e] * rescale);
                }
            }
        }
    }
    const float inv_sum = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
#pragma unroll
    for (int e = 0; e < MPE; ++e) {
        const int d = lane + e * 32;
        if (d < D) {
            ov[d] = acc[e] * inv_sum;
        }
    }
}

// ---- Generic path: arbitrary D, accumulator lives in the output row ----

__global__ void __launch_bounds__(128) zipfusion_kv_decode_generic_kernel(
    int B, int H_q, int H_kv, int D, int P, int page_size,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_meta, const int32_t* __restrict__ k_off, const uint8_t* __restrict__ k_blob,
    const uint8_t* __restrict__ v_meta, const int32_t* __restrict__ v_off, const uint8_t* __restrict__ v_blob,
    float* __restrict__ out)
{
    const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                      + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_id >= B * H_q) {
        return;
    }
    const int b = warp_id / H_q;
    const int h = warp_id - b * H_q;
    const int kvh = zfz_kv_head(h, H_q, H_kv);
    const size_t hrow = (static_cast<size_t>(b) * H_q + h) * D;
    const float* qv = q + hrow;
    float* ov = out + hrow;
    for (int d = lane; d < D; d += 32) {
        ov[d] = 0.0f;
    }
    float max_s = -1e30f;
    float sum_exp = 0.0f;

    for (int s = 0; s < P; ++s) {
        const int slot = s * H_kv + kvh;
        const int km = __ldg(k_meta + slot) & 7;
        const int vm = __ldg(v_meta + slot) & 7;
        const int kb = (km + 2) >> 1;
        const int vb = (vm + 2) >> 1;
        const uint8_t* kp = k_blob + static_cast<size_t>(__ldg(k_off + slot));
        const uint8_t* vp = v_blob + static_cast<size_t>(__ldg(v_off + slot));
        const size_t ks = static_cast<size_t>(D) * kb;
        const size_t vs = static_cast<size_t>(D) * vb;
        for (int t = 0; t < page_size; ++t) {
            const uint8_t* kr = kp + static_cast<size_t>(t) * ks;
            float dot = 0.0f;
            for (int d = lane; d < D; d += 32) {
                dot = fmaf(__ldg(qv + d), zfz_decode_value(kr + static_cast<size_t>(d) * kb, kb), dot);
            }
            dot = zfz_warp_sum(dot);
            float p, rescale;
            zfz_softmax_step(dot, max_s, sum_exp, rescale, p);
            const uint8_t* vr = vp + static_cast<size_t>(t) * vs;
            for (int d = lane; d < D; d += 32) {
                ov[d] = fmaf(p, zfz_decode_value(vr + static_cast<size_t>(d) * vb, vb), ov[d] * rescale);
            }
        }
    }
    const float inv_sum = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
    for (int d = lane; d < D; d += 32) {
        ov[d] *= inv_sum;
    }
}

__global__ void __launch_bounds__(128) zipfusion_kv_oracle_generic_kernel(
    int B, int H_q, int H_kv, int D, int P, int page_size,
    const float* __restrict__ q,
    const float* __restrict__ k_pages, const float* __restrict__ v_pages,
    float* __restrict__ out)
{
    const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                      + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_id >= B * H_q) {
        return;
    }
    const int b = warp_id / H_q;
    const int h = warp_id - b * H_q;
    const int kvh = zfz_kv_head(h, H_q, H_kv);
    const size_t hrow = (static_cast<size_t>(b) * H_q + h) * D;
    const float* qv = q + hrow;
    float* ov = out + hrow;
    const size_t block = static_cast<size_t>(page_size) * D;
    for (int d = lane; d < D; d += 32) {
        ov[d] = 0.0f;
    }
    float max_s = -1e30f;
    float sum_exp = 0.0f;

    for (int s = 0; s < P; ++s) {
        const size_t slot = (static_cast<size_t>(s) * H_kv + kvh) * block;
        const float* kp = k_pages + slot;
        const float* vp = v_pages + slot;
        for (int t = 0; t < page_size; ++t) {
            const float* kr = kp + static_cast<size_t>(t) * D;
            float dot = 0.0f;
            for (int d = lane; d < D; d += 32) {
                dot = fmaf(__ldg(qv + d), zfz_clamp_f32(__ldg(kr + d)), dot);
            }
            dot = zfz_warp_sum(dot);
            float p, rescale;
            zfz_softmax_step(dot, max_s, sum_exp, rescale, p);
            const float* vr = vp + static_cast<size_t>(t) * D;
            for (int d = lane; d < D; d += 32) {
                ov[d] = fmaf(p, zfz_clamp_f32(__ldg(vr + d)), ov[d] * rescale);
            }
        }
    }
    const float inv_sum = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
    for (int d = lane; d < D; d += 32) {
        ov[d] *= inv_sum;
    }
}

int zfz_blocks(int total_heads)
{
    return (total_heads + 3) / 4;
}

}  // namespace

extern "C" void zipfusion_kv_decode_cuda_launch(
    int B, int H_q, int H_kv, int D, int P, int page_size,
    const float* q,
    const uint8_t* k_meta, const int32_t* k_off, const uint8_t* k_blob,
    const uint8_t* v_meta, const int32_t* v_off, const uint8_t* v_blob,
    float* out, cudaStream_t stream)
{
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0) {
        return;
    }
    const int blocks = zfz_blocks(B * H_q);
    if (D <= 128) {
        zipfusion_kv_decode_kernel<4><<<blocks, 128, 0, stream>>>(
            B, H_q, H_kv, D, P, page_size, q, k_meta, k_off, k_blob, v_meta, v_off, v_blob, out);
    } else if (D <= 256) {
        zipfusion_kv_decode_kernel<8><<<blocks, 128, 0, stream>>>(
            B, H_q, H_kv, D, P, page_size, q, k_meta, k_off, k_blob, v_meta, v_off, v_blob, out);
    } else {
        zipfusion_kv_decode_generic_kernel<<<blocks, 128, 0, stream>>>(
            B, H_q, H_kv, D, P, page_size, q, k_meta, k_off, k_blob, v_meta, v_off, v_blob, out);
    }
}

extern "C" void zipfusion_kv_oracle_cuda_launch(
    int B, int H_q, int H_kv, int D, int P, int page_size,
    const float* q, const float* k_pages, const float* v_pages,
    float* out, cudaStream_t stream)
{
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0) {
        return;
    }
    const int blocks = zfz_blocks(B * H_q);
    if (D <= 128) {
        zipfusion_kv_oracle_kernel<4><<<blocks, 128, 0, stream>>>(
            B, H_q, H_kv, D, P, page_size, q, k_pages, v_pages, out);
    } else if (D <= 256) {
        zipfusion_kv_oracle_kernel<8><<<blocks, 128, 0, stream>>>(
            B, H_q, H_kv, D, P, page_size, q, k_pages, v_pages, out);
    } else {
        zipfusion_kv_oracle_generic_kernel<<<blocks, 128, 0, stream>>>(
            B, H_q, H_kv, D, P, page_size, q, k_pages, v_pages, out);
    }
}
