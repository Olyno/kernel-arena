// SM121 Challenger (`radix_topk`) for sampling/fused_sampler:
// Parallel 256-thread block-wide 4-pass 8-bit MSB radix select + online max reduction.
// Eliminates the O(top_k * vocab) single-thread bottleneck (0 register spills, exact tie handling).
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t fs_float_to_ord(float f) {
    if (!(f == f)) return 0u;
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float fs_ord_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

__device__ __forceinline__ uint32_t block_exclusive_desc_scan_256(
    int tid, uint32_t count_desc, uint32_t (&warp_totals)[8]
) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t inc = count_desc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t other = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += other;
    }
    if (lane == 31) warp_totals[warp] = inc;
    __syncthreads();

    if (warp == 0) {
        uint32_t wt = (lane < 8) ? warp_totals[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t other = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += other;
        }
        if (lane < 8) warp_totals[lane] = wt;
    }
    __syncthreads();

    const uint32_t warp_off = (warp > 0) ? warp_totals[warp - 1] : 0u;
    return warp_off + (inc - count_desc);
}

__global__ void __launch_bounds__(256) fused_sampler_radix_topk_kernel(
    int rows,
    int vocab,
    int top_k,
    float temp,
    const float* __restrict__ logits,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows || vocab <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* __restrict__ row = logits + static_cast<size_t>(r) * static_cast<size_t>(vocab);
    const int k_cap_raw = (top_k < 64) ? top_k : 64;
    const int k_cap = (k_cap_raw < vocab) ? k_cap_raw : vocab;
    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_warp_totals[8];
    __shared__ float sh_max[8];
    __shared__ int sh_id[8];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_rem_k;

    // Pass 0: parallel global max (top-1 id & val) + top-8-bit MSB radix histogram
    sh_hist[tid] = 0u;
    if (tid == 0) {
        sh_prefix = 0u;
        sh_rem_k = static_cast<uint32_t>(k_cap);
    }
    __syncthreads();

    float local_m = -1e30f;
    int local_id = 0x7fffffff;
    for (int v = tid; v < vocab; v += 256) {
        const float lv = __ldg(row + v);
        if (lv > local_m || (lv == local_m && v < local_id)) {
            local_m = lv;
            local_id = v;
        }
        const uint32_t ord = fs_float_to_ord(lv);
        atomicAdd(&sh_hist[ord >> 24], 1u);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, local_m, off);
        const int oi = __shfl_down_sync(0xffffffffu, local_id, off);
        if (ov > local_m || (ov == local_m && oi < local_id)) {
            local_m = ov;
            local_id = oi;
        }
    }
    if (lane == 0) {
        sh_max[warp] = local_m;
        sh_id[warp] = local_id;
    }
    __syncthreads();

    if (warp == 0) {
        float gm = (lane < 8) ? sh_max[lane] : -1e30f;
        int gid = (lane < 8) ? sh_id[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, gm, off);
            const int oi = __shfl_down_sync(0xffffffffu, gid, off);
            if (ov > gm || (ov == gm && oi < gid)) {
                gm = ov;
                gid = oi;
            }
        }
        if (lane == 0) {
            sh_max[0] = gm;
            sh_id[0] = gid;
        }
    }

    // Resolve byte 3 from Pass 0 histogram
    const int bin_desc = 255 - tid;
    {
        const uint32_t cnt = sh_hist[bin_desc];
        const uint32_t excl = block_exclusive_desc_scan_256(tid, cnt, sh_warp_totals);
        const uint32_t rem = sh_rem_k;
        if (rem > 0u && excl < rem && excl + cnt >= rem) {
            sh_prefix = static_cast<uint32_t>(bin_desc) << 24;
            sh_rem_k = rem - excl;
        }
    }
    __syncthreads();

    // Passes 1..3: bits 16..23, 8..15, 0..7
#pragma unroll
    for (int shift = 16; shift >= 0; shift -= 8) {
        sh_hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = sh_prefix;
        const uint32_t hi_mask = (shift == 16) ? 0xFF000000u : ((shift == 8) ? 0xFFFF0000u : 0xFFFFFF00u);
        for (int v = tid; v < vocab; v += 256) {
            const uint32_t ord = fs_float_to_ord(__ldg(row + v));
            if ((ord & hi_mask) == prefix) {
                atomicAdd(&sh_hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        const uint32_t cnt = sh_hist[bin_desc];
        const uint32_t excl = block_exclusive_desc_scan_256(tid, cnt, sh_warp_totals);
        const uint32_t rem = sh_rem_k;
        if (rem > 0u && excl < rem && excl + cnt >= rem) {
            sh_prefix = prefix | (static_cast<uint32_t>(bin_desc) << shift);
            sh_rem_k = rem - excl;
        }
        __syncthreads();
    }

    const uint32_t cutoff_ord = sh_prefix;
    const uint32_t tie_take = sh_rem_k;
    const float top1_v = sh_max[0];
    const float cutoff_f = fs_ord_to_float(cutoff_ord);

    float local_sum = 0.0f;
    for (int v = tid; v < vocab; v += 256) {
        const float lv = __ldg(row + v);
        if (fs_float_to_ord(lv) > cutoff_ord) {
            local_sum += expf((lv - top1_v) * inv_temp);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
    }
    if (lane == 0) sh_max[warp] = local_sum;
    __syncthreads();

    if (warp == 0) {
        float gs = (lane < 8) ? sh_max[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            gs += __shfl_down_sync(0xffffffffu, gs, off);
        }
        if (lane == 0) {
            gs += static_cast<float>(tie_take) * expf((cutoff_f - top1_v) * inv_temp);
            out[static_cast<size_t>(r) * 2u + 0u] = static_cast<float>(sh_id[0]);
            out[static_cast<size_t>(r) * 2u + 1u] = 1.0f / gs;
        }
    }
}

}  // namespace

extern "C" void fused_sampler_cuda_launch(
    int rows, int vocab, int top_k, float temp, const float* logits, float* out, cudaStream_t stream
) {
    fused_sampler_radix_topk_kernel<<<rows, 256, 0, stream>>>(rows, vocab, top_k, temp, logits, out);
}
