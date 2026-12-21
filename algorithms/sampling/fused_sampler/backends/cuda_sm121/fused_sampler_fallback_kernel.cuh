/* Radix-select fallback: one block per row, no workspace, arbitrary vocabulary.
   Shapes the single-pass kernel cannot serve (row or vocabulary outside the
   fused contract) run here; it re-reads the row a bounded number of passes and
   needs no scratch, which is why its workspace requirement is zero bytes.
*/
#ifndef FUSED_SAMPLER_FALLBACK_KERNEL_CUH
#define FUSED_SAMPLER_FALLBACK_KERNEL_CUH

#include "fused_sampler_helpers.cuh"

namespace fs {

__global__ void __launch_bounds__(256) fused_sampler_radix_topk_kernel(
    int rows, int vocab, int top_k, float temp,
    const float* __restrict__ logits, float* __restrict__ out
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
        atomicAdd(&sh_hist[fs_float_to_ord(lv) >> 24], 1u);
    }

    fs_warp_top_pair(local_m, local_id);
    if (lane == 0) {
        sh_max[warp] = local_m;
        sh_id[warp] = local_id;
    }
    __syncthreads();

    if (warp == 0) {
        float gm = (lane < 8) ? sh_max[lane] : -1e30f;
        int gid = (lane < 8) ? sh_id[lane] : 0x7fffffff;
        fs_warp8_top_pair(gm, gid);
        if (lane == 0) {
            sh_max[0] = gm;
            sh_id[0] = gid;
        }
    }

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
    float gs = fs_block_sum(tid, lane, warp, local_sum, sh_max);
    if (tid == 0) {
        gs += static_cast<float>(tie_take) * expf((cutoff_f - top1_v) * inv_temp);
        out[static_cast<size_t>(r) * 2u + 0u] = static_cast<float>(sh_id[0]);
        out[static_cast<size_t>(r) * 2u + 1u] = 1.0f / gs;
    }
}

}  // namespace fs

#endif  // FUSED_SAMPLER_FALLBACK_KERNEL_CUH
