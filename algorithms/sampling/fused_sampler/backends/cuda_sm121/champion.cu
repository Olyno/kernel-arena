// SM121 Challenger (`fused_sampler_split_reg`) for sampling/fused_sampler:
// Single-DRAM-scan split-vocab Top-K + softmax across all SMs.
// Stage 1 splits vocab across S=48 coalesced float4 CTAs (384 CTAs for rows=8)
// keeping <=16 floats/thread in unrolled registers -> 0-spill 4-pass in-register
// MSB radix select -> Stage 2 reduces S*top_k candidates completely in SMEM/L2.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int kMaxRows = 64;
static constexpr int kSplits = 24;
static constexpr int kMaxK = 64;
static constexpr int kMaxRegElems = 32;  // 8 float4s * 4 -> supports vocab up to 24*256*32 = 196,608

__device__ float g_cand_val[kMaxRows * kSplits * kMaxK];
__device__ float g_split_max_v[kMaxRows * kSplits];
__device__ int g_split_max_id[kMaxRows * kSplits];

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

__device__ __forceinline__ uint32_t block_exclusive_scan_u32_256(
    int tid, uint32_t val, uint32_t (&warp_totals)[8]
) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t inc = val;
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
    return warp_off + (inc - val);
}

__global__ void __launch_bounds__(256) fused_sampler_stage1_kernel(
    int rows, int vocab, int top_k,
    const float* __restrict__ logits
) {
    const int s = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (s >= kSplits || r >= rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int total_v4 = vocab >> 2;
    const int v4_per = (total_v4 + kSplits - 1) / kSplits;
    const int v4_start = s * v4_per;
    const int v4_end_raw = v4_start + v4_per;
    const int v4_end = (v4_end_raw < total_v4) ? v4_end_raw : total_v4;

    const float4* __restrict__ row4 = reinterpret_cast<const float4*>(
        logits + static_cast<size_t>(r) * static_cast<size_t>(vocab));

    uint32_t ords[kMaxRegElems];
    int n_reg = 0;

    float local_m = -1e30f;
    int local_id = 0x7fffffff;

    // Coalesced float4 load into unrolled register slots (1 DRAM read total)
    const int stride4 = (v4_end > v4_start) ? ((v4_end - v4_start + 255) / 256) : 0;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx4 = v4_start + it * 256 + tid;
        if (idx4 < v4_end) {
            const float4 v4 = __ldg(row4 + idx4);
            const int base_v = idx4 << 2;
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float lv = vals[c];
                const int vid = base_v + c;
                if (lv > local_m || (lv == local_m && vid < local_id)) {
                    local_m = lv;
                    local_id = vid;
                }
                ords[it * 4 + c] = fs_float_to_ord(lv);
            }
            n_reg += 4;
        } else {
            ords[it * 4 + 0] = 0u;
            ords[it * 4 + 1] = 0u;
            ords[it * 4 + 2] = 0u;
            ords[it * 4 + 3] = 0u;
        }
    }
    (void)stride4;

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_warp_totals[8];
    __shared__ float sh_max[8];
    __shared__ int sh_id[8];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_rem_k;

    const int k_cap_raw = (top_k < kMaxK) ? top_k : kMaxK;
    const int chunk_elems = (v4_end > v4_start) ? ((v4_end - v4_start) << 2) : 0;
    const int k_cap = (k_cap_raw < chunk_elems) ? k_cap_raw : chunk_elems;

    if (tid == 0) {
        sh_prefix = 0u;
        sh_rem_k = static_cast<uint32_t>(k_cap);
    }
    sh_hist[tid] = 0u;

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
            g_split_max_v[r * kSplits + s] = gm;
            g_split_max_id[r * kSplits + s] = gid;
        }
    }

    float* __restrict__ dst = g_cand_val + (r * kSplits + s) * kMaxK;
    if (k_cap == 0) {
        if (tid < kMaxK) dst[tid] = -1e30f;
        return;
    }

    // 4-pass in-register 8-bit MSB radix select (0 extra DRAM reads)
    const int bin_desc = 255 - tid;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t hi_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        const uint32_t prefix = sh_prefix;
#pragma unroll
        for (int i = 0; i < kMaxRegElems; ++i) {
            if (i < n_reg) {
                const uint32_t o = ords[i];
                if (pass == 0 || ((o & hi_mask) == prefix)) {
                    atomicAdd(&sh_hist[(o >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        const uint32_t cnt = sh_hist[bin_desc];
        sh_hist[bin_desc] = 0u;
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

    uint32_t n_gt = 0u, n_eq = 0u;
#pragma unroll
    for (int i = 0; i < kMaxRegElems; ++i) {
        if (i < n_reg) {
            const uint32_t o = ords[i];
            if (o > cutoff_ord) ++n_gt;
            else if (o == cutoff_ord) ++n_eq;
        }
    }

    const uint32_t packed_off = block_exclusive_scan_u32_256(tid, n_gt | (n_eq << 16), sh_warp_totals);
    uint32_t p_gt = packed_off & 0xFFFFu;
    uint32_t p_eq = packed_off >> 16;
    const int total_gt = k_cap - static_cast<int>(tie_take);
#pragma unroll
    for (int i = 0; i < kMaxRegElems; ++i) {
        if (i < n_reg) {
            const uint32_t o = ords[i];
            if (o > cutoff_ord) {
                dst[p_gt++] = fs_ord_to_float(o);
            } else if (o == cutoff_ord && p_eq < tie_take) {
                dst[total_gt + p_eq] = fs_ord_to_float(o);
                ++p_eq;
            }
        }
    }
    if (tid == 0) {
        for (int idx = k_cap; idx < kMaxK; ++idx) {
            dst[idx] = -1e30f;
        }
    }
}

__global__ void __launch_bounds__(256) fused_sampler_stage2_kernel(
    int rows, int vocab, int top_k, float temp, float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k_cap_raw = (top_k < kMaxK) ? top_k : kMaxK;
    const int k_cap = (k_cap_raw < vocab) ? k_cap_raw : vocab;
    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_warp_totals[8];
    __shared__ float sh_max[8];
    __shared__ int sh_id[8];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_rem_k;

    if (tid == 0) {
        sh_prefix = 0u;
        sh_rem_k = static_cast<uint32_t>(k_cap);
    }
    sh_hist[tid] = 0u;

    // Reduce exact global top-1 across S splits
    float gm = (tid < kSplits) ? g_split_max_v[r * kSplits + tid] : -1e30f;
    int gid = (tid < kSplits) ? g_split_max_id[r * kSplits + tid] : 0x7fffffff;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, gm, off);
        const int oi = __shfl_down_sync(0xffffffffu, gid, off);
        if (ov > gm || (ov == gm && oi < gid)) {
            gm = ov;
            gid = oi;
        }
    }
    if (lane == 0) {
        sh_max[warp] = gm;
        sh_id[warp] = gid;
    }
    __syncthreads();
    if (warp == 0) {
        float fm = (lane < 8) ? sh_max[lane] : -1e30f;
        int fi = (lane < 8) ? sh_id[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, fm, off);
            const int oi = __shfl_down_sync(0xffffffffu, fi, off);
            if (ov > fm || (ov == fm && oi < fi)) {
                fm = ov;
                fi = oi;
            }
        }
        if (lane == 0) {
            sh_max[0] = fm;
            sh_id[0] = fi;
        }
    }
    __syncthreads();

    // Load S * kMaxK = 1536 candidates (384 float4s across 256 threads) into registers
    const float4* __restrict__ cand4 = reinterpret_cast<const float4*>(g_cand_val + r * kSplits * kMaxK);
    uint32_t c_ords[8];
    const int c_nreg = (tid < 128) ? 8 : 4;
    {
        const float4 v0 = __ldg(cand4 + tid);
        c_ords[0] = fs_float_to_ord(v0.x);
        c_ords[1] = fs_float_to_ord(v0.y);
        c_ords[2] = fs_float_to_ord(v0.z);
        c_ords[3] = fs_float_to_ord(v0.w);
    }
    if (tid < 128) {
        const float4 v1 = __ldg(cand4 + 256 + tid);
        c_ords[4] = fs_float_to_ord(v1.x);
        c_ords[5] = fs_float_to_ord(v1.y);
        c_ords[6] = fs_float_to_ord(v1.z);
        c_ords[7] = fs_float_to_ord(v1.w);
    } else {
        c_ords[4] = c_ords[5] = c_ords[6] = c_ords[7] = 0u;
    }

    const int bin_desc = 255 - tid;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t hi_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        const uint32_t prefix = sh_prefix;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < c_nreg) {
                const uint32_t o = c_ords[j];
                if (pass == 0 || ((o & hi_mask) == prefix)) {
                    atomicAdd(&sh_hist[(o >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        const uint32_t cnt = sh_hist[bin_desc];
        sh_hist[bin_desc] = 0u;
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
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < c_nreg && c_ords[j] > cutoff_ord) {
            local_sum += expf((fs_ord_to_float(c_ords[j]) - top1_v) * inv_temp);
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
    sh_hist[tid] = 0u;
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
    if (rows <= kMaxRows && (vocab & 3) == 0 && vocab >= 256 && vocab <= 196608) {
        fused_sampler_stage1_kernel<<<dim3(kSplits, rows), 256, 0, stream>>>(rows, vocab, top_k, logits);
        fused_sampler_stage2_kernel<<<rows, 256, 0, stream>>>(rows, vocab, top_k, temp, out);
    } else {
        fused_sampler_radix_topk_kernel<<<rows, 256, 0, stream>>>(rows, vocab, top_k, temp, logits, out);
    }
}
