// SM121 Challenger (`radix_cutoff`) for sampling/fused_sampler:
// Extends the 24-split single-pass radix selector with lossless early termination: after each
// histogram scan, counts all elements above and inside the threshold bucket across processed
// prefixes. Whenever the complete possible winner set fits in the 64 candidate slots, the split
// stops refining immediately and emits all candidates in original (tid, i) order. Before the
// exact merge summation, any early-exited split restores the exact [> split_kth] then
// [== split_kth] slot layout in 1 warp, matching the frozen SM121 champion bitwise.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <mutex>
#include <vector>

#include "radix_cutoff_common.cuh"

namespace {

using rc::kMaxK;
using rc::kMaxRegElems;
using rc::kSplits;

__global__ void __launch_bounds__(256, 4) fused_sampler_radix_cutoff_kernel(
    int rows, int vocab, int top_k, float temp,
    const float* __restrict__ logits, float* __restrict__ out,
    char* __restrict__ ws, int* __restrict__ out_passes
) {
    const int s = static_cast<int>(blockIdx.x), r = static_cast<int>(blockIdx.y);
    if (s >= kSplits || r >= rows) return;

    const rc::WsView W = rc::ws_view(ws, rows);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int total_v4 = vocab >> 2, v4_per = (total_v4 + kSplits - 1) / kSplits;
    const int v4_start = s * v4_per;
    const int v4_end = ((v4_start + v4_per) < total_v4) ? (v4_start + v4_per) : total_v4;
    const float4* __restrict__ row4 = reinterpret_cast<const float4*>(
        logits + static_cast<size_t>(r) * static_cast<size_t>(vocab));

    uint32_t ords[kMaxRegElems];
    int n_reg = 0;
    float local_m = -1e30f; int local_id = 0x7fffffff;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx4 = v4_start + it * 256 + tid;
        if (idx4 < v4_end) {
            const float4 v4 = __ldg(row4 + idx4);
            const int base_v = idx4 << 2;
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float lv = vals[c]; const int vid = base_v + c;
                if (lv > local_m || (lv == local_m && vid < local_id)) { local_m = lv; local_id = vid; }
                ords[it * 4 + c] = rc::float_to_ord(lv);
            }
            n_reg += 4;
        } else {
            ords[it * 4 + 0] = 0u; ords[it * 4 + 1] = 0u; ords[it * 4 + 2] = 0u; ords[it * 4 + 3] = 0u;
        }
    }

    __shared__ uint32_t sh_hist[256], sh_wt[8], sh_prefix, sh_rem_k;
    __shared__ float sh_max[8];
    __shared__ int sh_id[8], sh_is_last, sh_early, sh_cand_cnt, sh_passes;

    const int k_cap_raw = (top_k < kMaxK) ? top_k : kMaxK;
    const int chunk_elems = (v4_end > v4_start) ? ((v4_end - v4_start) << 2) : 0;
    const int k_cap = (k_cap_raw < chunk_elems) ? k_cap_raw : chunk_elems;

    if (tid == 0) { sh_prefix = 0u; sh_rem_k = static_cast<uint32_t>(k_cap); sh_early = 0; sh_cand_cnt = 0; sh_passes = 0; }
    sh_hist[tid] = 0u;

    rc::warp_top_pair(local_m, local_id);
    if (lane == 0) { sh_max[warp] = local_m; sh_id[warp] = local_id; }
    __syncthreads();
    if (warp == 0) {
        float gm = (lane < 8) ? sh_max[lane] : -1e30f;
        int gid = (lane < 8) ? sh_id[lane] : 0x7fffffff;
        rc::warp8_top_pair(gm, gid);
        if (lane == 0) { W.split_max_v[r * kSplits + s] = gm; W.split_max_id[r * kSplits + s] = gid; }
    }

    float* __restrict__ dst = W.cand_val + (r * kSplits + s) * kMaxK;
    const int bin_desc = 255 - tid;
    if (k_cap == 0) {
        if (tid < kMaxK) dst[tid] = -1e30f;
        if (tid == 0) W.split_early_cnt[r * kSplits + s] = 0;
    } else {
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t hi_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
            const uint32_t prefix = sh_prefix;
#pragma unroll
            for (int i = 0; i < kMaxRegElems; ++i) {
                if (i < n_reg) {
                    const uint32_t o = ords[i];
                    if (pass == 0 || ((o & hi_mask) == prefix)) atomicAdd(&sh_hist[(o >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();

            const uint32_t cnt = sh_hist[bin_desc];
            sh_hist[bin_desc] = 0u;
            const uint32_t excl = rc::block_excl_scan_256(tid, cnt, sh_wt);
            const uint32_t rem = sh_rem_k;
            if (rem > 0u && excl < rem && excl + cnt >= rem) {
                const uint32_t next_prefix = prefix | (static_cast<uint32_t>(bin_desc) << shift);
                sh_prefix = next_prefix;
                sh_rem_k = rem - excl;
                sh_passes = pass + 1;
                const uint32_t total_cands = (static_cast<uint32_t>(k_cap) - rem) + excl + cnt;
                if (pass < 3 && total_cands <= static_cast<uint32_t>(kMaxK)) {
                    sh_early = 1;
                    sh_cand_cnt = static_cast<int>(total_cands);
                }
            }
            __syncthreads();
            if (sh_early) break;
        }

        if (sh_early) {
            const uint32_t lo_cutoff = sh_prefix;
            const int cand_cnt = sh_cand_cnt;
            uint32_t n_cand = 0u;
#pragma unroll
            for (int i = 0; i < kMaxRegElems; ++i) {
                if (i < n_reg && ords[i] >= lo_cutoff) ++n_cand;
            }
            uint32_t p = rc::block_excl_scan_256(tid, n_cand, sh_wt);
#pragma unroll
            for (int i = 0; i < kMaxRegElems; ++i) {
                if (i < n_reg && ords[i] >= lo_cutoff) dst[p++] = rc::ord_to_float(ords[i]);
            }
            if (tid == 0) {
                for (int idx = cand_cnt; idx < kMaxK; ++idx) dst[idx] = -1e30f;
                W.split_early_cnt[r * kSplits + s] = cand_cnt;
            }
        } else {
            const uint32_t cutoff_ord = sh_prefix, tie_take = sh_rem_k;
            uint32_t n_gt = 0u, n_eq = 0u;
#pragma unroll
            for (int i = 0; i < kMaxRegElems; ++i) {
                if (i < n_reg) {
                    const uint32_t o = ords[i];
                    if (o > cutoff_ord) ++n_gt;
                    else if (o == cutoff_ord) ++n_eq;
                }
            }
            const uint32_t packed = rc::block_excl_scan_256(tid, n_gt | (n_eq << 16), sh_wt);
            uint32_t p_gt = packed & 0xFFFFu, p_eq = packed >> 16;
            const int total_gt = k_cap - static_cast<int>(tie_take);
#pragma unroll
            for (int i = 0; i < kMaxRegElems; ++i) {
                if (i < n_reg) {
                    const uint32_t o = ords[i];
                    if (o > cutoff_ord) dst[p_gt++] = rc::ord_to_float(o);
                    else if (o == cutoff_ord && p_eq < tie_take) { dst[total_gt + p_eq] = rc::ord_to_float(o); ++p_eq; }
                }
            }
            if (tid == 0) {
                for (int idx = k_cap; idx < kMaxK; ++idx) dst[idx] = -1e30f;
                W.split_early_cnt[r * kSplits + s] = 0;
            }
        }
    }
    if (tid == 0 && out_passes != nullptr) out_passes[r * kSplits + s] = sh_passes;

    __syncthreads();
    __threadfence();
    if (tid == 0) sh_is_last = (atomicAdd(&W.row_done[r], 1) + 1 == kSplits) ? 1 : 0;
    __syncthreads();
    if (!sh_is_last) return;

    // Restore exact champion [> split_kth] then [== split_kth] order for any early-exited split.
    for (int ms = warp; ms < kSplits; ms += 8) {
        const int ec = W.split_early_cnt[r * kSplits + ms];
        if (ec > 0) {
            const int s_v4_s = ms * v4_per;
            const int s_v4_e = ((s_v4_s + v4_per) < total_v4) ? (s_v4_s + v4_per) : total_v4;
            const int s_elems = (s_v4_e > s_v4_s) ? ((s_v4_e - s_v4_s) << 2) : 0;
            const int s_kcap = (k_cap_raw < s_elems) ? k_cap_raw : s_elems;
            rc::restore_split_order_64(lane, ec, s_kcap, W.cand_val + (r * kSplits + ms) * kMaxK);
        }
    }
    __syncthreads();

    if (tid == 0) {
        W.row_done[r] = 0;
        const int row_k = (k_cap_raw < vocab) ? k_cap_raw : vocab;
        sh_prefix = 0u; sh_rem_k = static_cast<uint32_t>(row_k);
    }
    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

    float gm = (tid < kSplits) ? W.split_max_v[r * kSplits + tid] : -1e30f;
    int gid = (tid < kSplits) ? W.split_max_id[r * kSplits + tid] : 0x7fffffff;
    rc::warp_top_pair(gm, gid);
    if (lane == 0) { sh_max[warp] = gm; sh_id[warp] = gid; }
    __syncthreads();
    if (warp == 0) {
        float fm = (lane < 8) ? sh_max[lane] : -1e30f;
        int fi = (lane < 8) ? sh_id[lane] : 0x7fffffff;
        rc::warp8_top_pair(fm, fi);
        if (lane == 0) { sh_max[0] = fm; sh_id[0] = fi; }
    }
    __syncthreads();

    const float4* __restrict__ cand4 = reinterpret_cast<const float4*>(W.cand_val + r * kSplits * kMaxK);
    const int c_nreg = (tid < 128) ? 8 : 4;
    {
        const float4 v0 = __ldg(cand4 + tid);
        ords[0] = rc::float_to_ord(v0.x); ords[1] = rc::float_to_ord(v0.y);
        ords[2] = rc::float_to_ord(v0.z); ords[3] = rc::float_to_ord(v0.w);
    }
    if (tid < 128) {
        const float4 v1 = __ldg(cand4 + 256 + tid);
        ords[4] = rc::float_to_ord(v1.x); ords[5] = rc::float_to_ord(v1.y);
        ords[6] = rc::float_to_ord(v1.z); ords[7] = rc::float_to_ord(v1.w);
    }

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t hi_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        const uint32_t prefix = sh_prefix;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < c_nreg && (pass == 0 || ((ords[j] & hi_mask) == prefix))) {
                atomicAdd(&sh_hist[(ords[j] >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        const uint32_t cnt = sh_hist[bin_desc];
        sh_hist[bin_desc] = 0u;
        const uint32_t excl = rc::block_excl_scan_256(tid, cnt, sh_wt);
        const uint32_t rem = sh_rem_k;
        if (rem > 0u && excl < rem && excl + cnt >= rem) {
            sh_prefix = prefix | (static_cast<uint32_t>(bin_desc) << shift);
            sh_rem_k = rem - excl;
        }
        __syncthreads();
    }

    const uint32_t cutoff_ord = sh_prefix, tie_take = sh_rem_k;
    const float top1_v = sh_max[0], cutoff_f = rc::ord_to_float(cutoff_ord);
    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < c_nreg && ords[j] > cutoff_ord) local_sum += expf((rc::ord_to_float(ords[j]) - top1_v) * inv_temp);
    }
    float gs = rc::block_sum(lane, warp, local_sum, sh_max);
    if (tid == 0) {
        gs += static_cast<float>(tie_take) * expf((cutoff_f - top1_v) * inv_temp);
        out[static_cast<size_t>(r) * 2u + 0u] = static_cast<float>(sh_id[0]);
        out[static_cast<size_t>(r) * 2u + 1u] = 1.0f / gs;
    }
}

struct RcCacheSlot { cudaStream_t stream; unsigned long long bytes; void* base; };
std::mutex g_rc_ws_mutex;
std::vector<RcCacheSlot> g_rc_ws_slots;

char* rc_ws_acquire(cudaStream_t stream, unsigned long long bytes) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &status);
    const bool capturing = (status != cudaStreamCaptureStatusNone);
    std::lock_guard<std::mutex> lock(g_rc_ws_mutex);
    if (!capturing) {
        for (const RcCacheSlot& slot : g_rc_ws_slots) {
            if (slot.stream == stream && slot.bytes == bytes) return static_cast<char*>(slot.base);
        }
    }
    void* base = nullptr;
    if (cudaMallocAsync(&base, static_cast<size_t>(bytes), stream) != cudaSuccess) return nullptr;
    (void)cudaMemsetAsync(base, 0, static_cast<size_t>(bytes), stream);
    if (!capturing) {
        if (g_rc_ws_slots.size() >= 8) {
            const RcCacheSlot dead = g_rc_ws_slots.front();
            g_rc_ws_slots.erase(g_rc_ws_slots.begin());
            cudaFreeAsync(dead.base, dead.stream);
        }
        g_rc_ws_slots.push_back({stream, bytes, base});
    }
    return static_cast<char*>(base);
}

inline void rc_launch(int rows, int vocab, int top_k, float temp,
                      const float* logits, float* out, char* ws, int* out_passes, cudaStream_t stream) {
    if (rc::single_path(rows, vocab)) {
        fused_sampler_radix_cutoff_kernel<<<dim3(kSplits, static_cast<unsigned>(rows)), 256, 0, stream>>>(
            rows, vocab, top_k, temp, logits, out, ws, out_passes);
    } else {
        rc::radix_fallback_kernel<<<rows, 256, 0, stream>>>(rows, vocab, top_k, temp, logits, out);
    }
}

}  // namespace

extern "C" void fused_sampler_cuda_launch(
    int rows, int vocab, int top_k, float temp, const float* logits, float* out, cudaStream_t stream
) {
    char* ws = nullptr;
    const unsigned long long bytes = rc::ws_bytes(rows, vocab);
    if (bytes > 0ull) {
        ws = rc_ws_acquire(stream, bytes);
        if (ws == nullptr) {
            rc::radix_fallback_kernel<<<rows, 256, 0, stream>>>(rows, vocab, top_k, temp, logits, out);
            return;
        }
    }
    rc_launch(rows, vocab, top_k, temp, logits, out, ws, nullptr, stream);
}

extern "C" void fused_sampler_radix_cutoff_stats(
    int rows, int vocab, int top_k, float temp, const float* logits, float* out,
    int* out_passes, cudaStream_t stream
) {
    char* ws = nullptr;
    const unsigned long long bytes = rc::ws_bytes(rows, vocab);
    if (bytes > 0ull) ws = rc_ws_acquire(stream, bytes);
    rc_launch(rows, vocab, top_k, temp, logits, out, ws, out_passes, stream);
}

extern "C" void fused_sampler_workspace_requirement(
    int rows, int vocab, unsigned long long* bytes, unsigned* alignment
) {
    if (bytes) *bytes = rc::ws_bytes(rows, vocab);
    if (alignment) *alignment = rc::kWsAlign;
}

extern "C" int fused_sampler_launch_ws(
    int rows, int vocab, int top_k, float temp, const float* logits, float* out,
    void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    if (rows < 1 || vocab < 1 || top_k < 1 || logits == nullptr || out == nullptr) return 5;
    const unsigned long long need = rc::ws_bytes(rows, vocab);
    if (need > 0ull) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ws);
        if (ws_bytes < need || addr == 0u || (addr & (static_cast<uintptr_t>(rc::kWsAlign) - 1u)) != 0u) return 4;
    }
    (void)cudaGetLastError();
    rc_launch(rows, vocab, top_k, temp, logits, out, static_cast<char*>(ws), nullptr, stream);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}
