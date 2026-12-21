#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <mutex>
#include <vector>

#include "fused_sampler_helpers.cuh"
#include "fused_sampler_workspace.cuh"
#include "fused_sampler_fallback_kernel.cuh"

namespace {

using fs::kSplits;
using fs::kMaxK;
static constexpr int kMaxRegElems = 32;

__global__ void __launch_bounds__(256) fused_sampler_single_kernel(
    int rows, int vocab, int top_k, float temp,
    const float* __restrict__ logits, float* __restrict__ out,
    char* __restrict__ ws
) {
    const int s = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (s >= kSplits || r >= rows) return;

    const fs::FsWsView W = fs::fs_ws_view(ws, rows);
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
                ords[it * 4 + c] = fs::fs_float_to_ord(lv);
            }
            n_reg += 4;
        } else {
            ords[it * 4 + 0] = 0u;
            ords[it * 4 + 1] = 0u;
            ords[it * 4 + 2] = 0u;
            ords[it * 4 + 3] = 0u;
        }
    }

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_warp_totals[8];
    __shared__ float sh_max[8];
    __shared__ int sh_id[8];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_rem_k;
    __shared__ int sh_is_last;

    const int k_cap_raw = (top_k < kMaxK) ? top_k : kMaxK;
    const int chunk_elems = (v4_end > v4_start) ? ((v4_end - v4_start) << 2) : 0;
    const int k_cap = (k_cap_raw < chunk_elems) ? k_cap_raw : chunk_elems;

    if (tid == 0) {
        sh_prefix = 0u;
        sh_rem_k = static_cast<uint32_t>(k_cap);
    }
    sh_hist[tid] = 0u;

    fs::fs_warp_top_pair(local_m, local_id);
    if (lane == 0) {
        sh_max[warp] = local_m;
        sh_id[warp] = local_id;
    }
    __syncthreads();

    if (warp == 0) {
        float gm = (lane < 8) ? sh_max[lane] : -1e30f;
        int gid = (lane < 8) ? sh_id[lane] : 0x7fffffff;
        fs::fs_warp8_top_pair(gm, gid);
        if (lane == 0) {
            W.split_max_v[r * kSplits + s] = gm;
            W.split_max_id[r * kSplits + s] = gid;
        }
    }

    float* __restrict__ dst = W.cand_val + (r * kSplits + s) * kMaxK;
    const int bin_desc = 255 - tid;
    if (k_cap == 0) {
        if (tid < kMaxK) dst[tid] = -1e30f;
    } else {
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
            const uint32_t excl = fs::block_exclusive_desc_scan_256(tid, cnt, sh_warp_totals);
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

        const uint32_t packed_off = fs::block_exclusive_scan_u32_256(tid, n_gt | (n_eq << 16), sh_warp_totals);
        uint32_t p_gt = packed_off & 0xFFFFu;
        uint32_t p_eq = packed_off >> 16;
        const int total_gt = k_cap - static_cast<int>(tie_take);
#pragma unroll
        for (int i = 0; i < kMaxRegElems; ++i) {
            if (i < n_reg) {
                const uint32_t o = ords[i];
                if (o > cutoff_ord) {
                    dst[p_gt++] = fs::fs_ord_to_float(o);
                } else if (o == cutoff_ord && p_eq < tie_take) {
                    dst[total_gt + p_eq] = fs::fs_ord_to_float(o);
                    ++p_eq;
                }
            }
        }
        if (tid == 0) {
            for (int idx = k_cap; idx < kMaxK; ++idx) dst[idx] = -1e30f;
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0) {
        const int done = atomicAdd(&W.row_done[r], 1) + 1;
        sh_is_last = (done == kSplits) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid == 0) {
        W.row_done[r] = 0;
        const int row_k = (k_cap_raw < vocab) ? k_cap_raw : vocab;
        sh_prefix = 0u;
        sh_rem_k = static_cast<uint32_t>(row_k);
    }
    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

    float gm = (tid < kSplits) ? W.split_max_v[r * kSplits + tid] : -1e30f;
    int gid = (tid < kSplits) ? W.split_max_id[r * kSplits + tid] : 0x7fffffff;
    fs::fs_warp_top_pair(gm, gid);
    if (lane == 0) {
        sh_max[warp] = gm;
        sh_id[warp] = gid;
    }
    __syncthreads();
    if (warp == 0) {
        float fm = (lane < 8) ? sh_max[lane] : -1e30f;
        int fi = (lane < 8) ? sh_id[lane] : 0x7fffffff;
        fs::fs_warp8_top_pair(fm, fi);
        if (lane == 0) {
            sh_max[0] = fm;
            sh_id[0] = fi;
        }
    }
    __syncthreads();

    const float4* __restrict__ cand4 = reinterpret_cast<const float4*>(W.cand_val + r * kSplits * kMaxK);
    const int c_nreg = (tid < 128) ? 8 : 4;
    {
        const float4 v0 = __ldg(cand4 + tid);
        ords[0] = fs::fs_float_to_ord(v0.x);
        ords[1] = fs::fs_float_to_ord(v0.y);
        ords[2] = fs::fs_float_to_ord(v0.z);
        ords[3] = fs::fs_float_to_ord(v0.w);
    }
    if (tid < 128) {
        const float4 v1 = __ldg(cand4 + 256 + tid);
        ords[4] = fs::fs_float_to_ord(v1.x);
        ords[5] = fs::fs_float_to_ord(v1.y);
        ords[6] = fs::fs_float_to_ord(v1.z);
        ords[7] = fs::fs_float_to_ord(v1.w);
    }

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t hi_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        const uint32_t prefix = sh_prefix;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < c_nreg) {
                const uint32_t o = ords[j];
                if (pass == 0 || ((o & hi_mask) == prefix)) {
                    atomicAdd(&sh_hist[(o >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        const uint32_t cnt = sh_hist[bin_desc];
        sh_hist[bin_desc] = 0u;
        const uint32_t excl = fs::block_exclusive_desc_scan_256(tid, cnt, sh_warp_totals);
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
    const float cutoff_f = fs::fs_ord_to_float(cutoff_ord);

    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < c_nreg && ords[j] > cutoff_ord) {
            local_sum += expf((fs::fs_ord_to_float(ords[j]) - top1_v) * inv_temp);
        }
    }
    float gs = fs::fs_block_sum(tid, lane, warp, local_sum, sh_max);
    if (tid == 0) {
        gs += static_cast<float>(tie_take) * expf((cutoff_f - top1_v) * inv_temp);
        out[static_cast<size_t>(r) * 2u + 0u] = static_cast<float>(sh_id[0]);
        out[static_cast<size_t>(r) * 2u + 1u] = 1.0f / gs;
    }
}

struct FsCacheSlot {
    cudaStream_t stream;
    unsigned long long bytes;
    void* base;
};

std::mutex g_fs_ws_mutex;
std::vector<FsCacheSlot> g_fs_ws_slots;

/* Backward-compatible scratch: the first launch of a (stream, geometry) pair
   stream-orders a zeroed allocation, so the completion counters start clean.
   Reuse is keyed by stream, which makes cross-stream aliasing impossible, and
   eviction frees on the owning stream, so a block never sees memory recycled
   under it. A stream that is capturing bypasses the cache entirely: a pointer
   handed into a capture never escapes into a later launch. */
char* fs_ws_acquire(cudaStream_t stream, unsigned long long bytes) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &status);
    const bool capturing = (status != cudaStreamCaptureStatusNone);
    std::lock_guard<std::mutex> lock(g_fs_ws_mutex);
    if (!capturing) {
        for (const FsCacheSlot& slot : g_fs_ws_slots) {
            if (slot.stream == stream && slot.bytes == bytes) return static_cast<char*>(slot.base);
        }
    }
    void* base = nullptr;
    if (cudaMallocAsync(&base, static_cast<size_t>(bytes), stream) != cudaSuccess) return nullptr;
    (void)cudaMemsetAsync(base, 0, static_cast<size_t>(bytes), stream);
    if (!capturing) {
        if (g_fs_ws_slots.size() >= 8) {
            const FsCacheSlot dead = g_fs_ws_slots.front();
            g_fs_ws_slots.erase(g_fs_ws_slots.begin());
            cudaFreeAsync(dead.base, dead.stream);
        }
        g_fs_ws_slots.push_back({stream, bytes, base});
    }
    return static_cast<char*>(base);
}

inline void fs_launch_with_ws(
    int rows, int vocab, int top_k, float temp,
    const float* logits, float* out, char* ws, cudaStream_t stream
) {
    if (fs::fs_single_path(rows, vocab)) {
        fused_sampler_single_kernel<<<dim3(kSplits, static_cast<unsigned>(rows)), 256, 0, stream>>>(
            rows, vocab, top_k, temp, logits, out, ws);
    } else {
        fs::fused_sampler_radix_topk_kernel<<<rows, 256, 0, stream>>>(
            rows, vocab, top_k, temp, logits, out);
    }
}

}  // namespace

extern "C" void fused_sampler_cuda_launch(
    int rows, int vocab, int top_k, float temp, const float* logits, float* out, cudaStream_t stream
) {
    char* ws = nullptr;
    const unsigned long long bytes = fs::fs_ws_bytes(rows, vocab);
    if (bytes > 0ull) {
        ws = fs_ws_acquire(stream, bytes);
        if (ws == nullptr) {
            // The pool refused scratch: run the scratch-free radix path, which
            // is exact for every shape, instead of dereferencing a null slice.
            fs::fused_sampler_radix_topk_kernel<<<rows, 256, 0, stream>>>(
                rows, vocab, top_k, temp, logits, out);
            return;
        }
    }
    fs_launch_with_ws(rows, vocab, top_k, temp, logits, out, ws, stream);
}

/* Geometry query for the caller-owned workspace: the byte count the launch
   needs (zero when the shape runs on the radix fallback) and the alignment the
   base pointer must satisfy. Evaluated before any launch or graph capture. */
extern "C" void fused_sampler_workspace_requirement(
    int rows, int vocab, unsigned long long* bytes, unsigned* alignment
) {
    if (bytes) *bytes = fs::fs_ws_bytes(rows, vocab);
    if (alignment) *alignment = fs::kWsAlign;
}

/* Explicit workspace launch: caller-owned scratch, 256-byte aligned, sized by
   fused_sampler_workspace_requirement, with the completion counters zeroed on
   first use (the kernel self-resets them afterwards). It allocates, copies and
   synchronizes nothing, so it is legal to capture into a CUDA graph and it
   never serializes two streams that each pass their own workspace.
   Returns 0 on success, 4 when capacity, the pointer or the alignment fails
   the contract, 5 for an invalid shape, 3 when the launch itself failed. */
extern "C" int fused_sampler_launch_ws(
    int rows, int vocab, int top_k, float temp, const float* logits, float* out,
    void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    if (rows < 1 || vocab < 1 || top_k < 1 || logits == nullptr || out == nullptr) return 5;
    const unsigned long long need = fs::fs_ws_bytes(rows, vocab);
    if (need > 0ull) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ws);
        if (ws_bytes < need || addr == 0u || (addr & (static_cast<uintptr_t>(fs::kWsAlign) - 1u)) != 0u) {
            return 4;
        }
    }
    (void)cudaGetLastError();
    fs_launch_with_ws(rows, vocab, top_k, temp, logits, out, static_cast<char*>(ws), stream);
    const cudaError_t lerr = cudaGetLastError();
    return (lerr == cudaSuccess) ? 0 : 3;
}
