// Exact certificate-pruned SM121 challenger for sampling/vhead_bitplane.
// Precomputed conservative interval bounds over unchanged FP32 weights prune only rows
// strictly proven below an exact lower bound (ub_v < tau_lo). Every surviving row is
// recomputed using the original unfused binary32 sequential reduction (__fadd_rn/__fmul_rn)
// and deterministic lowest-index tie-breaking (including -0.0f vs +0.0f and NaN handling).
#include <cuda_runtime.h>
#include <stdint.h>

#include "vhead_certificate.h"

namespace {

static constexpr int kVhcThreads = 128;
static constexpr int kVhcMaxBlocksV = 192;
static constexpr unsigned long long kVhcScratchAlign = 256ull;

static constexpr int kVhcRcMemory = 3;
static constexpr int kVhcRcUnsatisfied = 4;
static constexpr int kVhcRcInvalid = 5;

struct VhcCand {
    float val;
    int id;
    int valid;
    int pad;
};

struct VhcSeedState {
    double x_norm_ub;
    double x_abs_sum_ub;
    double seed_ub;
    float tau_lo;
    int seed_id;
    int fail_closed;
    int pad;
};

static inline unsigned long long vhc_align_u64(const unsigned long long val) {
    return (val + (kVhcScratchAlign - 1ull)) & ~(kVhcScratchAlign - 1ull);
}

static inline int vhc_grid_v(const int vocab) {
    const int raw = (vocab + kVhcThreads - 1) / kVhcThreads;
    if (raw < 1) return 1;

    return (raw < kVhcMaxBlocksV) ? raw : kVhcMaxBlocksV;
}

static inline unsigned long long vhc_scratch_bytes_for(const int rows, const int vocab) {
    const int gv = vhc_grid_v(vocab);
    const unsigned long long ub_bytes = vhc_align_u64((unsigned long long)vocab * sizeof(double));
    const unsigned long long flag_bytes = vhc_align_u64((unsigned long long)vocab * sizeof(uint8_t));
    const unsigned long long seed_bytes = vhc_align_u64(sizeof(VhcSeedState));
    const unsigned long long cand_bytes = vhc_align_u64((unsigned long long)gv * sizeof(VhcCand));
    const unsigned long long stats_bytes = vhc_align_u64(sizeof(unsigned long long) * 2ull);
    (void)rows;
    return ub_bytes + flag_bytes + seed_bytes + cand_bytes + stats_bytes;
}

__device__ __forceinline__ int vhc_cand_better(const VhcCand lhs, const VhcCand rhs) {
    if (!rhs.valid) return lhs.valid;
    if (!lhs.valid) return 0;
    if (lhs.val > rhs.val) return 1;

    return (lhs.val == rhs.val && lhs.id < rhs.id) ? 1 : 0;
}

__global__ void vhc_full_row_kernel(
    const int vocab,
    const int dim,
    const float* __restrict__ xr,
    const float* __restrict__ lm_head_w,
    VhcCand* __restrict__ blk_out
) {
    const int tid = (int)threadIdx.x;
    const int bid = (int)blockIdx.x;
    const int stride = (int)gridDim.x * kVhcThreads;

    VhcCand best = {-1e30f, 0x7fffffff, 0, 0};
    for (int v = bid * kVhcThreads + tid; v < vocab; v += stride) {
        const float dot = vhc_exact_dot_f32_seq(xr, lm_head_w + (size_t)v * (size_t)dim, dim);
        const VhcCand cand = {dot, v, 1, 0};
        if (vhc_cand_better(cand, best)) best = cand;
    }

    __shared__ VhcCand sh_cand[kVhcThreads];
    sh_cand[tid] = best;
    __syncthreads();

    for (int off = kVhcThreads >> 1; off > 0; off >>= 1) {
        if (tid < off && vhc_cand_better(sh_cand[tid + off], sh_cand[tid])) {
            sh_cand[tid] = sh_cand[tid + off];
        }

        __syncthreads();
    }

    if (tid == 0) blk_out[bid] = sh_cand[0];
}

__global__ void vhc_finalize_exact_kernel(
    const int grid_v,
    const int vocab,
    const int dim,
    const float* __restrict__ xr,
    const float* __restrict__ lm_head_w,
    const VhcCand* __restrict__ blk_out,
    float* __restrict__ out_pair
) {
    if (threadIdx.x != 0) return;

    const float dot0 = vhc_exact_dot_f32_seq(xr, lm_head_w, dim);
    if (!vhc_is_finite_f32(dot0) && !(dot0 == dot0)) {
        out_pair[0] = 0.0f;
        out_pair[1] = dot0;
        return;
    }

    VhcCand best = {dot0, 0, 1, 0};
    for (int i = 0; i < grid_v && i < vocab; ++i) {
        if (vhc_cand_better(blk_out[i], best)) best = blk_out[i];
    }

    out_pair[0] = (float)best.id;
    out_pair[1] = best.val;
}

__global__ void vhc_prepare_query_kernel(
    const int dim,
    const float* __restrict__ xr,
    VhcSeedState* __restrict__ seed_state
) {
    if (threadIdx.x != 0) return;

    double x_norm_ub = 0.0;
    double x_abs_sum_ub = 0.0;
    const int rc = vhc_query_norms(xr, dim, &x_norm_ub, &x_abs_sum_ub);
    seed_state->x_norm_ub = x_norm_ub;
    seed_state->x_abs_sum_ub = x_abs_sum_ub;
    seed_state->seed_ub = -INFINITY;
    seed_state->tau_lo = 0.0f;
    seed_state->seed_id = 0;
    seed_state->fail_closed = (rc == VHC_OK) ? 0 : rc;
}

__global__ void __launch_bounds__(kVhcThreads) vhc_cert_bounds_kernel(
    const int vocab, const int dim, const float* __restrict__ xr,
    const VhcRowMeta* __restrict__ meta, const float* __restrict__ scales, const uint8_t* __restrict__ q_data,
    const VhcSeedState* __restrict__ seed_state, double* __restrict__ ub_out, uint8_t* __restrict__ bad_out
) {
    if (seed_state->fail_closed != 0) return;

    const int idx = (int)blockIdx.x * kVhcThreads + (int)threadIdx.x;
    const uint32_t nb = vhc_num_blocks(dim);
    const uint32_t pdim = vhc_packed_dim(dim);
    const double gamma32_ub = vhc_gamma_f32_ub(dim);
    const double gamma64_ub = vhc_gamma_f64_ub(dim);
    const double x_norm_ub = seed_state->x_norm_ub;
    const double x_abs_sum_ub = seed_state->x_abs_sum_ub;

    for (int v = idx; v < vocab; v += (int)gridDim.x * kVhcThreads) {
        double lo_v = 0.0;
        double ub_v = 0.0;
        const int rc = vhc_row_bounds(
            xr, dim, x_norm_ub, x_abs_sum_ub, gamma32_ub, gamma64_ub,
            &meta[v], scales + (size_t)v * (size_t)nb, q_data + (size_t)v * (size_t)pdim,
            &lo_v, &ub_v
        );
        ub_out[v] = (rc == VHC_OK) ? ub_v : INFINITY;
        bad_out[v] = (rc == VHC_OK) ? 0u : (uint8_t)rc;
    }
}

__global__ void vhc_select_seed_kernel(
    const int vocab, const int dim, const float* __restrict__ xr, const float* __restrict__ lm_head_w,
    const double* __restrict__ ub_in, const uint8_t* __restrict__ bad_in, VhcSeedState* __restrict__ seed_state
) {
    if (threadIdx.x != 0 || seed_state->fail_closed != 0) return;

    int best_id = 0;
    double best_ub = -INFINITY;
    for (int v = 0; v < vocab; ++v) {
        if (bad_in[v] != 0u) {
            seed_state->fail_closed = (int)bad_in[v];
            return;
        }

        if (v == 0 || ub_in[v] > best_ub) {
            best_ub = ub_in[v];
            best_id = v;
        }
    }

    const float tau_lo = vhc_exact_dot_f32_seq(xr, lm_head_w + (size_t)best_id * (size_t)dim, dim);
    if (!vhc_is_finite_f32(tau_lo)) {
        seed_state->fail_closed = VHC_ERR_NONFINITE;
        return;
    }

    seed_state->seed_id = best_id;
    seed_state->seed_ub = best_ub;
    seed_state->tau_lo = tau_lo;
}

__global__ void __launch_bounds__(kVhcThreads) vhc_recompute_survivors_kernel(
    const int vocab, const int dim, const float* __restrict__ xr, const float* __restrict__ lm_head_w,
    const double* __restrict__ ub_in, const uint8_t* __restrict__ bad_in,
    const VhcSeedState* __restrict__ seed_state, VhcCand* __restrict__ blk_out, unsigned long long* __restrict__ counters
) {
    const int tid = (int)threadIdx.x;
    const int bid = (int)blockIdx.x;
    const int stride = (int)gridDim.x * kVhcThreads;
    const int fail_closed = seed_state->fail_closed;
    const int seed_id = seed_state->seed_id;
    const float tau_lo = seed_state->tau_lo;
    const double tau_lo_d = (double)tau_lo;

    VhcCand best = {-1e30f, 0x7fffffff, 0, 0};
    unsigned long long local_surv = 0ull;
    unsigned long long local_pruned = 0ull;
    for (int v = bid * kVhcThreads + tid; v < vocab; v += stride) {
        if (
            fail_closed == 0
            && v != seed_id
            && bad_in[v] == 0u
            && vhc_is_finite_f64(ub_in[v])
            && ub_in[v] < tau_lo_d
        ) {
            local_pruned += 1ull;
            continue;
        }

        local_surv += 1ull;
        const float dot = (fail_closed == 0 && v == seed_id)
            ? tau_lo
            : vhc_exact_dot_f32_seq(xr, lm_head_w + (size_t)v * (size_t)dim, dim);
        const VhcCand cand = {dot, v, 1, 0};
        if (vhc_cand_better(cand, best)) best = cand;
    }

    __shared__ VhcCand sh_cand[kVhcThreads];
    sh_cand[tid] = best;
    __syncthreads();

    for (int off = kVhcThreads >> 1; off > 0; off >>= 1) {
        if (tid < off && vhc_cand_better(sh_cand[tid + off], sh_cand[tid])) {
            sh_cand[tid] = sh_cand[tid + off];
        }

        __syncthreads();
    }

    if (tid == 0) blk_out[bid] = sh_cand[0];
    if (local_surv > 0ull) atomicAdd(&counters[0], local_surv);
    if (local_pruned > 0ull) atomicAdd(&counters[1], local_pruned);
}

int vhc_launch_core(
    const int rows, const int vocab, const int dim,
    const float* x, const float* lm_head_w,
    const void* index_buf, const size_t index_bytes, const int index_validated_ok,
    float* out, void* ws, const unsigned long long ws_bytes,
    unsigned long long* out_counters_dev, cudaStream_t stream
) {
    if (rows < 1 || vocab < 1 || dim < 1 || x == nullptr || lm_head_w == nullptr || out == nullptr) {
        return kVhcRcInvalid;
    }

    const unsigned long long need = vhc_scratch_bytes_for(rows, vocab);
    if (ws != nullptr) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ws);
        if ((addr & (kVhcScratchAlign - 1ull)) != 0ull || ws_bytes < need) return kVhcRcUnsatisfied;
    }

    uint8_t* work = reinterpret_cast<uint8_t*>(ws);
    void* ws_base = nullptr;
    if (ws == nullptr) {
        if (cudaMallocAsync(&ws_base, (size_t)(need + kVhcScratchAlign), stream) != cudaSuccess) {
            return kVhcRcMemory;
        }

        const uintptr_t raw = reinterpret_cast<uintptr_t>(ws_base);
        work = reinterpret_cast<uint8_t*>((raw + (kVhcScratchAlign - 1ull)) & ~(kVhcScratchAlign - 1ull));
    }

    const int gv = vhc_grid_v(vocab);
    const unsigned long long off_bad = vhc_align_u64((unsigned long long)vocab * sizeof(double));
    const unsigned long long off_seed = off_bad + vhc_align_u64((unsigned long long)vocab * sizeof(uint8_t));
    const unsigned long long off_cand = off_seed + vhc_align_u64(sizeof(VhcSeedState));
    const unsigned long long off_cnt = off_cand + vhc_align_u64((unsigned long long)gv * sizeof(VhcCand));
    double* ub_buf = reinterpret_cast<double*>(work);
    uint8_t* bad_buf = reinterpret_cast<uint8_t*>(work + off_bad);
    VhcSeedState* seed_buf = reinterpret_cast<VhcSeedState*>(work + off_seed);
    VhcCand* cand_buf = reinterpret_cast<VhcCand*>(work + off_cand);
    unsigned long long* cnt_buf = reinterpret_cast<unsigned long long*>(work + off_cnt);

    const uint8_t* idx_bytes_ptr = reinterpret_cast<const uint8_t*>(index_buf);
    const VhcRowMeta* meta = (index_validated_ok && index_buf != nullptr)
        ? reinterpret_cast<const VhcRowMeta*>(idx_bytes_ptr + vhc_meta_offset())
        : nullptr;
    const float* scales = (index_validated_ok && index_buf != nullptr)
        ? reinterpret_cast<const float*>(idx_bytes_ptr + vhc_scales_offset(vocab))
        : nullptr;
    const uint8_t* q_data = (index_validated_ok && index_buf != nullptr)
        ? (idx_bytes_ptr + vhc_q_offset(vocab, dim))
        : nullptr;
    const int use_cert = (index_validated_ok && index_buf != nullptr && index_bytes >= vhc_index_bytes(vocab, dim));
    unsigned long long* active_cnt = (out_counters_dev != nullptr) ? out_counters_dev : cnt_buf;
    if (use_cert || out_counters_dev != nullptr) {
        cudaMemsetAsync(active_cnt, 0, sizeof(unsigned long long) * 2ull, stream);
    }

    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * (size_t)dim;
        float* out_pair = out + r * 2;
        if (!use_cert) {
            vhc_full_row_kernel<<<gv, kVhcThreads, 0, stream>>>(vocab, dim, xr, lm_head_w, cand_buf);
            vhc_finalize_exact_kernel<<<1, 1, 0, stream>>>(gv, vocab, dim, xr, lm_head_w, cand_buf, out_pair);
            continue;
        }

        vhc_prepare_query_kernel<<<1, 1, 0, stream>>>(dim, xr, seed_buf);
        vhc_cert_bounds_kernel<<<gv, kVhcThreads, 0, stream>>>(
            vocab, dim, xr, meta, scales, q_data, seed_buf, ub_buf, bad_buf
        );
        vhc_select_seed_kernel<<<1, 1, 0, stream>>>(vocab, dim, xr, lm_head_w, ub_buf, bad_buf, seed_buf);
        vhc_recompute_survivors_kernel<<<gv, kVhcThreads, 0, stream>>>(
            vocab, dim, xr, lm_head_w, ub_buf, bad_buf, seed_buf, cand_buf, active_cnt
        );
        vhc_finalize_exact_kernel<<<1, 1, 0, stream>>>(gv, vocab, dim, xr, lm_head_w, cand_buf, out_pair);
    }

    if (ws_base != nullptr) cudaFreeAsync(ws_base, stream);
    return 0;
}

}  // namespace

extern "C" unsigned long long vhead_certificate_scratch_bytes(const int rows, const int vocab) {
    return vhc_scratch_bytes_for(rows, vocab);
}

extern "C" int vhead_certificate_cuda_launch_ws(
    const int rows, const int vocab, const int dim,
    const float* x, const float* lm_head_w,
    const void* index_dev, const unsigned long long index_bytes, const int index_validated_ok,
    float* out, void* ws, const unsigned long long ws_bytes,
    unsigned long long* out_counters_dev, cudaStream_t stream
) {
    return vhc_launch_core(
        rows, vocab, dim, x, lm_head_w, index_dev, (size_t)index_bytes,
        index_validated_ok, out, ws, ws_bytes, out_counters_dev, stream
    );
}

extern "C" int vhead_bitplane_cuda_launch_ws(
    const int rows, const int vocab, const int dim,
    const float* x, const float* lm_head_w, float* out,
    void* ws, const unsigned long long ws_bytes, cudaStream_t stream
) {
    return vhc_launch_core(rows, vocab, dim, x, lm_head_w, nullptr, 0u, 0, out, ws, ws_bytes, nullptr, stream);
}

extern "C" void vhead_bitplane_cuda_launch(
    const int rows, const int vocab, const int dim,
    const float* x, const float* lm_head_w, float* out, cudaStream_t stream
) {
    (void)vhc_launch_core(rows, vocab, dim, x, lm_head_w, nullptr, 0u, 0, out, nullptr, 0ull, nullptr, stream);
}
