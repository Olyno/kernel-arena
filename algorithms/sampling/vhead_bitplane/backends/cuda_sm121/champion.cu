// SM121 Challenger (`vhead_warp_f4_splitv`) for sampling/vhead_bitplane:
// Coalesced float4 __ldg warp dot-product across dim with multi-row register reuse
// (reads lm_head_w ONCE for up to 4 rows!) + all-SM split-vocab ordered-64b atomicMax.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

static constexpr int kMaxBatchedRows = 64;
__device__ uint64_t g_vhead_row_best[kMaxBatchedRows];

__device__ __forceinline__ uint32_t vh_float_to_ord(float f) {
    if (!(f == f)) return 0u;
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float vh_ord_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

__device__ __forceinline__ uint64_t vh_pack_best(float val, int id) {
    const uint32_t ord = vh_float_to_ord(val);
    const uint32_t inv_id = 0xFFFFFFFFu - static_cast<uint32_t>(id);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(inv_id);
}

__global__ void vh_init_best_kernel(int rows) {
    const int r = static_cast<int>(threadIdx.x);
    if (r < rows && r < kMaxBatchedRows) {
        g_vhead_row_best[r] = 0ull;
    }
}

__global__ void __launch_bounds__(256) vh_warp_f4_splitv_kernel(
    int rows, int vocab, int dim,
    const float* __restrict__ x,
    const float* __restrict__ lm_head_w
) {
    // Handles chunks of up to 4 rows in one weight sweep so DRAM reads drop 4x
    const int row_base = static_cast<int>(blockIdx.y) * 4;
    const int rem_rows = rows - row_base;
    const int nr = (rem_rows > 4) ? 4 : rem_rows;
    if (nr <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp;
    const int total_warps = static_cast<int>(gridDim.x) * 8;

    extern __shared__ float sh_x[];
    for (int r = 0; r < nr; ++r) {
        const float* xr = x + static_cast<size_t>(row_base + r) * dim;
        float* sr = sh_x + static_cast<size_t>(r) * dim;
        for (int d = tid; d < dim; d += 256) {
            sr[d] = __ldg(xr + d);
        }
    }
    __syncthreads();

    float best_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int best_id[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};

    const int dim4 = dim >> 2;
    const float4* __restrict__ sx4 = reinterpret_cast<const float4*>(sh_x);
    const float4* __restrict__ w4_base = reinterpret_cast<const float4*>(lm_head_w);

    for (int v = global_warp; v < vocab; v += total_warps) {
        const float4* __restrict__ wv4 = w4_base + static_cast<size_t>(v) * dim4;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int d4 = lane; d4 < dim4; d4 += 32) {
            const float4 wv = __ldg(wv4 + d4);
            const float4 x0 = sx4[d4];
            acc0 = fmaf(x0.x, wv.x, acc0);
            acc0 = fmaf(x0.y, wv.y, acc0);
            acc0 = fmaf(x0.z, wv.z, acc0);
            acc0 = fmaf(x0.w, wv.w, acc0);
            if (nr > 1) {
                const float4 x1 = sx4[dim4 + d4];
                acc1 = fmaf(x1.x, wv.x, acc1);
                acc1 = fmaf(x1.y, wv.y, acc1);
                acc1 = fmaf(x1.z, wv.z, acc1);
                acc1 = fmaf(x1.w, wv.w, acc1);
            }
            if (nr > 2) {
                const float4 x2 = sx4[2 * dim4 + d4];
                acc2 = fmaf(x2.x, wv.x, acc2);
                acc2 = fmaf(x2.y, wv.y, acc2);
                acc2 = fmaf(x2.z, wv.z, acc2);
                acc2 = fmaf(x2.w, wv.w, acc2);
            }
            if (nr > 3) {
                const float4 x3 = sx4[3 * dim4 + d4];
                acc3 = fmaf(x3.x, wv.x, acc3);
                acc3 = fmaf(x3.y, wv.y, acc3);
                acc3 = fmaf(x3.z, wv.z, acc3);
                acc3 = fmaf(x3.w, wv.w, acc3);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
            if (nr > 1) acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
            if (nr > 2) acc2 += __shfl_xor_sync(0xffffffffu, acc2, off);
            if (nr > 3) acc3 += __shfl_xor_sync(0xffffffffu, acc3, off);
        }
        if (lane == 0) {
            if (acc0 > best_v[0] || (acc0 == best_v[0] && v < best_id[0])) { best_v[0] = acc0; best_id[0] = v; }
            if (nr > 1 && (acc1 > best_v[1] || (acc1 == best_v[1] && v < best_id[1]))) { best_v[1] = acc1; best_id[1] = v; }
            if (nr > 2 && (acc2 > best_v[2] || (acc2 == best_v[2] && v < best_id[2]))) { best_v[2] = acc2; best_id[2] = v; }
            if (nr > 3 && (acc3 > best_v[3] || (acc3 == best_v[3] && v < best_id[3]))) { best_v[3] = acc3; best_id[3] = v; }
        }
    }

    __shared__ uint64_t sh_warp_best[4][8];
    if (lane == 0) {
        for (int r = 0; r < nr; ++r) {
            sh_warp_best[r][warp] = vh_pack_best(best_v[r], best_id[r]);
        }
    }
    __syncthreads();

    if (warp < nr && lane == 0) {
        uint64_t blk_best = sh_warp_best[warp][0];
        for (int w = 1; w < 8; ++w) {
            const uint64_t cand = sh_warp_best[warp][w];
            if (cand > blk_best) blk_best = cand;
        }
        atomicMax(reinterpret_cast<unsigned long long*>(&g_vhead_row_best[row_base + warp]),
                  static_cast<unsigned long long>(blk_best));
    }
}

__global__ void vh_finalize_kernel(int rows, float* __restrict__ out) {
    const int r = static_cast<int>(threadIdx.x);
    if (r >= rows || r >= kMaxBatchedRows) return;
    const uint64_t packed = g_vhead_row_best[r];
    const uint32_t ord = static_cast<uint32_t>(packed >> 32);
    const int id = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFull));
    out[r * 2 + 0] = static_cast<float>(id);
    out[r * 2 + 1] = vh_ord_to_float(ord);
}

__global__ void __launch_bounds__(256) vh_fallback_kernel(
    int rows, int vocab, int dim,
    const float* __restrict__ x,
    const float* __restrict__ lm_head_w,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (r >= rows) return;

    const float* xr = x + static_cast<size_t>(r) * dim;
    float best_val = -1e30f;
    int best_id = 0x7fffffff;
    for (int v = tid; v < vocab; v += 256) {
        const float* wr = lm_head_w + static_cast<size_t>(v) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot = fmaf(xr[d], wr[d], dot);
        if (dot > best_val || (dot == best_val && v < best_id)) {
            best_val = dot;
            best_id = v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_val, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_id, off);
        if (ov > best_val || (ov == best_val && oi < best_id)) {
            best_val = ov;
            best_id = oi;
        }
    }
    __shared__ float sh_v[8];
    __shared__ int sh_i[8];
    if (lane == 0) { sh_v[warp] = best_val; sh_i[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float fv = sh_v[0]; int fi = sh_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_v[w] > fv || (sh_v[w] == fv && sh_i[w] < fi)) { fv = sh_v[w]; fi = sh_i[w]; }
        }
        out[r * 2 + 0] = static_cast<float>(fi);
        out[r * 2 + 1] = fv;
    }
}

}  // namespace

extern "C" void vhead_bitplane_cuda_launch(
    int rows, int vocab, int dim, const float* x, const float* lm_head_w, float* out, cudaStream_t stream
) {
    if (rows <= kMaxBatchedRows && (dim & 3) == 0 && static_cast<size_t>(dim) * 4u <= 9216u) {
        vh_init_best_kernel<<<1, rows, 0, stream>>>(rows);
        const int row_groups = (rows + 3) / 4;
        const int grid_v = (vocab >= 4096) ? 192 : ((vocab + 7) / 8);
        const size_t smem = static_cast<size_t>((rows < 4 ? rows : 4) * dim) * sizeof(float);
        vh_warp_f4_splitv_kernel<<<dim3(grid_v, row_groups), 256, smem, stream>>>(
            rows, vocab, dim, x, lm_head_w
        );
        vh_finalize_kernel<<<1, rows, 0, stream>>>(rows, out);
    } else {
        vh_fallback_kernel<<<rows, 256, 0, stream>>>(rows, vocab, dim, x, lm_head_w, out);
    }
}
