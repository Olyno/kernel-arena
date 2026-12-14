// SM121 Challenger (`vhead_contig_ilp2`) for sampling/vhead_bitplane:
// Contiguous vocab range partitioning per CTA (eliminating 12 MB inter-step
// warp stride jumps for DRAM row-buffer locality) + 2-vocab-row register ILP
// across dim + preferred max-SMEM carveout for multi-CTA occupancy, 0 spills.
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

__global__ void __launch_bounds__(128) vh_contig_ilp2_kernel(
    int rows, int vocab, int dim,
    const float* __restrict__ x,
    const float* __restrict__ lm_head_w
) {
    const int row_base = static_cast<int>(blockIdx.y) * 4;
    const int rem_rows = rows - row_base;
    const int nr = (rem_rows > 4) ? 4 : rem_rows;
    if (nr <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    extern __shared__ float sh_x[];
    const int dim4 = dim >> 2;
    float4* __restrict__ sx4 = reinterpret_cast<float4*>(sh_x);
    for (int r = 0; r < nr; ++r) {
        const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(
            x + static_cast<size_t>(row_base + r) * dim);
        float4* __restrict__ sr4 = sx4 + static_cast<size_t>(r) * dim4;
        for (int d4 = tid; d4 < dim4; d4 += 128) {
            sr4[d4] = __ldg(xr4 + d4);
        }
    }
    __syncthreads();

    const int n_blocks_v = static_cast<int>(gridDim.x);
    const int chunk = (vocab + n_blocks_v - 1) / n_blocks_v;
    const int v_start = static_cast<int>(blockIdx.x) * chunk;
    const int v_end_raw = v_start + chunk;
    const int v_end = (v_end_raw < vocab) ? v_end_raw : vocab;

    float best_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int best_id[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};

    const float4* __restrict__ w4_base = reinterpret_cast<const float4*>(lm_head_w);

    int v = v_start + warp * 2;
    const int step = 8;
    for (; v + 1 < v_end; v += step) {
        const float4* __restrict__ wa = w4_base + static_cast<size_t>(v) * dim4;
        const float4* __restrict__ wb = wa + dim4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (int d4 = lane; d4 < dim4; d4 += 32) {
            const float4 wva = __ldg(wa + d4);
            const float4 wvb = __ldg(wb + d4);
            const float4 x0 = sx4[d4];
            a0 = fmaf(x0.x, wva.x, a0); a0 = fmaf(x0.y, wva.y, a0);
            a0 = fmaf(x0.z, wva.z, a0); a0 = fmaf(x0.w, wva.w, a0);
            b0 = fmaf(x0.x, wvb.x, b0); b0 = fmaf(x0.y, wvb.y, b0);
            b0 = fmaf(x0.z, wvb.z, b0); b0 = fmaf(x0.w, wvb.w, b0);
            if (nr > 1) {
                const float4 x1 = sx4[dim4 + d4];
                a1 = fmaf(x1.x, wva.x, a1); a1 = fmaf(x1.y, wva.y, a1);
                a1 = fmaf(x1.z, wva.z, a1); a1 = fmaf(x1.w, wva.w, a1);
                b1 = fmaf(x1.x, wvb.x, b1); b1 = fmaf(x1.y, wvb.y, b1);
                b1 = fmaf(x1.z, wvb.z, b1); b1 = fmaf(x1.w, wvb.w, b1);
            }
            if (nr > 2) {
                const float4 x2 = sx4[2 * dim4 + d4];
                a2 = fmaf(x2.x, wva.x, a2); a2 = fmaf(x2.y, wva.y, a2);
                a2 = fmaf(x2.z, wva.z, a2); a2 = fmaf(x2.w, wva.w, a2);
                b2 = fmaf(x2.x, wvb.x, b2); b2 = fmaf(x2.y, wvb.y, b2);
                b2 = fmaf(x2.z, wvb.z, b2); b2 = fmaf(x2.w, wvb.w, b2);
            }
            if (nr > 3) {
                const float4 x3 = sx4[3 * dim4 + d4];
                a3 = fmaf(x3.x, wva.x, a3); a3 = fmaf(x3.y, wva.y, a3);
                a3 = fmaf(x3.z, wva.z, a3); a3 = fmaf(x3.w, wva.w, a3);
                b3 = fmaf(x3.x, wvb.x, b3); b3 = fmaf(x3.y, wvb.y, b3);
                b3 = fmaf(x3.z, wvb.z, b3); b3 = fmaf(x3.w, wvb.w, b3);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, off);
            b0 += __shfl_xor_sync(0xffffffffu, b0, off);
            if (nr > 1) {
                a1 += __shfl_xor_sync(0xffffffffu, a1, off);
                b1 += __shfl_xor_sync(0xffffffffu, b1, off);
            }
            if (nr > 2) {
                a2 += __shfl_xor_sync(0xffffffffu, a2, off);
                b2 += __shfl_xor_sync(0xffffffffu, b2, off);
            }
            if (nr > 3) {
                a3 += __shfl_xor_sync(0xffffffffu, a3, off);
                b3 += __shfl_xor_sync(0xffffffffu, b3, off);
            }
        }
        if (lane == 0) {
            if (a0 > best_v[0] || (a0 == best_v[0] && v < best_id[0])) { best_v[0] = a0; best_id[0] = v; }
            if (b0 > best_v[0] || (b0 == best_v[0] && (v + 1) < best_id[0])) { best_v[0] = b0; best_id[0] = v + 1; }
            if (nr > 1) {
                if (a1 > best_v[1] || (a1 == best_v[1] && v < best_id[1])) { best_v[1] = a1; best_id[1] = v; }
                if (b1 > best_v[1] || (b1 == best_v[1] && (v + 1) < best_id[1])) { best_v[1] = b1; best_id[1] = v + 1; }
            }
            if (nr > 2) {
                if (a2 > best_v[2] || (a2 == best_v[2] && v < best_id[2])) { best_v[2] = a2; best_id[2] = v; }
                if (b2 > best_v[2] || (b2 == best_v[2] && (v + 1) < best_id[2])) { best_v[2] = b2; best_id[2] = v + 1; }
            }
            if (nr > 3) {
                if (a3 > best_v[3] || (a3 == best_v[3] && v < best_id[3])) { best_v[3] = a3; best_id[3] = v; }
                if (b3 > best_v[3] || (b3 == best_v[3] && (v + 1) < best_id[3])) { best_v[3] = b3; best_id[3] = v + 1; }
            }
        }
    }
    if (v < v_end) {
        const float4* __restrict__ wa = w4_base + static_cast<size_t>(v) * dim4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int d4 = lane; d4 < dim4; d4 += 32) {
            const float4 wva = __ldg(wa + d4);
            const float4 x0 = sx4[d4];
            a0 = fmaf(x0.x, wva.x, a0); a0 = fmaf(x0.y, wva.y, a0);
            a0 = fmaf(x0.z, wva.z, a0); a0 = fmaf(x0.w, wva.w, a0);
            if (nr > 1) {
                const float4 x1 = sx4[dim4 + d4];
                a1 = fmaf(x1.x, wva.x, a1); a1 = fmaf(x1.y, wva.y, a1);
                a1 = fmaf(x1.z, wva.z, a1); a1 = fmaf(x1.w, wva.w, a1);
            }
            if (nr > 2) {
                const float4 x2 = sx4[2 * dim4 + d4];
                a2 = fmaf(x2.x, wva.x, a2); a2 = fmaf(x2.y, wva.y, a2);
                a2 = fmaf(x2.z, wva.z, a2); a2 = fmaf(x2.w, wva.w, a2);
            }
            if (nr > 3) {
                const float4 x3 = sx4[3 * dim4 + d4];
                a3 = fmaf(x3.x, wva.x, a3); a3 = fmaf(x3.y, wva.y, a3);
                a3 = fmaf(x3.z, wva.z, a3); a3 = fmaf(x3.w, wva.w, a3);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, off);
            if (nr > 1) a1 += __shfl_xor_sync(0xffffffffu, a1, off);
            if (nr > 2) a2 += __shfl_xor_sync(0xffffffffu, a2, off);
            if (nr > 3) a3 += __shfl_xor_sync(0xffffffffu, a3, off);
        }
        if (lane == 0) {
            if (a0 > best_v[0] || (a0 == best_v[0] && v < best_id[0])) { best_v[0] = a0; best_id[0] = v; }
            if (nr > 1 && (a1 > best_v[1] || (a1 == best_v[1] && v < best_id[1]))) { best_v[1] = a1; best_id[1] = v; }
            if (nr > 2 && (a2 > best_v[2] || (a2 == best_v[2] && v < best_id[2]))) { best_v[2] = a2; best_id[2] = v; }
            if (nr > 3 && (a3 > best_v[3] || (a3 == best_v[3] && v < best_id[3]))) { best_v[3] = a3; best_id[3] = v; }
        }
    }

    __shared__ uint64_t sh_warp_best[4][4];
    if (lane == 0) {
        for (int r = 0; r < nr; ++r) {
            sh_warp_best[r][warp] = vh_pack_best(best_v[r], best_id[r]);
        }
    }
    __syncthreads();

    if (warp < nr && lane == 0) {
        uint64_t blk_best = sh_warp_best[warp][0];
        for (int w = 1; w < 4; ++w) {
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
    if (rows <= kMaxBatchedRows && (dim & 3) == 0 && static_cast<size_t>(dim) * 4u <= 12288u) {
        static int carve_configured = 0;
        if (!carve_configured) {
            cudaFuncSetAttribute(vh_contig_ilp2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            carve_configured = 1;
        }
        vh_init_best_kernel<<<1, rows, 0, stream>>>(rows);
        const int row_groups = (rows + 3) / 4;
        const int grid_v = (vocab >= 4096) ? 384 : ((vocab + 7) / 8);
        const size_t smem = static_cast<size_t>((rows < 4 ? rows : 4) * dim) * sizeof(float);
        vh_contig_ilp2_kernel<<<dim3(grid_v, row_groups), 128, smem, stream>>>(
            rows, vocab, dim, x, lm_head_w
        );
        vh_finalize_kernel<<<1, rows, 0, stream>>>(rows, out);
    } else {
        vh_fallback_kernel<<<rows, 256, 0, stream>>>(rows, vocab, dim, x, lm_head_w, out);
    }
}
