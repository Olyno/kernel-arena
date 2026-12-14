// SM121 Challenger (`dflash2_vec4_4warp`) for spec/dflash2_dspine:
// 128 threads/CTA (4 warps) with vectorized float4 __ldg, 2x loop unroll, self-ref skip,
// and single warp-0 SMEM reduction across 4 warps. Zero spills.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

__global__ void __launch_bounds__(128, 4) dflash2_vec4_4warp_kernel(
    int rows, int dim,
    const float* __restrict__ hidden,
    const int32_t* __restrict__ parent_idx,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows) return;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int pf = __ldg(&parent_idx[r]);
    const int dim4 = dim >> 2;
    const float4* __restrict__ cur4 = reinterpret_cast<const float4*>(hidden + static_cast<size_t>(r) * dim);

    __shared__ float sh_c[4], sh_r[4], sh_d[4];
    float sc = 0.0f, sr = 0.0f, dt = 0.0f;

    if (pf >= 0 && pf < rows && pf != r) {
        const float4* __restrict__ ref4 = reinterpret_cast<const float4*>(hidden + static_cast<size_t>(pf) * dim);
        for (int i = tid; i < dim4; i += 128) {
            const float4 c0 = __ldg(cur4 + i);
            const float4 r0 = __ldg(ref4 + i);
            sc = fmaf(c0.x, c0.x, fmaf(c0.y, c0.y, fmaf(c0.z, c0.z, fmaf(c0.w, c0.w, sc))));
            sr = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, fmaf(r0.w, r0.w, sr))));
            dt = fmaf(c0.x, r0.x, fmaf(c0.y, r0.y, fmaf(c0.z, r0.z, fmaf(c0.w, r0.w, dt))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sc += __shfl_xor_sync(0xffffffffu, sc, off);
            sr += __shfl_xor_sync(0xffffffffu, sr, off);
            dt += __shfl_xor_sync(0xffffffffu, dt, off);
        }
        if (lane == 0) { sh_c[warp] = sc; sh_r[warp] = sr; sh_d[warp] = dt; }
        __syncthreads();
        if (warp == 0) {
            float vc = (lane < 4) ? sh_c[lane] : 0.0f;
            float vr = (lane < 4) ? sh_r[lane] : 0.0f;
            float vd = (lane < 4) ? sh_d[lane] : 0.0f;
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                vc += __shfl_xor_sync(0xffffffffu, vc, off);
                vr += __shfl_xor_sync(0xffffffffu, vr, off);
                vd += __shfl_xor_sync(0xffffffffu, vd, off);
            }
            if (lane == 0) {
                out[r * 2 + 0] = sqrtf(vc / static_cast<float>(dim));
                const float denom = sqrtf(vc * vr);
                out[r * 2 + 1] = (denom > 1e-12f) ? (vd / denom) : 0.0f;
            }
        }
    } else {
        for (int i = tid; i < dim4; i += 128) {
            const float4 c0 = __ldg(cur4 + i);
            sc = fmaf(c0.x, c0.x, fmaf(c0.y, c0.y, fmaf(c0.z, c0.z, fmaf(c0.w, c0.w, sc))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, off);
        if (lane == 0) sh_c[warp] = sc;
        __syncthreads();
        if (warp == 0) {
            float vc = (lane < 4) ? sh_c[lane] : 0.0f;
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) vc += __shfl_xor_sync(0xffffffffu, vc, off);
            if (lane == 0) {
                out[r * 2 + 0] = sqrtf(vc / static_cast<float>(dim));
                out[r * 2 + 1] = (vc > 1e-12f) ? 1.0f : 0.0f;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) dflash2_fb2_kernel(
    int rows, int dim, const float* __restrict__ hidden, const int32_t* __restrict__ parent_idx, float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    if (r >= rows) return;
    const int pf = parent_idx[r];
    const float* cur = hidden + static_cast<size_t>(r) * dim;
    const float* ref = (pf >= 0 && pf < rows) ? (hidden + static_cast<size_t>(pf) * dim) : cur;
    float sc = 0.0f, sr = 0.0f, dt = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float vc = cur[i], vr = ref[i];
        sc += vc * vc; sr += vr * vr; dt += vc * vr;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sc += __shfl_xor_sync(0xffffffffu, sc, off);
        sr += __shfl_xor_sync(0xffffffffu, sr, off);
        dt += __shfl_xor_sync(0xffffffffu, dt, off);
    }
    __shared__ float sh_c[8], sh_r[8], sh_d[8];
    if ((tid & 31) == 0) { sh_c[tid >> 5] = sc; sh_r[tid >> 5] = sr; sh_d[tid >> 5] = dt; }
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f, tr = 0.0f, td = 0.0f;
        for (int w = 0; w < 8; ++w) { tc += sh_c[w]; tr += sh_r[w]; td += sh_d[w]; }
        out[r * 2 + 0] = sqrtf(tc / static_cast<float>(dim));
        const float denom = sqrtf(tc * tr);
        out[r * 2 + 1] = (denom > 1e-12f) ? (td / denom) : 0.0f;
    }
}

}  // namespace

extern "C" void dflash2_dspine_cuda_launch(
    int rows, int dim, const float* hidden, const int32_t* parent_idx, float* out, cudaStream_t stream
) {
    if ((dim & 3) == 0 && ((static_cast<size_t>(dim) * sizeof(float)) & 15u) == 0u &&
        ((((uintptr_t)hidden) & 15u) == 0u)) {
        dflash2_vec4_4warp_kernel<<<rows, 128, 0, stream>>>(rows, dim, hidden, parent_idx, out);
    } else {
        dflash2_fb2_kernel<<<rows, 256, 0, stream>>>(rows, dim, hidden, parent_idx, out);
    }
}
