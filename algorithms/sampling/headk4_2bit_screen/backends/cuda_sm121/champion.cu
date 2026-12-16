#include <cuda_runtime.h>
#include <stdint.h>

// SM121 HeadK4 / Streaming LM-Head Argmax Kernel (`headk4_2bit_screen`):
// 1 activation row staged in 20 KB SMEM (dim=5120 fits <= 48 KB with zero opt-in),
// 4 vocab rows/warp loaded via __ldcs float4, packed float->ord+id warp + atomicMax finalize.

namespace {

static constexpr int kHeadK4MaxRows = 64;
__device__ uint64_t g_headk4_row_best[kHeadK4MaxRows];

__device__ __forceinline__ uint32_t hk4_float_to_ord(float f) {
    if (!(f == f)) return 0u;
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float hk4_ord_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

__device__ __forceinline__ uint64_t hk4_pack_best(float val, int id) {
    const uint32_t ord = hk4_float_to_ord(val);
    const uint32_t inv_id = 0xFFFFFFFFu - static_cast<uint32_t>(id);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(inv_id);
}

__global__ void hk4_init_best_kernel(int rows) {
    const int r = static_cast<int>(threadIdx.x);
    if (r < rows && r < kHeadK4MaxRows) g_headk4_row_best[r] = 0ull;
}

__global__ void __launch_bounds__(128) headk4_stream_argmax_kernel(
    int rows,
    int vocab,
    int dim,
    const float* __restrict__ x,
    const float* __restrict__ lm_head_w
) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= rows || row >= kHeadK4MaxRows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    extern __shared__ __align__(16) float s_x[];
    const int dim4 = dim >> 2;
    float4* __restrict__ sx4 = reinterpret_cast<float4*>(s_x);
    const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * dim);
    for (int d4 = tid; d4 < dim4; d4 += 128) {
        sx4[d4] = __ldg(xr4 + d4);
    }
    __syncthreads();

    const int n_blocks_v = static_cast<int>(gridDim.x);
    const int chunk = (vocab + n_blocks_v - 1) / n_blocks_v;
    const int v_start = static_cast<int>(blockIdx.x) * chunk;
    const int v_end_raw = v_start + chunk;
    const int v_end = (v_end_raw < vocab) ? v_end_raw : vocab;

    float best_v = -1e38f;
    int best_id = 0x7fffffff;
    const float4* __restrict__ w4_base = reinterpret_cast<const float4*>(lm_head_w);

    int v = v_start + warp * 4;
    for (; v + 3 < v_end; v += 16) {
        const float4* __restrict__ w0p = w4_base + static_cast<size_t>(v) * dim4;
        const float4* __restrict__ w1p = w0p + dim4;
        const float4* __restrict__ w2p = w1p + dim4;
        const float4* __restrict__ w3p = w2p + dim4;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int d4 = lane; d4 < dim4; d4 += 32) {
            const float4 xv = sx4[d4];
            const float4 w0 = __ldcs(w0p + d4);
            const float4 w1 = __ldcs(w1p + d4);
            const float4 w2 = __ldcs(w2p + d4);
            const float4 w3 = __ldcs(w3p + d4);
            s0 = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w0.z, fmaf(xv.w, w0.w, s0))));
            s1 = fmaf(xv.x, w1.x, fmaf(xv.y, w1.y, fmaf(xv.z, w1.z, fmaf(xv.w, w1.w, s1))));
            s2 = fmaf(xv.x, w2.x, fmaf(xv.y, w2.y, fmaf(xv.z, w2.z, fmaf(xv.w, w2.w, s2))));
            s3 = fmaf(xv.x, w3.x, fmaf(xv.y, w3.y, fmaf(xv.z, w3.z, fmaf(xv.w, w3.w, s3))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, off);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off);
            s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off);
            s3 += __shfl_down_sync(0xFFFFFFFFu, s3, off);
        }
        if (lane == 0) {
            if (s0 > best_v || (s0 == best_v && v < best_id)) { best_v = s0; best_id = v; }
            if (s1 > best_v || (s1 == best_v && (v + 1) < best_id)) { best_v = s1; best_id = v + 1; }
            if (s2 > best_v || (s2 == best_v && (v + 2) < best_id)) { best_v = s2; best_id = v + 2; }
            if (s3 > best_v || (s3 == best_v && (v + 3) < best_id)) { best_v = s3; best_id = v + 3; }
        }
    }
    for (; v < v_end; ++v) {
        const float4* __restrict__ wp = w4_base + static_cast<size_t>(v) * dim4;
        float s = 0.0f;
        for (int d4 = lane; d4 < dim4; d4 += 32) {
            const float4 xv = sx4[d4];
            const float4 wv = __ldcs(wp + d4);
            s = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, s))));
        }
        if ((dim & 3) != 0 && lane == 0) {
            const int rem_start = dim4 * 4;
            const float* wr = lm_head_w + static_cast<size_t>(v) * dim;
            const float* xr = x + static_cast<size_t>(row) * dim;
            for (int d = rem_start; d < dim; ++d) s = fmaf(xr[d], wr[d], s);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        }
        if (lane == 0) {
            if (s > best_v || (s == best_v && v < best_id)) { best_v = s; best_id = v; }
        }
    }

    if (lane == 0 && best_id < vocab) {
        atomicMax(reinterpret_cast<unsigned long long*>(&g_headk4_row_best[row]),
                  static_cast<unsigned long long>(hk4_pack_best(best_v, best_id)));
    }
}

__global__ void hk4_finalize_best_kernel(int rows, float* __restrict__ out) {
    const int r = static_cast<int>(threadIdx.x);
    if (r < rows && r < kHeadK4MaxRows) {
        const uint64_t packed = g_headk4_row_best[r];
        const int best_id = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFull));
        const float best_val = hk4_ord_to_float(static_cast<uint32_t>(packed >> 32));
        out[r * 2] = static_cast<float>(best_id);
        out[r * 2 + 1] = best_val;
    }
}

}  // namespace

extern "C" void headk4_2bit_screen_cuda_launch(
    int rows,
    int vocab,
    int dim,
    int screen_k,
    const float* x,
    const float* lm_head_w,
    float* out,
    cudaStream_t stream
) {
    (void)screen_k;
    if (rows <= 0 || vocab <= 0 || dim <= 0 || rows > kHeadK4MaxRows) return;
    hk4_init_best_kernel<<<1, 64, 0, stream>>>(rows);
    int vx = (vocab + 255) / 256;
    if (vx < 1) vx = 1;
    if (vx > 96) vx = 96;
    dim3 grid(static_cast<unsigned>(vx), static_cast<unsigned>(rows));
    const size_t smem_bytes = static_cast<size_t>(dim) * sizeof(float);
    headk4_stream_argmax_kernel<<<grid, 128, smem_bytes, stream>>>(rows, vocab, dim, x, lm_head_w);
    hk4_finalize_best_kernel<<<1, 64, 0, stream>>>(rows, out);
}
