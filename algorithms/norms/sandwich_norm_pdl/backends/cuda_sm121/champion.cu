/* Arena sm_121a champion: fused centered sandwich RMSNorm + residual add +
 * next-sublayer pre-RMSNorm + BF16 pack, with Blackwell Programmatic
 * Dependent Launch hooks.
 *
 * One CTA per row. Both weight vectors are prefetched into registers ahead of
 * cudaGridDependencySynchronize(); cudaTriggerProgrammaticLaunchCompletion()
 * fires right after the weight loads so a dependent grid in the stream can
 * early-launch while this CTA still fuses the row. Input row data is read
 * only after the grid-dependency sync. Reductions use a fixed-order warp
 * shuffle plus shared-memory tree (zero atomics), so every row is bit-for-bit
 * independent of batch size. Widths with H % 4 == 0 and H <= 8192 take the
 * float4 register-cached path (templated float4-per-thread); everything else
 * falls back to a deterministic strided-loop kernel.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define SANDWICH_PDL_KERNEL (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ uint16_t bf16_rne_dev(float v) {
    uint32_t u = __float_as_uint(v);
    if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u) {
        return (uint16_t)(((u >> 16) | 0x0040u) & 0xFFFFu);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u >> 16) & 0xFFFFu);
}

__device__ __forceinline__ uint32_t bf16_pair_dev(float lo, float hi) {
    const uint32_t a = bf16_rne_dev(lo);
    const uint32_t b = bf16_rne_dev(hi);
    return a | (b << 16u);
}

__device__ __forceinline__ float eff_w(float w, int unit_offset) {
    return unit_offset ? (1.0f + w) : w;
}

/* sred needs kWarps + 1 slots: warp partials plus the broadcast rstd. */
__device__ __forceinline__ float block_rstd(float v, int H, float eps, float* sred) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) sred[wid] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = sred[0];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) t += sred[w];
        sred[kWarps] = 1.0f / sqrtf(t / static_cast<float>(H) + eps);
    }
    __syncthreads();
    return sred[kWarps];
}

template <int VPT>
__global__ void __launch_bounds__(256) sandwich_vec_kernel(
    int H,
    int f4n,
    float eps_post,
    float eps_next,
    int post_unit_offset,
    int final_unit_offset,
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32
) {
    static_assert(kThreads == 256, "slot addressing assumes 256 threads");
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(H);
    const float4* y4 = reinterpret_cast<const float4*>(y + base);
    float4* x4 = reinterpret_cast<float4*>(x + base);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    const float4 kZero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool has_next = (w_next != nullptr);

    /* Register-cache both weight vectors BEFORE the grid-dependency sync. */
    float4 wp[VPT];
    float4 wn[VPT];
    float4 xv[VPT];
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int g = tid + (i << 8);
        const bool ok = (g < f4n);
        wp[i] = ok ? __ldg(&wp4[g]) : kZero;
        wn[i] = (ok && has_next) ? __ldg(&wn4[g]) : kZero;
    }

#if SANDWICH_PDL_KERNEL
    cudaTriggerProgrammaticLaunchCompletion();
    cudaGridDependencySynchronize();
#endif

    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        if (tid + (i << 8) < f4n) {
            const float4 v = __ldg(&y4[tid + (i << 8)]);
            sq = fmaf(v.x, v.x, sq);
            sq = fmaf(v.y, v.y, sq);
            sq = fmaf(v.z, v.z, sq);
            sq = fmaf(v.w, v.w, sq);
        }
    }
    __shared__ float sred[kWarps + 1];
    const float rstd_post = block_rstd(sq, H, eps_post, sred);

    float sqn = 0.0f;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int g = tid + (i << 8);
        if (g < f4n) {
            const float4 xr = x4[g];
            const float4 yv = __ldg(&y4[g]);
            const float4 wv = wp[i];
            xv[i] = make_float4(
                xr.x + yv.x * rstd_post * eff_w(wv.x, post_unit_offset),
                xr.y + yv.y * rstd_post * eff_w(wv.y, post_unit_offset),
                xr.z + yv.z * rstd_post * eff_w(wv.z, post_unit_offset),
                xr.w + yv.w * rstd_post * eff_w(wv.w, post_unit_offset)
            );
            sqn = fmaf(xv[i].x, xv[i].x, sqn);
            sqn = fmaf(xv[i].y, xv[i].y, sqn);
            sqn = fmaf(xv[i].z, xv[i].z, sqn);
            sqn = fmaf(xv[i].w, xv[i].w, sqn);
        }
    }
    const float rstd_next = has_next ? block_rstd(sqn, H, eps_next, sred) : 0.0f;

    float4* of4 = reinterpret_cast<float4*>(out_f32 + (out_f32 ? base : 0));
    uint2* ob2 = reinterpret_cast<uint2*>(out_bf16 + (out_bf16 ? base : 0));
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int g = tid + (i << 8);
        if (g < f4n) {
            x4[g] = xv[i];
            if (has_next) {
                const float4 wv = wn[i];
                const float4 o = make_float4(
                    xv[i].x * rstd_next * eff_w(wv.x, final_unit_offset),
                    xv[i].y * rstd_next * eff_w(wv.y, final_unit_offset),
                    xv[i].z * rstd_next * eff_w(wv.z, final_unit_offset),
                    xv[i].w * rstd_next * eff_w(wv.w, final_unit_offset)
                );
                if (out_f32 != nullptr) of4[g] = o;
                if (out_bf16 != nullptr) {
                    ob2[g] = make_uint2(
                        bf16_pair_dev(o.x, o.y), bf16_pair_dev(o.z, o.w));
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) sandwich_scalar_kernel(
    int H,
    int f4n,
    float eps_post,
    float eps_next,
    int post_unit_offset,
    int final_unit_offset,
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32
) {
    (void)f4n;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(H);
    float* xb = x + base;
    const float* yb = y + base;
    const bool has_next = (w_next != nullptr);

#if SANDWICH_PDL_KERNEL
    cudaTriggerProgrammaticLaunchCompletion();
    cudaGridDependencySynchronize();
#endif

    float sq = 0.0f;
    for (int j = tid; j < H; j += kThreads) {
        const float v = __ldg(&yb[j]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float sred[kWarps + 1];
    const float rstd_post = block_rstd(sq, H, eps_post, sred);

    float sqn = 0.0f;
    for (int j = tid; j < H; j += kThreads) {
        const float xn = xb[j] + __ldg(&yb[j]) * rstd_post
            * eff_w(__ldg(&w_post[j]), post_unit_offset);
        xb[j] = xn;
        sqn = fmaf(xn, xn, sqn);
    }
    if (!has_next) return;
    const float rstd_next = block_rstd(sqn, H, eps_next, sred);
    for (int j = tid; j < H; j += kThreads) {
        const float o = xb[j] * rstd_next
            * eff_w(__ldg(&w_next[j]), final_unit_offset);
        if (out_f32 != nullptr) out_f32[base + j] = o;
        if (out_bf16 != nullptr) out_bf16[base + j] = bf16_rne_dev(o);
    }
}

struct SandwichArgs {
    int H;
    int f4n;
    float eps_post;
    float eps_next;
    int post_unit_offset;
    int final_unit_offset;
    float* x;
    const float* y;
    const float* w_post;
    const float* w_next;
    uint16_t* out_bf16;
    float* out_f32;
};

void sandwich_dispatch(int B, const SandwichArgs& a, cudaStream_t stream) {
    if (B <= 0 || a.H <= 0 || a.x == nullptr || a.y == nullptr
        || a.w_post == nullptr) {
        return;
    }
    const int vpt = (a.f4n + kThreads - 1) / kThreads;
    const bool vec_ok = ((a.H & 3) == 0) && (a.f4n > 0) && (vpt >= 1) && (vpt <= 8);
    void* fn = nullptr;
    if (vec_ok) {
        switch (vpt) {
            case 1: fn = reinterpret_cast<void*>(&sandwich_vec_kernel<1>); break;
            case 2: fn = reinterpret_cast<void*>(&sandwich_vec_kernel<2>); break;
            case 3: fn = reinterpret_cast<void*>(&sandwich_vec_kernel<3>); break;
            case 4: fn = reinterpret_cast<void*>(&sandwich_vec_kernel<4>); break;
            case 5: fn = reinterpret_cast<void*>(&sandwich_vec_kernel<5>); break;
            case 6: fn = reinterpret_cast<void*>(&sandwich_vec_kernel<6>); break;
            case 7: fn = reinterpret_cast<void*>(&sandwich_vec_kernel<7>); break;
            default: fn = reinterpret_cast<void*>(&sandwich_vec_kernel<8>); break;
        }
    } else {
        fn = reinterpret_cast<void*>(&sandwich_scalar_kernel);
    }

    SandwichArgs m = a;  /* mutable copies for kernel argument pointers */
    void* kargs[] = {
        &m.H, &m.f4n, &m.eps_post, &m.eps_next,
        &m.post_unit_offset, &m.final_unit_offset,
        &m.x, &m.y, &m.w_post, &m.w_next, &m.out_bf16, &m.out_f32,
    };

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg;
    cfg.gridDim = dim3(static_cast<unsigned>(B));
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    const cudaError_t launch_err = cudaLaunchKernelExC(&cfg, fn, kargs);
    if (launch_err != cudaSuccess) {
        fprintf(stderr, "sandwich_dispatch: cudaLaunchKernelExC failed: %s\n", cudaGetErrorString(launch_err));
    }
#else
    (void)fn;
    (void)kargs;
    (void)stream;
#endif
}

}  // namespace

extern "C" void sandwich_add_norm_pack_cuda_launch(
    int B,
    int H,
    float eps_post,
    float eps_next,
    int unit_offset,
    float* x,
    const float* y,
    const float* w_post,
    const float* w_next,
    uint8_t* out_bf16,
    float* out_f32,
    cudaStream_t stream
) {
    SandwichArgs a;
    a.H = H;
    a.f4n = H >> 2;
    a.eps_post = eps_post;
    a.eps_next = eps_next;
    a.post_unit_offset = unit_offset;
    a.final_unit_offset = unit_offset;
    a.x = x;
    a.y = y;
    a.w_post = w_post;
    a.w_next = w_next;
    a.out_bf16 = reinterpret_cast<uint16_t*>(out_bf16);
    a.out_f32 = out_f32;
    sandwich_dispatch(B, a, stream);
}

extern "C" void sandwich_ffn_end_cuda_launch(
    int B,
    int H,
    float eps_post,
    float eps_next,
    int post_unit_offset,
    int final_unit_offset,
    float* x,
    const float* y,
    const float* w_post,
    const float* w_next,
    uint8_t* out_bf16,
    float* out_f32,
    cudaStream_t stream
) {
    SandwichArgs a;
    a.H = H;
    a.f4n = H >> 2;
    a.eps_post = eps_post;
    a.eps_next = eps_next;
    a.post_unit_offset = post_unit_offset;
    a.final_unit_offset = final_unit_offset;
    a.x = x;
    a.y = y;
    a.w_post = w_post;
    a.w_next = w_next;
    a.out_bf16 = reinterpret_cast<uint16_t*>(out_bf16);
    a.out_f32 = out_f32;
    sandwich_dispatch(B, a, stream);
}
