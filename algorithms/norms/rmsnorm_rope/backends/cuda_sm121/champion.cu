#include <cuda_runtime.h>
#include <math.h>

// SM121 Champion extracted from engine/cuda/nie_act_norms.cu (norm_rope_kernel).
__global__ void __launch_bounds__(128) rmsnorm_rope_sm121_kernel(
    int B, int H, int D, int rope_dim, float eps,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ out
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H;
    const int h = bh % H;
    if (b >= B) return;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int base = bh * D;
    const int half_rope = rope_dim >> 1;
    const int vpl = (D + 31) >> 5;

    float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) {
            const float v = x[base + d];
            xv[i] = v;
            sq += v * v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv_rms = rsqrtf(sq / static_cast<float>(D) + eps);

    const float* c_ptr = cos_tab + static_cast<size_t>(b) * half_rope;
    const float* s_ptr = sin_tab + static_cast<size_t>(b) * half_rope;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d >= D) continue;
        const float xn = xv[i] * inv_rms * weight[d];
        const float partner = __shfl_xor_sync(0xffffffffu, xn, 1);
        if (d < rope_dim) {
            const int pair = d >> 1;
            const float cv = c_ptr[pair];
            const float sv = s_ptr[pair];
            out[base + d] = ((d & 1) == 0) ? (xn * cv - partner * sv) : (partner * sv + xn * cv);
        } else {
            out[base + d] = xn;
        }
    }
}

extern "C" void rmsnorm_rope_cuda_launch(
    int B, int H, int D, int rope_dim, float eps,
    const float* x, const float* weight, const float* cos_tab, const float* sin_tab,
    float* out, cudaStream_t stream
) {
    rmsnorm_rope_sm121_kernel<<<B * H, 32, 0, stream>>>(B, H, D, rope_dim, eps, x, weight, cos_tab, sin_tab, out);
}
