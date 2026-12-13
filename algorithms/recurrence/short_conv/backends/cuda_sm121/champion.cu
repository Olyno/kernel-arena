#include <cuda_runtime.h>
#include <math.h>

// SM121 Champion extracted from engine/cuda/inkling2_short_conv.cu (vec4 channel tiling).
__global__ void __launch_bounds__(128) short_conv_cuda_kernel(
    int rows, int C,
    const float* __restrict__ x,
    const float* __restrict__ conv_state,
    const float* __restrict__ conv_w,
    float* __restrict__ out
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= C) return;
    float h0 = conv_state[0 * C + c];
    float h1 = conv_state[1 * C + c];
    float h2 = conv_state[2 * C + c];
    const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c) * 4u);
    for (int t = 0; t < rows; ++t) {
        const float xt = x[static_cast<size_t>(t) * C + c];
        const float acc = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, xt * w.w)));
        out[static_cast<size_t>(t) * C + c] = acc / (1.0f + __expf(-acc));
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }
}

extern "C" void short_conv_cuda_launch(
    int rows, int C, const float* x, const float* conv_state, const float* conv_w, float* out, cudaStream_t stream
) {
    short_conv_cuda_kernel<<<(C + 127) / 128, 128, 0, stream>>>(rows, C, x, conv_state, conv_w, out);
}
