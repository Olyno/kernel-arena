#include <cuda_runtime.h>
#include <stdint.h>

// SM121 Champion extracted from engine/cuda/nie_gdn_step.cu (gdn_delta_tiled_kernel):
// Single-pass state tile held in registers across warp lanes.
__global__ void __launch_bounds__(128) gdn_step_sm121_kernel(
    int B, int H, int D,
    const float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= B * H) return;
    const int j = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (j >= D) return;

    const float* s_ptr = state + static_cast<size_t>(h) * D * D;
    const float* q_ptr = q + static_cast<size_t>(h) * D;
    const float* k_ptr = k + static_cast<size_t>(h) * D;
    const float a = alpha[h];
    const float b = beta[h];

    float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int vpl = (D + 31) >> 5;
    float pred = 0.0f;

    for (int t = 0; t < vpl; ++t) {
        const int i = lane + t * 32;
        if (i < D) {
            sv[t] = a * s_ptr[i * D + j];
            kv[t] = k_ptr[i];
            qv[t] = q_ptr[i];
            pred += sv[t] * kv[t];
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

    const float d = b * (v[static_cast<size_t>(h) * D + j] - pred);
    float acc = 0.0f;
    for (int t = 0; t < vpl; ++t) {
        const int i = lane + t * 32;
        if (i < D) acc += (sv[t] + d * kv[t]) * qv[t];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) out[static_cast<size_t>(h) * D + j] = acc;
}

extern "C" void gdn_step_cuda_launch(
    int B, int H, int D,
    const float* state, const float* q, const float* k, const float* v,
    const float* alpha, const float* beta, float* out, cudaStream_t stream
) {
    dim3 block(32, 4);
    dim3 grid(B * H, (D + 3) / 4);
    gdn_step_sm121_kernel<<<grid, block, 0, stream>>>(B, H, D, state, q, k, v, alpha, beta, out);
}
