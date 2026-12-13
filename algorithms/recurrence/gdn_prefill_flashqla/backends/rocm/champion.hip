// ROCm HIP Champion for recurrence/gdn_prefill_flashqla:
// Register-resident column-parallel GDN prefill recurrence with LDS Q/K staging
// and wave-cooperative __shfl_xor dot reductions.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

template <int WAVE_SIZE>
__global__ void hip_gdn_prefill_flashqla_kernel(
    int seq_len, int H, int D,
    const float* __restrict__ state0,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
#if defined(__HIPCC__)
    __shared__ float sh_q[256];
    __shared__ float sh_k[256];

    const int h = static_cast<int>(blockIdx.y);
    const int wave = static_cast<int>(threadIdx.x) / WAVE_SIZE;
    const int lane = static_cast<int>(threadIdx.x) % WAVE_SIZE;
    const int waves_per_tg = static_cast<int>(blockDim.x) / WAVE_SIZE;
    const int j = static_cast<int>(blockIdx.x) * waves_per_tg + wave;
    if (h >= H) return;

    const bool active_j = (j < D);
    const size_t st_base = static_cast<size_t>(h) * D * D;
    float s_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_j) {
        for (int u = 0; u < 4; ++u) {
            const int i = lane + u * WAVE_SIZE;
            if (i < D) s_reg[u] = state0[st_base + static_cast<size_t>(i) * D + j];
        }
    }

    for (int t = 0; t < seq_len; ++t) {
        const size_t tok_off = (static_cast<size_t>(t) * H + h) * D;
        for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
            sh_q[i] = q[tok_off + i];
            sh_k[i] = k[tok_off + i];
        }
        __syncthreads();

        if (active_j) {
            const float a = alpha[static_cast<size_t>(t) * H + h];
            const float b = beta[static_cast<size_t>(t) * H + h];

            float pred = 0.0f;
            for (int u = 0; u < 4; ++u) {
                const int i = lane + u * WAVE_SIZE;
                if (i < D) pred += s_reg[u] * sh_k[i];
            }
            for (int off = WAVE_SIZE >> 1; off > 0; off >>= 1) {
                pred += __shfl_xor(pred, off, WAVE_SIZE);
            }

            const float dj = b * (v[tok_off + j] - a * pred);
            float acc = 0.0f;
            for (int u = 0; u < 4; ++u) {
                const int i = lane + u * WAVE_SIZE;
                if (i < D) {
                    const float s_new = a * s_reg[u] + dj * sh_k[i];
                    s_reg[u] = s_new;
                    acc += s_new * sh_q[i];
                }
            }
            for (int off = WAVE_SIZE >> 1; off > 0; off >>= 1) {
                acc += __shfl_xor(acc, off, WAVE_SIZE);
            }
            if (lane == 0) out[tok_off + j] = acc;
        }
        __syncthreads();
    }
#else
    (void)seq_len; (void)H; (void)D; (void)state0; (void)q; (void)k; (void)v;
    (void)alpha; (void)beta; (void)out;
#endif
}
