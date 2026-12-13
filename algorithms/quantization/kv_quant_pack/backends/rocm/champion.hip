// ROCm HIP Champion for quantization/kv_quant_pack:
// Wave-cooperative per-group symmetric INT8 KV quantize+pack roundtrip.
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
__global__ void hip_kv_quant_pack_kernel(
    int rows, int n_kv_heads, int head_dim, int group_size,
    const float* __restrict__ k_src,
    float* __restrict__ out
) {
#if defined(__HIPCC__)
    const int r = static_cast<int>(blockIdx.x);
    const int hg = static_cast<int>(blockIdx.y);
    const int groups = head_dim / group_size;
    const int kvh = hg / groups;
    const int g = hg % groups;
    const int lane = static_cast<int>(threadIdx.x);
    if (r >= rows || kvh >= n_kv_heads) return;

    const size_t goff = ((static_cast<size_t>(r) * n_kv_heads + kvh) * head_dim) +
                        static_cast<size_t>(g) * group_size;
    float amax = 0.0f;
    for (int i = lane; i < group_size; i += WAVE_SIZE) {
        amax = fmaxf(amax, fabsf(k_src[goff + i]));
    }
    for (int off = WAVE_SIZE >> 1; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
    }

    const float sc = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (int i = lane; i < group_size; i += WAVE_SIZE) {
        const float qf = fmaxf(-127.0f, fminf(127.0f, rintf(k_src[goff + i] * inv)));
        out[goff + i] = static_cast<float>(static_cast<int8_t>(qf)) * sc;
    }
#else
    (void)rows; (void)n_kv_heads; (void)head_dim; (void)group_size; (void)k_src; (void)out;
#endif
}
