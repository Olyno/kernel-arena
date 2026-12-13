#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (wave32/wave64 NVFP4 GEMV).
__device__ inline float hip_decode_e2m1(uint8_t nib) {
    static const float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

template <int WAVE_SIZE>
__global__ void hip_nvfp4_gemv_kernel(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int group_size
) {
#if defined(__HIPCC__)
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / WAVE_SIZE;
    const int lane = tid % WAVE_SIZE;
    const int row = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / WAVE_SIZE) + wave_id;
    if (row >= rows) return;

    const int groups = cols / group_size;
    const size_t packed_stride = static_cast<size_t>(cols >> 1);
    const uint8_t* row_p = w_packed + static_cast<size_t>(row) * packed_stride;
    const float* row_s = scales + static_cast<size_t>(row) * groups;
    float acc = 0.0f;

    for (int g = lane; g < groups; g += WAVE_SIZE) {
        const int k0 = g * group_size;
        float sub = 0.0f;
        for (int p = 0; p < (group_size >> 1); ++p) {
            const uint8_t pb = row_p[(k0 >> 1) + p];
            sub += hip_decode_e2m1(pb & 0x0Fu) * x[k0 + p * 2] +
                   hip_decode_e2m1(pb >> 4) * x[k0 + p * 2 + 1];
        }
        acc += row_s[g] * sub;
    }

    for (int off = WAVE_SIZE / 2; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, WAVE_SIZE);
    }
    if (lane == 0) y[row] = acc;
#else
    (void)w_packed; (void)scales; (void)x; (void)y; (void)rows; (void)cols; (void)group_size;
#endif
}
