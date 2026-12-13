#include <stddef.h>
#include <math.h>

/* C99 Champion: Orthonormal Fast Walsh-Hadamard Transform (Block-64). */
void wht_hadamard_run(
    int num_vectors,
    int block_size,
    const float* x,
    float* out
) {
    const float scale = 1.0f / sqrtf((float)block_size);
    for (int v = 0; v < num_vectors; ++v) {
        const float* in_ptr = x + (size_t)v * block_size;
        float* out_ptr = out + (size_t)v * block_size;
        for (int i = 0; i < block_size; ++i) out_ptr[i] = in_ptr[i];
        for (int step = 1; step < block_size; step <<= 1) {
            const int stride = step << 1;
            for (int i = 0; i < block_size; i += stride) {
                for (int j = 0; j < step; ++j) {
                    const float a = out_ptr[i + j];
                    const float b = out_ptr[i + j + step];
                    out_ptr[i + j] = a + b;
                    out_ptr[i + j + step] = a - b;
                }
            }
        }
        for (int i = 0; i < block_size; ++i) out_ptr[i] *= scale;
    }
}
