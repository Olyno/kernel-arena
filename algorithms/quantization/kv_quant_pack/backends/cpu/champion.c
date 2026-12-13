#include <stddef.h>
#include <math.h>
#include <stdint.h>

/* C99 Champion: Per-group symmetric INT8 KV quantize+dequantize roundtrip (ref: nie_qsa_common.cuh). */
void kv_quant_pack_run(
    int rows,
    int n_kv_heads,
    int head_dim,
    int group_size,
    const float* k_src,
    float* out
) {
    const int groups = head_dim / group_size;
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_kv_heads; ++h) {
            const size_t base = ((size_t)r * n_kv_heads + h) * head_dim;
            for (int g = 0; g < groups; ++g) {
                const size_t goff = base + (size_t)g * group_size;
                float amax = 0.0f;
                for (int i = 0; i < group_size; ++i) {
                    const float av = fabsf(k_src[goff + i]);
                    if (av > amax) amax = av;
                }
                const float sc = amax / 127.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                for (int i = 0; i < group_size; ++i) {
                    float qf = rintf(k_src[goff + i] * inv);
                    if (qf > 127.0f) qf = 127.0f;
                    if (qf < -127.0f) qf = -127.0f;
                    out[goff + i] = (float)(int8_t)qf * sc;
                }
            }
        }
    }
}
