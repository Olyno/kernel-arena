#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (router selection path).
__global__ void hip_topk_router_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out,
    int num_tokens,
    int num_experts,
    int top_k
) {
#if defined(__HIPCC__)
    const int t = blockIdx.x;
    if (t >= num_tokens || threadIdx.x != 0) return;
    const float* row = logits + t * num_experts;
    float* o_ptr = out + t * top_k * 2;
    float max_v = row[0];
    for (int e = 1; e < num_experts; ++e) max_v = fmaxf(max_v, row[e]);
    float probs[512];
    uint8_t used[512];
    float sum_e = 0.0f;
    for (int e = 0; e < num_experts; ++e) {
        probs[e] = expf(row[e] - max_v);
        used[e] = 0u;
        sum_e += probs[e];
    }
    const float inv_s = 1.0f / sum_e;
    for (int e = 0; e < num_experts; ++e) probs[e] *= inv_s;

    float top_sum = 0.0f;
    for (int r = 0; r < top_k; ++r) {
        int bi = 0;
        float bv = -1.0f;
        for (int e = 0; e < num_experts; ++e) {
            if (!used[e] && probs[e] > bv) { bv = probs[e]; bi = e; }
        }
        used[bi] = 1u;
        o_ptr[r * 2] = static_cast<float>(bi);
        o_ptr[r * 2 + 1] = bv;
        top_sum += bv;
    }
    const float inv_t = 1.0f / top_sum;
    for (int r = 0; r < top_k; ++r) o_ptr[r * 2 + 1] *= inv_t;
#else
    (void)logits; (void)out; (void)num_tokens; (void)num_experts; (void)top_k;
#endif
}
