// SM121 Challenger `attention_kv_layout` for attention/qsa_prefill_fa2: consumes the
// swizzled FP16 KV tile bits exactly as the frozen cast kernel emitted them, but
// produced directly inside the D=128 main kernel's register-staged producer, so the
// standalone FP16 cast pass and its global scratch buffers are gone. Rounding point,
// pack shape, swizzle layout, consumer math, D=32/64 and generic dispatch, and the
// launcher ABI are bit-for-bit those of the frozen champion.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "kv_ops.cuh"
#include "kv_main_kernel.cuh"
#include "kv_small_kernel.cuh"

namespace {

__global__ void __launch_bounds__(256, 2)
fa2_generic_kernel(
    int seq_len, int Q_heads, int KV_heads, int D,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ out
) {
    const int tq = static_cast<int>(blockIdx.x), qh = static_cast<int>(blockIdx.y), lane = static_cast<int>(threadIdx.x & 31u);
    if (tq >= seq_len || qh >= Q_heads) return;
    const int kvh = qh / (Q_heads / KV_heads), vpl = (D + 31) >> 5;
    const float scale = rsqrtf(static_cast<float>(D));
    const float* qp = q + (static_cast<size_t>(tq) * Q_heads + qh) * D;
    float qv[8] = {}, acc[8] = {}, m = -1e30f, l = 0.0f;
    for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) qv[i] = qp[d]; }
    for (int tk = 0; tk <= tq; ++tk) {
        const size_t kv_off = (static_cast<size_t>(tk) * KV_heads + kvh) * D; float dot = 0.0f;
        for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) dot += qv[i] * k[kv_off + d]; }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float sc = dot * scale, m_new = fmaxf(m, sc), alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f, p = expf(sc - m_new);
        l = l * alpha + p; m = m_new;
        for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) acc[i] = acc[i] * alpha + p * v[kv_off + d]; }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(tq) * Q_heads + qh) * D;
    for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) op[d] = acc[i] * inv_l; }
}

}  // namespace

extern "C" void qsa_prefill_fa2_cuda_launch(
    int seq_len, int Q_heads, int KV_heads, int D,
    const float* q, const float* k, const float* v, float* out, cudaStream_t stream
) {
    if (seq_len <= 0 || Q_heads <= 0 || KV_heads <= 0 || D <= 0) return;

    const int group = Q_heads / KV_heads;
    const bool aligned16 = ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)out) & 15u) == 0u);
    if (aligned16 && D == 32) {
        dim3 grid(static_cast<unsigned>(KV_heads), static_cast<unsigned>((seq_len + 15) / 16),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_cpasync_pipe_small_kernel<32, 8, 2><<<grid, 256, 0, stream>>>(seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }
    if (aligned16 && D == 64) {
        dim3 grid(static_cast<unsigned>(KV_heads), static_cast<unsigned>((seq_len + 15) / 16),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_cpasync_pipe_small_kernel<64, 8, 2><<<grid, 256, 0, stream>>>(seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }
    if (aligned16 && D == 128) {
        dim3 grid(static_cast<unsigned>(KV_heads), static_cast<unsigned>((seq_len + 15) / 16),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_fused_kv_layout_kernel<128, 8, 2><<<grid, 256, 0, stream>>>(
            seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }

    dim3 grid(seq_len, Q_heads);
    fa2_generic_kernel<<<grid, 32, 0, stream>>>(seq_len, Q_heads, KV_heads, D, q, k, v, out);
}
