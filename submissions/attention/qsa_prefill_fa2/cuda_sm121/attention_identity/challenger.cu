// SM121 Challenger `attention_identity` for attention/qsa_prefill_fa2: wires the frozen
// champion device fragments (identity_ops.cuh + identity_main_kernel.cuh) into the Arena
// launcher. The aligned FP16-KV D=128 specialization skips the online-softmax accumulator
// rescale multiply exactly when the rescale factor is bitwise +1.0f for every affected
// accumulator row (exact equality only, never an epsilon threshold); multiplication by an
// exact +1.0f is the identity for every IEEE-754 value, so running-max updates, l_row
// normalization, masked-tile handling, signed zeros and NaN/Inf semantics are preserved
// bit-for-bit. All other shapes use the unchanged generic online-softmax fallback.
#include "identity_ops.cuh"
#include "identity_main_kernel.cuh"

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

__half* g_fa2_kh = nullptr;
__half* g_fa2_vh = nullptr;
size_t g_fa2_kv_cap = 0;

bool fa2_ensure_kv_half(size_t elems) {
    if (elems <= g_fa2_kv_cap && g_fa2_kh != nullptr && g_fa2_vh != nullptr) return true;
    if (g_fa2_kh) cudaFree(g_fa2_kh);
    if (g_fa2_vh) cudaFree(g_fa2_vh);
    g_fa2_kh = nullptr;
    g_fa2_vh = nullptr;
    g_fa2_kv_cap = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&g_fa2_kh), elems * sizeof(__half)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&g_fa2_vh), elems * sizeof(__half)) != cudaSuccess) {
        cudaFree(g_fa2_kh);
        g_fa2_kh = nullptr;
        (void)cudaGetLastError();
        return false;
    }
    g_fa2_kv_cap = elems;
    return true;
}

}  // namespace

extern "C" void qsa_prefill_fa2_cuda_launch(
    int seq_len, int Q_heads, int KV_heads, int D,
    const float* q, const float* k, const float* v, float* out, cudaStream_t stream
) {
    if (seq_len <= 0 || Q_heads <= 0 || KV_heads <= 0 || D <= 0) return;

    const int group = Q_heads / KV_heads;
    const bool aligned16 = ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)out) & 15u) == 0u);
    if (aligned16 && D == 128 && fa2_ensure_kv_half(static_cast<size_t>(seq_len) * KV_heads * D)) {
        dim3 cast_grid(static_cast<unsigned>((seq_len + 15) / 16), static_cast<unsigned>(KV_heads));
        fa2_cast_kv_fp16_kernel<<<cast_grid, 256, 0, stream>>>(
            seq_len, KV_heads, D, k, v, g_fa2_kh, g_fa2_vh);
        dim3 grid(static_cast<unsigned>(KV_heads), static_cast<unsigned>((seq_len + 15) / 16),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_sq48_min2_opt_kernel<128, 8, 2><<<grid, 256, 0, stream>>>(
            seq_len, Q_heads, KV_heads, q, g_fa2_kh, g_fa2_vh, out);
        return;
    }

    dim3 grid(seq_len, Q_heads);
    fa2_generic_kernel<<<grid, 32, 0, stream>>>(seq_len, Q_heads, KV_heads, D, q, k, v, out);
}
