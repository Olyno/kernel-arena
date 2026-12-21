// SM121 Challenger `attention_overlap` for attention/qsa_prefill_fa2: pipelines the
// independent K/V staging of the next KV tile around the register-only softmax of
// the current tile in the D=128 kernel (overlap_main_kernel.cuh), reusing the
// frozen device fragments (overlap_ops.cuh) and the untouched D=32/D=64 and generic
// routes (overlap_small_kernel.cuh). Per-row maxima, exponentials, FMAs,
// accumulator rescaling and normalization keep the exact champion order and
// values; predicated zero-fill for masked tiles and single-buffer staging
// lifetimes are preserved behind explicit barriers.
#include "overlap_ops.cuh"
#include "overlap_small_kernel.cuh"
#include "overlap_main_kernel.cuh"

namespace {

static __half* g_fa2_kh = nullptr;
static __half* g_fa2_vh = nullptr;
static size_t g_fa2_kv_cap = 0;

static bool fa2_ensure_kv_half(size_t elems) {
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
