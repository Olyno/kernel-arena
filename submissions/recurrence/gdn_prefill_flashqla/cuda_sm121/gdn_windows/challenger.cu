// Bounded-window challenger for recurrence/gdn_prefill_flashqla (SM121).
// The promoted champion allocated its FP16 preparation slabs for the WHOLE
// sequence and ran one monolithic recurrence launch, so scratch grew linearly
// with sequence length (multi-GiB at 256K tokens). This challenger processes
// the prefill through a rolling 4096-token window: all global slabs are sized
// for one window (128 exact 32-token chunks), the preparation kernel refills
// them per window, and the recurrence kernel consumes one window per launch.
// The recurrent state crosses window boundaries ONLY through an FP32 carry
// buffer that stores the register-file state bits verbatim (no conversion,
// no requantization), so every output element and every chunk-boundary state
// stays bit-identical to the champion; at H16 D128 the scratch stays constant
// at ~69 MiB for 4K, 32K and 256K tokens alike. The carry buffer is consumed
// and republished by each recurrence block within its own state slice
// (register load barrier before the chunk loop, single publish after it), so
// a single buffer suffices and the state0 argument is never written.
// D=32 and generic dispatch paths route to the champion-verbatim kernels in
// gdn_fallback_paths.cuh and stay bit-identical by construction.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "gdn_common.cuh"
#include "gdn_fallback_paths.cuh"
#include "gdn_prep_window.cuh"
#include "gdn_recur_window.cuh"

namespace {

__half* g_gw_hslab = nullptr;  // four window slabs: q, k, u, w
__half* g_gw_a = nullptr;      // windowed inverted T matrix slab
float* g_gw_cg = nullptr;      // windowed gate cumulative-scan slab
float* g_gw_state = nullptr;   // FP32 state carry across window boundaries
size_t g_gw_hslab_cap = 0;
size_t g_gw_a_cap = 0;
size_t g_gw_cg_cap = 0;
size_t g_gw_state_cap = 0;

// Window-relative chunk count: the largest slab extent any window ever needs,
// independent of the total sequence length once the sequence exceeds one window.
size_t gw_window_chunks(int seq_len) {
    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    return static_cast<size_t>(n_chunks < FG_WIN_CHUNKS ? n_chunks : FG_WIN_CHUNKS);
}

bool gw_ensure_workspace(int seq_len, int H) {
    const size_t wch = gw_window_chunks(seq_len);
    const size_t slab_elems = wch * static_cast<size_t>(H) * FG_CHUNK * FG_D128;
    const size_t a_elems = wch * static_cast<size_t>(H) * FG_CHUNK * FG_CHUNK;
    const size_t cg_elems = wch * static_cast<size_t>(H) * (FG_CHUNK + 1);
    const size_t state_elems = static_cast<size_t>(H) * FG_D128 * FG_D128;
    if (slab_elems > g_gw_hslab_cap) {
        if (g_gw_hslab) cudaFree(g_gw_hslab);
        g_gw_hslab = nullptr;
        g_gw_hslab_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_gw_hslab), 4u * slab_elems * sizeof(__half)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_gw_hslab_cap = slab_elems;
    }
    if (a_elems > g_gw_a_cap) {
        if (g_gw_a) cudaFree(g_gw_a);
        g_gw_a = nullptr;
        g_gw_a_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_gw_a), a_elems * sizeof(__half)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_gw_a_cap = a_elems;
    }
    if (cg_elems > g_gw_cg_cap) {
        if (g_gw_cg) cudaFree(g_gw_cg);
        g_gw_cg = nullptr;
        g_gw_cg_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_gw_cg), cg_elems * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_gw_cg_cap = cg_elems;
    }
    if (state_elems > g_gw_state_cap) {
        if (g_gw_state) cudaFree(g_gw_state);
        g_gw_state = nullptr;
        g_gw_state_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_gw_state), state_elems * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_gw_state_cap = state_elems;
    }
    return true;
}

}  // namespace

extern "C" void gdn_prefill_flashqla_cuda_launch(
    int seq_len, int H, int D,
    const float* state0, const float* q, const float* k, const float* v,
    const float* alpha, const float* beta, float* out, cudaStream_t stream
) {
    if (seq_len <= 0 || H <= 0 || D <= 0) return;

    const bool ptrs_aligned16 =
        ((((uintptr_t)state0 | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)out) & 15u) == 0u);

    if (D == 32 && ptrs_aligned16) {
        gdn_win_fused_d32_kernel<<<H, 256, 0, stream>>>(
            seq_len, H, state0, q, k, v, alpha, beta, out
        );
        return;
    }

    if (D == FG_D128 && ptrs_aligned16 && gw_ensure_workspace(seq_len, H)) {
        const size_t wch = gw_window_chunks(seq_len);
        const size_t slab_elems = wch * static_cast<size_t>(H) * FG_CHUNK * FG_D128;
        __half* fq_q = g_gw_hslab;
        __half* fq_k = g_gw_hslab + slab_elems;
        __half* fq_u = g_gw_hslab + 2u * slab_elems;
        __half* fq_w = g_gw_hslab + 3u * slab_elems;
        const int n_windows = (seq_len + FG_WIN_TOKENS - 1) / FG_WIN_TOKENS;
        for (int w = 0; w < n_windows; ++w) {
            const int tok_base = w * FG_WIN_TOKENS;
            const int w_seq = (tok_base + FG_WIN_TOKENS <= seq_len)
                                  ? FG_WIN_TOKENS
                                  : (seq_len - tok_base);
            const int w_chunks = (w_seq + FG_CHUNK - 1) / FG_CHUNK;
            // Window 0 seeds from the caller state; later windows seed from the
            // FP32 carry buffer, which the final window does not overwrite.
            const float* st_in = (w == 0) ? state0 : g_gw_state;
            dim3 prep_grid(static_cast<unsigned>(H), static_cast<unsigned>(w_chunks));
            gdn_win_prep_d128_kernel<<<prep_grid, 256, 0, stream>>>(
                w_seq, tok_base, H, q, k, v, alpha, beta,
                fq_q, fq_k, fq_u, fq_w, g_gw_a, g_gw_cg
            );
            dim3 rec_grid(static_cast<unsigned>(H), 4u);
            gdn_win_recur_pipe_kernel<<<rec_grid, 256, 0, stream>>>(
                w_seq, tok_base, H, st_in, g_gw_state, (w + 1 < n_windows) ? 1 : 0,
                fq_q, fq_k, fq_u, fq_w, g_gw_a, g_gw_cg, out
            );
        }
        return;
    }

    const size_t smem_bytes = static_cast<size_t>(D * D + 2 * D) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            gdn_win_generic_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
    }
    gdn_win_generic_kernel<<<H, D, smem_bytes, stream>>>(
        seq_len, H, D, state0, q, k, v, alpha, beta, out
    );
}
