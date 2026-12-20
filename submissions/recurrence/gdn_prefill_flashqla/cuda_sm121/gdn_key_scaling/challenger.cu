// Single-pass key-decay challenger for recurrence/gdn_prefill_flashqla (SM121).
// The promoted champion stored the raw FP16 K slab in global memory and every
// per-chunk recurrence CTA re-applied the carry decay to it in shared memory
// (four read-modify-write decay passes per chunk). This challenger materializes
// the decayed recurrent K slab ONCE in the preparation kernel, right after the
// gate prefix scan, with the identical half conversion (__float2half_rn of the
// FP32 carry factor) and __half2 multiply bits, while the raw shared K stays
// untouched for the triangular L / A work. All other math, barriers, FP32 carry
// state and reduction order match the champion exactly, so outputs and chunk-
// boundary states are bit-identical; the W-slice recurrence loop drops its
// decay pass entirely. D=32 and generic dispatch paths are champion-verbatim.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "gdn_common.cuh"
#include "gdn_prep_keydecay.cuh"
#include "gdn_recur_pipe.cuh"
#include "gdn_d32_path.cuh"

namespace {

__half* g_gks_hslab = nullptr;
__half* g_gks_a = nullptr;
float* g_gks_cg = nullptr;
size_t g_gks_hslab_cap = 0;
size_t g_gks_a_cap = 0;
size_t g_gks_cg_cap = 0;

bool gks_ensure_workspace(int seq_len, int H) {
    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    const size_t slab_elems = static_cast<size_t>(n_chunks) * H * FG_CHUNK * FG_D128;
    const size_t a_elems = static_cast<size_t>(n_chunks) * H * FG_CHUNK * FG_CHUNK;
    const size_t cg_elems = static_cast<size_t>(n_chunks) * H * (FG_CHUNK + 1);
    if (slab_elems > g_gks_hslab_cap) {
        if (g_gks_hslab) cudaFree(g_gks_hslab);
        g_gks_hslab = nullptr;
        g_gks_hslab_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_gks_hslab), 4u * slab_elems * sizeof(__half)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_gks_hslab_cap = slab_elems;
    }
    if (a_elems > g_gks_a_cap) {
        if (g_gks_a) cudaFree(g_gks_a);
        g_gks_a = nullptr;
        g_gks_a_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_gks_a), a_elems * sizeof(__half)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_gks_a_cap = a_elems;
    }
    if (cg_elems > g_gks_cg_cap) {
        if (g_gks_cg) cudaFree(g_gks_cg);
        g_gks_cg = nullptr;
        g_gks_cg_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_gks_cg), cg_elems * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_gks_cg_cap = cg_elems;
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
        gdn_ks_fused_d32_kernel<<<H, 256, 0, stream>>>(
            seq_len, H, state0, q, k, v, alpha, beta, out
        );
        return;
    }

    if (D == FG_D128 && ptrs_aligned16 && gks_ensure_workspace(seq_len, H)) {
        const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
        const size_t slab_elems = static_cast<size_t>(n_chunks) * H * FG_CHUNK * FG_D128;
        __half* fq_q = g_gks_hslab;
        __half* fq_kd = g_gks_hslab + slab_elems;
        __half* fq_u = g_gks_hslab + 2u * slab_elems;
        __half* fq_w = g_gks_hslab + 3u * slab_elems;
        dim3 prep_grid(static_cast<unsigned>(H), static_cast<unsigned>(n_chunks));
        gdn_ks_prep_d128_kernel<<<prep_grid, 256, 0, stream>>>(
            seq_len, H, q, k, v, alpha, beta, fq_q, fq_kd, fq_u, fq_w, g_gks_a, g_gks_cg
        );
        dim3 rec_grid(static_cast<unsigned>(H), 4u);
        gdn_ks_recur_pipe_kernel<<<rec_grid, 256, 0, stream>>>(
            seq_len, H, state0, fq_q, fq_kd, fq_u, fq_w, g_gks_a, g_gks_cg, out
        );
        return;
    }

    const size_t smem_bytes = static_cast<size_t>(D * D + 2 * D) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            gdn_ks_generic_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
    }
    gdn_ks_generic_kernel<<<H, D, smem_bytes, stream>>>(
        seq_len, H, D, state0, q, k, v, alpha, beta, out
    );
}
