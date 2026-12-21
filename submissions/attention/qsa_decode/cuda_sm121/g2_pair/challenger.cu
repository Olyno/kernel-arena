// SM121 Challenger (`g2_pair`) for attention/qsa_decode: loads the quantized NVFP4-grid KV pages
// once per adjacent token pair (G<=2) as an exact shared-memory block union — one guard and one
// row offset per pair place both tokens' K and V blocks at their swizzled slots — and pipelines
// those pair unions through two SMEM buffers so the HMMA tier never waits on the loads of the
// tile it is about to eat (vLLM PR #73422 decode technique, retargeted to this arena's
// per-token-scaled KV layout). The arithmetic tier is the champion's shared helper code verbatim
// — identical HMMA fragments, softmax reduction order, split partition and combine — hence
// bitwise parity on every shape both launchers accept, with zero PTX spills under strict builds.
// Build contract: put the algorithm backend dir on the include path (the shared helper tier and
// qsa_decode_helpers.cuh chain live there), compile with -fPIC -cudart shared for .so builds.
#include <cuda_runtime.h>
#include <stdint.h>

#include "g2_pair_kernel.cuh"

namespace {

void qd_launch_core(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out,
    void* ws, cudaStream_t stream
) {
    if (KV_heads <= 0 || Q_heads < KV_heads || (Q_heads % KV_heads) != 0) return;  // invalid grouped-query geometry
    const int gqa = Q_heads / KV_heads;
    const int total_bh = B * Q_heads;
    const bool aligned16 = ((((uintptr_t)q | (uintptr_t)k_q | (uintptr_t)v_q) & 15u) == 0u);
    const bool smem_ok = (D == 128) ? g2_configure_smem<128>() : (D == 32 ? g2_configure_smem<32>() : false);
    if ((D == 128 || D == 32) && gqa <= 8 && total_bh <= kMaxTotalHeads && aligned16 && smem_ok) {
        const int splits = qd_pick_splits(seq_len);
        float* ws_m = nullptr; float* ws_l = nullptr; float* ws_o = nullptr; int* ws_done = nullptr;
        unsigned o_stride_f = 0u;
        if (splits > 1) {
            unsigned char* base = static_cast<unsigned char*>(ws);
            const unsigned long long n = static_cast<unsigned long long>(total_bh) * static_cast<unsigned long long>(splits);
            const unsigned long long ml = qd_align_up(n * 4ull, kQdAlign);
            o_stride_f = static_cast<unsigned>((D + 3) & ~3);
            ws_m = reinterpret_cast<float*>(base);
            ws_l = reinterpret_cast<float*>(base + ml);
            ws_o = reinterpret_cast<float*>(base + 2ull * ml);
            ws_done = reinterpret_cast<int*>(base + qd_align_up(2ull * ml + n * o_stride_f * 4ull, kQdAlign));
            cudaMemsetAsync(ws_done, 0, static_cast<size_t>(B) * static_cast<size_t>(KV_heads) * sizeof(int), stream);
        }
        dim3 grid(splits, KV_heads, B);
        if (D == 128) {
            qsa_decode_g2pair_kernel<128><<<grid, 256, g2_smem_bytes<128>, stream>>>(
                B, Q_heads, KV_heads, seq_len, gqa, splits, ws_m, ws_l, ws_o, ws_done, o_stride_f,
                q, k_q, v_q, k_scale, v_scale, out);
        } else {
            qsa_decode_g2pair_kernel<32><<<grid, 256, g2_smem_bytes<32>, stream>>>(
                B, Q_heads, KV_heads, seq_len, gqa, splits, ws_m, ws_l, ws_o, ws_done, o_stride_f,
                q, k_q, v_q, k_scale, v_scale, out);
        }
    } else {
        qsa_decode_fallback_kernel<<<total_bh, 32, 0, stream>>>(
            B, Q_heads, KV_heads, D, seq_len, q, k_q, v_q, k_scale, v_scale, out
        );
    }
}

}  // namespace

extern "C" unsigned long long qsa_decode_cuda_scratch_bytes(int B, int Q_heads, int KV_heads, int D, int seq_len) {
    if (KV_heads <= 0 || Q_heads < KV_heads || (Q_heads % KV_heads) != 0) return 0ull;
    if ((D != 128 && D != 32) || B <= 0 || Q_heads <= 0 || Q_heads / KV_heads > 8) return 0ull;
    const int total_bh = B * Q_heads;
    if (total_bh > kMaxTotalHeads) return 0ull;
    return qd_scratch_bytes_pure(total_bh, qd_pick_splits(seq_len), D, B * KV_heads, kQdAlign);
}

extern "C" void qsa_decode_cuda_launch_ws(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out,
    void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    const unsigned long long need = qsa_decode_cuda_scratch_bytes(B, Q_heads, KV_heads, D, seq_len);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ws);
    if (need > 0ull && (ws == nullptr || (addr & (kQdAlign - 1ull)) != 0ull || ws_bytes < need)) {
        return;  // caller-owned workspace contract unsatisfied for this geometry
    }
    qd_launch_core(B, Q_heads, KV_heads, D, seq_len, q, k_q, v_q, k_scale, v_scale, out, ws, stream);
}

extern "C" void qsa_decode_cuda_launch(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out,
    cudaStream_t stream
) {
    void* ws = nullptr;
    const unsigned long long need = qsa_decode_cuda_scratch_bytes(B, Q_heads, KV_heads, D, seq_len);
    if (need > 0ull) {
        // stream-ordered private scratch: capture-safe, no shared mutable registry, no cross-stream lock
        if (cudaMallocAsync(&ws, static_cast<size_t>(need), stream) != cudaSuccess) return;
    }
    qd_launch_core(B, Q_heads, KV_heads, D, seq_len, q, k_q, v_q, k_scale, v_scale, out, ws, stream);
    if (need > 0ull) (void)cudaFreeAsync(ws, stream);
}
