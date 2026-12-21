// Double-buffered window-overlap challenger for recurrence/gdn_prefill_flashqla (SM121).
// The bounded-window challenger serialized every window: the preparation kernel
// for window n+1 could only start once the recurrence for window n had finished
// reading the single shared slab set. This submission keeps that kernel math
// verbatim (all four kernels are included straight from the bounded-window
// submission; zero arithmetic is re-authored here) and stages preparation
// output through TWO bounded slots: while the recurrence for window n runs on
// the caller stream, the preparation for window n+1 writes the OTHER slot on a
// private non-blocking stream, overlapping DRAM traffic with Tensor Core work.
// The recurrence for window n+1 is queued strictly after the recurrence for
// window n on the caller stream, so the FP32 state carry is ordered by its true
// state dependency and one carry buffer suffices. Slot reuse is protected by
// CUDA stream events: preparation for window n+2 waits on the event recorded
// when the recurrence for window n finished consuming that slot, so a slot is
// never overwritten while still read. Recurrence w waits on the event recorded
// when preparation w finished publishing its slot. Scratch stays bounded at two
// full-window slot sets plus one carry (~139 MiB at H16 D128), constant for 4K,
// 32K and 256K tokens. A single-buffer fallback path (forced by the
// GDN_OVERLAP_SINGLE environment switch for constrained memory, and taken
// automatically when the second slot set fails to allocate) runs the exact
// bounded-window loop verbatim on the caller stream, which is also the lane
// used whenever the caller stream is itself capturing, so graph capture and
// replay see the proven windowed sequence bit-for-bit. Every output element is
// bit-identical to the bounded-window challenger and the promoted champion.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "../gdn_windows/gdn_common.cuh"
#include "../gdn_windows/gdn_fallback_paths.cuh"
#include "../gdn_windows/gdn_prep_window.cuh"
#include "../gdn_windows/gdn_recur_window.cuh"

namespace {

constexpr int GW_SLOTS = 2;
struct GwSlabs { __half *fq_q, *fq_k, *fq_u, *fq_w, *fq_a; float* fq_cg; };

__half* g_gw_hslab = nullptr;  // GW_SLOTS slot sets, each four window slabs: q, k, u, w
__half* g_gw_a = nullptr;      // per-slot windowed inverted T matrix slab (slot 0 at base)
float* g_gw_cg = nullptr;      // per-slot windowed gate cumulative-scan slab (slot 0 at base)
float* g_gw_state = nullptr;   // FP32 state carry across window boundaries
size_t g_gw_hslab_cap = 0;
size_t g_gw_a_cap = 0;
size_t g_gw_cg_cap = 0;
size_t g_gw_state_cap = 0;
int g_gw_slots = 0;            // 0 = unallocated, 1 = single-buffer fallback, 2 = double-buffered

cudaStream_t g_gw_prep_stream = nullptr;  // private preparation lane (never legacy-blocking)
cudaEvent_t g_gw_ev_in = nullptr;         // caller inputs published on the caller stream
cudaEvent_t g_gw_ev_p[GW_SLOTS];          // slot fully prepared
cudaEvent_t g_gw_ev_c[GW_SLOTS];          // slot fully consumed by a recurrence
int g_gw_overlap_off = 0;                 // sticky switch: overlap lane disabled

// Per-slot strides are keyed on the FULL window (FG_WIN_CHUNKS chunks), so the
// footprint is a constant two slot sets + one carry, never the sequence length.
size_t gw_hslab_slot(int H) { return 4u * static_cast<size_t>(FG_WIN_CHUNKS) * H * FG_CHUNK * FG_D128; }
size_t gw_a_slot(int H) { return static_cast<size_t>(FG_WIN_CHUNKS) * H * FG_CHUNK * FG_CHUNK; }
size_t gw_cg_slot(int H) { return static_cast<size_t>(FG_WIN_CHUNKS) * H * (FG_CHUNK + 1); }

// Constrained-memory hosts force the single-buffer fallback path; the check is
// process-stable because the static initializer runs exactly once.
bool gw_single_mode() {
    static const int v = (getenv("GDN_OVERLAP_SINGLE") != nullptr) ? 1 : 0;
    return v != 0;
}

bool gw_grow(void** p, size_t* cap, size_t elems, size_t item_bytes) {
    if (elems <= *cap) return true;
    if (*p) cudaFree(*p);
    *p = nullptr;
    *cap = 0;
    if (cudaMalloc(p, elems * item_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    *cap = elems;
    return true;
}

bool gw_grow_all(int slots, int H) {
    return gw_grow(reinterpret_cast<void**>(&g_gw_hslab), &g_gw_hslab_cap,
                   static_cast<size_t>(slots) * gw_hslab_slot(H), sizeof(__half)) &&
           gw_grow(reinterpret_cast<void**>(&g_gw_a), &g_gw_a_cap,
                   static_cast<size_t>(slots) * gw_a_slot(H), sizeof(__half)) &&
           gw_grow(reinterpret_cast<void**>(&g_gw_cg), &g_gw_cg_cap,
                   static_cast<size_t>(slots) * gw_cg_slot(H), sizeof(float)) &&
           gw_grow(reinterpret_cast<void**>(&g_gw_state), &g_gw_state_cap,
                   static_cast<size_t>(H) * FG_D128 * FG_D128, sizeof(float));
}

bool gw_ensure_workspace(int H) {
    if (g_gw_slots == 0) {
        if (!gw_single_mode() && gw_grow_all(GW_SLOTS, H)) {
            g_gw_slots = GW_SLOTS;
        } else if (gw_grow_all(1, H)) {
            g_gw_slots = 1;
        } else {
            return false;
        }
    } else if (!gw_grow_all(g_gw_slots, H)) {
        return false;
    }
    return true;
}

GwSlabs gw_slot(int slot, int H) {
    const size_t w1 = gw_hslab_slot(H) / 4u;
    GwSlabs g;
    g.fq_q = g_gw_hslab + static_cast<size_t>(slot) * 4u * w1;
    g.fq_k = g.fq_q + w1;
    g.fq_u = g.fq_q + 2u * w1;
    g.fq_w = g.fq_q + 3u * w1;
    g.fq_a = g_gw_a + static_cast<size_t>(slot) * gw_a_slot(H);
    g.fq_cg = g_gw_cg + static_cast<size_t>(slot) * gw_cg_slot(H);
    return g;
}

// Single-buffer path: the bounded-window launch sequence, line-for-line the
// loop the windowed challenger runs, refilling one slot set in place. Used for
// constrained memory, caller-capturing streams, and after any overlap failure.
void gw_run_serial(int seq_len, int H, const float* state0,
                   const float* q, const float* k, const float* v,
                   const float* alpha, const float* beta, float* out,
                   cudaStream_t stream) {
    const GwSlabs g = gw_slot(0, H);
    __half* fq_q = g.fq_q;
    __half* fq_k = g.fq_k;
    __half* fq_u = g.fq_u;
    __half* fq_w = g.fq_w;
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
}

bool gw_overlap_ready() {
    if (g_gw_overlap_off) return false;
    if (g_gw_prep_stream) return true;
    if (cudaStreamCreateWithFlags(&g_gw_prep_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_gw_ev_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_gw_ev_p[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_gw_ev_p[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_gw_ev_c[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_gw_ev_c[1], cudaEventDisableTiming) != cudaSuccess) {
        g_gw_overlap_off = 1;
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

void gw_prep_window(int w, int seq_len, int H,
                    const float* q, const float* k, const float* v,
                    const float* alpha, const float* beta, cudaStream_t stream) {
    const int tok_base = w * FG_WIN_TOKENS;
    const int w_seq = (tok_base + FG_WIN_TOKENS <= seq_len)
                          ? FG_WIN_TOKENS
                          : (seq_len - tok_base);
    const int w_chunks = (w_seq + FG_CHUNK - 1) / FG_CHUNK;
    const GwSlabs g = gw_slot(w % GW_SLOTS, H);
    dim3 prep_grid(static_cast<unsigned>(H), static_cast<unsigned>(w_chunks));
    gdn_win_prep_d128_kernel<<<prep_grid, 256, 0, stream>>>(
        w_seq, tok_base, H, q, k, v, alpha, beta,
        g.fq_q, g.fq_k, g.fq_u, g.fq_w, g.fq_a, g.fq_cg
    );
}

// Double-buffered schedule: preparations run on the private stream one window
// ahead of the caller-stream recurrence. Recurrence n+1 is queued directly
// behind recurrence n on the caller stream, so the state carry respects its
// dependency and never needs a second buffer. Slot (w+1) % GW_SLOTS may only
// be rewritten after the recurrence for window w-1 (its last reader) has run:
// the recorded consumption event enforces that on the preparation stream.
bool gw_run_overlap(int seq_len, int H, const float* state0,
                    const float* q, const float* k, const float* v,
                    const float* alpha, const float* beta, float* out,
                    cudaStream_t stream) {
    const int n_windows = (seq_len + FG_WIN_TOKENS - 1) / FG_WIN_TOKENS;
    if (cudaEventRecord(g_gw_ev_in, stream) != cudaSuccess ||
        cudaStreamWaitEvent(g_gw_prep_stream, g_gw_ev_in, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gw_prep_window(0, seq_len, H, q, k, v, alpha, beta, g_gw_prep_stream);
    if (cudaEventRecord(g_gw_ev_p[0], g_gw_prep_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    for (int w = 0; w < n_windows; ++w) {
        if (w + 1 < n_windows) {
            if (w + 1 >= GW_SLOTS &&
                cudaStreamWaitEvent(g_gw_prep_stream, g_gw_ev_c[(w + 1) % GW_SLOTS], 0) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            gw_prep_window(w + 1, seq_len, H, q, k, v, alpha, beta, g_gw_prep_stream);
            if (cudaEventRecord(g_gw_ev_p[(w + 1) % GW_SLOTS], g_gw_prep_stream) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        const int tok_base = w * FG_WIN_TOKENS;
        const int w_seq = (tok_base + FG_WIN_TOKENS <= seq_len)
                              ? FG_WIN_TOKENS
                              : (seq_len - tok_base);
        const GwSlabs g = gw_slot(w % GW_SLOTS, H);
        const float* st_in = (w == 0) ? state0 : g_gw_state;
        if (cudaStreamWaitEvent(stream, g_gw_ev_p[w % GW_SLOTS], 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        dim3 rec_grid(static_cast<unsigned>(H), 4u);
        gdn_win_recur_pipe_kernel<<<rec_grid, 256, 0, stream>>>(
            w_seq, tok_base, H, st_in, g_gw_state, (w + 1 < n_windows) ? 1 : 0,
            g.fq_q, g.fq_k, g.fq_u, g.fq_w, g.fq_a, g.fq_cg, out
        );
        if (cudaEventRecord(g_gw_ev_c[w % GW_SLOTS], stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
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

    if (D == FG_D128 && ptrs_aligned16 && gw_ensure_workspace(H)) {
        if (g_gw_slots == GW_SLOTS) {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            (void)cudaStreamGetCaptureInfo(stream, &cap_status, nullptr);
            if (cap_status == cudaStreamCaptureStatusNone && gw_overlap_ready()) {
                if (gw_run_overlap(seq_len, H, state0, q, k, v, alpha, beta, out, stream)) return;
                (void)cudaDeviceSynchronize();  // drain the half-issued lane before retrying
                g_gw_overlap_off = 1;
                (void)cudaGetLastError();
            }
        }
        gw_run_serial(seq_len, H, state0, q, k, v, alpha, beta, out, stream);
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
