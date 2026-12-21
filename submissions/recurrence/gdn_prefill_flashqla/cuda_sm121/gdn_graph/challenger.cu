// CUDA-graph replay challenger for recurrence/gdn_prefill_flashqla (SM121).
// The bounded-window challenger re-issues the same launch sequence (two
// kernels per 4096-token window plus host round-trips) on every call even
// when a caller repeats one fixed shape. This submission reuses that windowed
// kernel math verbatim (the window and fallback kernels are included straight
// from the bounded-window submission; zero arithmetic is re-authored here) and
// adds a CUDA-graph lane: the first call for a fixed shape key (H, D, win_len,
// full-window count, tail length) stream-captures the whole rolling-window
// sequence, tail window included, on a private non-blocking stream into a
// cudaGraph_t / cudaGraphExec_t outside the hot loop, so each steady-state
// replay costs a single cudaGraphLaunch. Caller buffers are refreshed with
// cudaGraphExecKernelNodeSetParams only when the observed pointer set changes.
// An event bridge keeps the replay ordered against the caller's stream. The
// graph lane is bypassed cleanly (plain window loop on the caller stream) when
// the caller stream is itself capturing, when any graph API fails, when shapes
// exceed the node budget, and when the entry cache is full. Slabs and the FP32
// carry stay window-capped: zero per-window allocation, zero stale state,
// bit-identical outputs, constant ~69 MiB scratch at H16 D128 for 4K/32K/256K.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../gdn_windows/gdn_common.cuh"
#include "../gdn_windows/gdn_fallback_paths.cuh"
#include "../gdn_windows/gdn_prep_window.cuh"
#include "../gdn_windows/gdn_recur_window.cuh"

namespace {

__half* g_gw_hslab = nullptr;  // four window slabs: q, k, u, w
__half* g_gw_a = nullptr;      // windowed inverted T matrix slab
float* g_gw_cg = nullptr;      // windowed gate cumulative-scan slab
float* g_gw_state = nullptr;   // FP32 state carry across window boundaries
size_t g_gw_hslab_cap = 0;
size_t g_gw_a_cap = 0;
size_t g_gw_cg_cap = 0;
size_t g_gw_state_cap = 0;

size_t gw_window_chunks(int seq_len) {
    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    return static_cast<size_t>(n_chunks < FG_WIN_CHUNKS ? n_chunks : FG_WIN_CHUNKS);
}

// One grow-only allocation step; identical window-capped sizing to the
// windowed challenger, always run OUTSIDE any capture (never per window).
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

bool gw_ensure_workspace(int seq_len, int H) {
    const size_t wch = gw_window_chunks(seq_len);
    const size_t slab_elems = wch * static_cast<size_t>(H) * FG_CHUNK * FG_D128;
    return gw_grow(reinterpret_cast<void**>(&g_gw_hslab), &g_gw_hslab_cap,
                   4u * slab_elems, sizeof(__half)) &&
           gw_grow(reinterpret_cast<void**>(&g_gw_a), &g_gw_a_cap,
                   wch * static_cast<size_t>(H) * FG_CHUNK * FG_CHUNK, sizeof(__half)) &&
           gw_grow(reinterpret_cast<void**>(&g_gw_cg), &g_gw_cg_cap,
                   wch * static_cast<size_t>(H) * (FG_CHUNK + 1), sizeof(float)) &&
           gw_grow(reinterpret_cast<void**>(&g_gw_state), &g_gw_state_cap,
                   static_cast<size_t>(H) * FG_D128 * FG_D128, sizeof(float));
}

struct GwSlabs { __half *fq_q, *fq_k, *fq_u, *fq_w, *fq_a; float* fq_cg; };

GwSlabs gw_slabs(int seq_len, int H) {
    const size_t wch = gw_window_chunks(seq_len);
    const size_t slab_elems = wch * static_cast<size_t>(H) * FG_CHUNK * FG_D128;
    GwSlabs gs;
    gs.fq_q = g_gw_hslab;
    gs.fq_k = g_gw_hslab + slab_elems;
    gs.fq_u = g_gw_hslab + 2u * slab_elems;
    gs.fq_w = g_gw_hslab + 3u * slab_elems;
    gs.fq_a = g_gw_a;
    gs.fq_cg = g_gw_cg;
    return gs;
}

// The bounded-window launch sequence, line-for-line identical to the
// windowed challenger: used for the plain fallback and, on the private
// stream, as the capture body. Performs no allocation of its own.
void gw_run_windows(int seq_len, int H, const float* state0,
                    const float* q, const float* k, const float* v,
                    const float* alpha, const float* beta, float* out,
                    cudaStream_t stream) {
    const GwSlabs gs = gw_slabs(seq_len, H);
    __half* fq_q = gs.fq_q;
    __half* fq_k = gs.fq_k;
    __half* fq_u = gs.fq_u;
    __half* fq_w = gs.fq_w;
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

constexpr int GW_MAX_ENTRIES = 8;
constexpr int GW_MAX_NODES = 256;  // covers sequences through 512K tokens

struct GwPtrSet {
    const float* state0; const float* q; const float* k; const float* v;
    const float* alpha; const float* beta; float* out;
    __half* fq_q; __half* fq_k; __half* fq_u; __half* fq_w; __half* fq_a;
    float* fq_cg; float* state_slab;
};

struct GwPrepArgs {
    int w_seq, tok_base, H;
    const float *q, *k, *v, *alpha, *beta;
    __half *fq_q, *fq_k, *fq_u, *fq_w, *fq_a; float* fq_cg;
};

struct GwRecurArgs {
    int w_seq, tok_base, H;
    const float* state_in; float* state_out; int save_state;
    const __half *fq_q, *fq_k, *fq_u, *fq_w, *fq_a;
    const float* fq_cg; float* out;
};

struct GwGraphNode {
    cudaGraphNode_t node; cudaKernelNodeParams params; void* kp[14];
    GwPrepArgs prep; GwRecurArgs recur;
    int kind;          // 0 = prep node, 1 = recurrence node
    int first_window;  // recurrence seeds from the caller state0
};

struct GwGraphEntry {
    int H, D, win_len, n_full, tail_seq;  // fixed-shape cache key
    cudaGraph_t graph;  // kept alive so node handles stay canonical
    cudaGraphExec_t exec; GwGraphNode* nodes; int n_nodes;
    GwPtrSet snap;  // pointer set the exec currently encodes
};

GwGraphEntry g_gw_entries[GW_MAX_ENTRIES];
int g_gw_entry_count = 0;
int g_gw_graph_off = 0;  // sticky switch: graph lane disabled, plain loop only
cudaStream_t g_gw_priv = nullptr;
cudaEvent_t g_gw_ev_in = nullptr;
cudaEvent_t g_gw_ev_out = nullptr;

GwPtrSet gw_ptr_set(int seq_len, int H, const float* state0,
                    const float* q, const float* k, const float* v,
                    const float* alpha, const float* beta, float* out) {
    const GwSlabs gs = gw_slabs(seq_len, H);
    GwPtrSet ps;
    ps.state0 = state0; ps.q = q; ps.k = k; ps.v = v;
    ps.alpha = alpha; ps.beta = beta; ps.out = out;
    ps.fq_q = gs.fq_q; ps.fq_k = gs.fq_k; ps.fq_u = gs.fq_u; ps.fq_w = gs.fq_w;
    ps.fq_a = gs.fq_a; ps.fq_cg = gs.fq_cg; ps.state_slab = g_gw_state;
    return ps;
}

bool gw_graph_ready() {
    if (g_gw_graph_off) return false;
    if (g_gw_priv) return true;
    if (cudaStreamCreateWithFlags(&g_gw_priv, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_gw_ev_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_gw_ev_out, cudaEventDisableTiming) != cudaSuccess) {
        g_gw_graph_off = 1;
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

void gw_node_fill(GwGraphNode* n, const GwPtrSet& ps) {
    if (n->kind == 0) {
        GwPrepArgs& a = n->prep;
        a.q = ps.q; a.k = ps.k; a.v = ps.v; a.alpha = ps.alpha; a.beta = ps.beta;
        a.fq_q = ps.fq_q; a.fq_k = ps.fq_k; a.fq_u = ps.fq_u; a.fq_w = ps.fq_w;
        a.fq_a = ps.fq_a; a.fq_cg = ps.fq_cg;
    } else {
        GwRecurArgs& a = n->recur;
        a.state_in = n->first_window ? ps.state0 : ps.state_slab;
        a.state_out = ps.state_slab;
        a.fq_q = ps.fq_q; a.fq_k = ps.fq_k; a.fq_u = ps.fq_u; a.fq_w = ps.fq_w;
        a.fq_a = ps.fq_a; a.fq_cg = ps.fq_cg; a.out = ps.out;
    }
}

GwGraphEntry* gw_entry_find(int H, int n_full, int tail_seq) {
    for (int i = 0; i < g_gw_entry_count; ++i) {
        GwGraphEntry& e = g_gw_entries[i];
        if (e.H == H && e.D == FG_D128 && e.win_len == FG_WIN_TOKENS &&
            e.n_full == n_full && e.tail_seq == tail_seq) return &e;
    }
    return nullptr;
}

// Classify one captured node by its kernel function and bind owned argument
// storage for later cudaGraphExecKernelNodeSetParams updates.
bool gw_node_clone(cudaGraphNode_t raw, GwGraphNode& n, const GwPtrSet& ps) {
    cudaKernelNodeParams p;
    if (cudaGraphKernelNodeGetParams(raw, &p) != cudaSuccess) return false;
    auto gi = [&p](int i) { return *static_cast<const int*>(p.kernelParams[i]); };
    if (p.func == reinterpret_cast<void*>(gdn_win_prep_d128_kernel)) n.kind = 0;
    else if (p.func == reinterpret_cast<void*>(gdn_win_recur_pipe_kernel)) n.kind = 1;
    else return false;
    n.node = raw;
    n.params = p;
    n.params.extra = nullptr;
    n.first_window = gi(1) == 0;
    if (n.kind == 0) {
        GwPrepArgs& a = n.prep;
        a.w_seq = gi(0); a.tok_base = gi(1); a.H = gi(2);
        n.kp[0] = &a.w_seq; n.kp[1] = &a.tok_base; n.kp[2] = &a.H;
        n.kp[3] = &a.q; n.kp[4] = &a.k; n.kp[5] = &a.v;
        n.kp[6] = &a.alpha; n.kp[7] = &a.beta;
        n.kp[8] = &a.fq_q; n.kp[9] = &a.fq_k; n.kp[10] = &a.fq_u;
        n.kp[11] = &a.fq_w; n.kp[12] = &a.fq_a; n.kp[13] = &a.fq_cg;
    } else {
        GwRecurArgs& a = n.recur;
        a.w_seq = gi(0); a.tok_base = gi(1); a.H = gi(2); a.save_state = gi(5);
        n.kp[0] = &a.w_seq; n.kp[1] = &a.tok_base; n.kp[2] = &a.H;
        n.kp[3] = &a.state_in; n.kp[4] = &a.state_out; n.kp[5] = &a.save_state;
        n.kp[6] = &a.fq_q; n.kp[7] = &a.fq_k; n.kp[8] = &a.fq_u;
        n.kp[9] = &a.fq_w; n.kp[10] = &a.fq_a; n.kp[11] = &a.fq_cg;
        n.kp[12] = &a.out;
    }
    n.params.kernelParams = n.kp;
    gw_node_fill(&n, ps);
    return true;
}

GwGraphEntry* gw_entry_build(int seq_len, int H, const GwPtrSet& ps) {
    if (g_gw_entry_count >= GW_MAX_ENTRIES) return nullptr;
    const int n_windows = (seq_len + FG_WIN_TOKENS - 1) / FG_WIN_TOKENS;
    if (2 * n_windows > GW_MAX_NODES) return nullptr;
    if (cudaStreamBeginCapture(g_gw_priv, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    gw_run_windows(seq_len, H, ps.state0, ps.q, ps.k, ps.v, ps.alpha, ps.beta,
                   ps.out, g_gw_priv);
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(g_gw_priv, &graph) != cudaSuccess || graph == nullptr) {
        (void)cudaGetLastError();
        return nullptr;
    }
    size_t nn = 0;
    cudaGraphNode_t raw[GW_MAX_NODES];
    if (cudaGraphGetNodes(graph, nullptr, &nn) != cudaSuccess ||
        nn != static_cast<size_t>(2 * n_windows)) {
        cudaGraphDestroy(graph);
        (void)cudaGetLastError();
        return nullptr;
    }
    GwGraphNode* nodes = static_cast<GwGraphNode*>(calloc(nn, sizeof(GwGraphNode)));
    if (nodes == nullptr || cudaGraphGetNodes(graph, raw, &nn) != cudaSuccess) {
        free(nodes);
        cudaGraphDestroy(graph);
        (void)cudaGetLastError();
        return nullptr;
    }
    for (size_t i = 0; i < nn; ++i) {
        if (!gw_node_clone(raw[i], nodes[i], ps)) {
            free(nodes);
            cudaGraphDestroy(graph);
            (void)cudaGetLastError();
            return nullptr;
        }
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, 0ULL) != cudaSuccess) {
        free(nodes);
        cudaGraphDestroy(graph);
        (void)cudaGetLastError();
        return nullptr;
    }
    GwGraphEntry& e = g_gw_entries[g_gw_entry_count++];
    e.H = H; e.D = FG_D128; e.win_len = FG_WIN_TOKENS;
    e.n_full = seq_len / FG_WIN_TOKENS; e.tail_seq = seq_len % FG_WIN_TOKENS;
    e.graph = graph;
    e.exec = exec;
    e.nodes = nodes;
    e.n_nodes = static_cast<int>(nn);
    e.snap = ps;
    return &e;
}

bool gw_graph_replay(GwGraphEntry* e, const GwPtrSet& ps, cudaStream_t stream) {
    if (memcmp(&e->snap, &ps, sizeof(GwPtrSet)) != 0) {
        for (int i = 0; i < e->n_nodes; ++i) gw_node_fill(&e->nodes[i], ps);
        for (int i = 0; i < e->n_nodes; ++i) {
            if (cudaGraphExecKernelNodeSetParams(e->exec, e->nodes[i].node,
                                                 &e->nodes[i].params) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        e->snap = ps;
    }
    // Event bridge keeps the replay ordered against the caller's stream:
    // private stream waits for pending caller work, caller stream waits for
    // the replay to finish before anything it queues next runs.
    if (cudaEventRecord(g_gw_ev_in, stream) != cudaSuccess ||
        cudaStreamWaitEvent(g_gw_priv, g_gw_ev_in, 0) != cudaSuccess ||
        cudaGraphLaunch(e->exec, g_gw_priv) != cudaSuccess ||
        cudaEventRecord(g_gw_ev_out, g_gw_priv) != cudaSuccess ||
        cudaStreamWaitEvent(stream, g_gw_ev_out, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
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
        const GwPtrSet ps = gw_ptr_set(seq_len, H, state0, q, k, v, alpha, beta, out);
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        (void)cudaStreamGetCaptureInfo(stream, &cap_status, nullptr);
        if (cap_status == cudaStreamCaptureStatusNone && gw_graph_ready()) {
            GwGraphEntry* entry = gw_entry_find(H, seq_len / FG_WIN_TOKENS, seq_len % FG_WIN_TOKENS);
            const int fit = 2 * ((seq_len + FG_WIN_TOKENS - 1) / FG_WIN_TOKENS) <= GW_MAX_NODES &&
                            g_gw_entry_count < GW_MAX_ENTRIES;
            if (entry == nullptr && fit) entry = gw_entry_build(seq_len, H, ps);
            if (entry != nullptr && gw_graph_replay(entry, ps, stream)) return;
            if (entry != nullptr || fit) g_gw_graph_off = 1;  // API failure sticks the lane off
        }
        gw_run_windows(seq_len, H, state0, q, k, v, alpha, beta, out, stream);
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
