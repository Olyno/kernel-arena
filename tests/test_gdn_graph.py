"""CUDA-graph lane guards and SM121 parity for the graph-captured GDN prefill challenger."""

from __future__ import annotations

import ctypes, os, re, shutil, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
_SUB = ARENA_ROOT / "submissions" / "recurrence" / "gdn_prefill_flashqla" / "cuda_sm121"
GRAPH_DIR, WIN_DIR = _SUB / "gdn_graph", _SUB / "gdn_windows"
GRAPH_CU, WIN_CU = GRAPH_DIR / "challenger.cu", WIN_DIR / "challenger.cu"
BASE_CU = ARENA_ROOT / "algorithms" / "recurrence" / "gdn_prefill_flashqla" / "backends" / "cuda_sm121" / "champion.cu"
ORACLE_C = ARENA_ROOT / "algorithms" / "recurrence" / "gdn_prefill_flashqla" / "backends" / "cpu" / "champion.c"
NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_121a"]
F32P, MAX_LOC = ctypes.POINTER(ctypes.c_float), 380
_FORBIDDEN = [("U" "30L23", re.I), ("W" "262B", re.I), ("SP" "-", re.I), ("gx" "10", re.I), (r"\b" + "m" + "si" + r"\b", re.I)]
CHUNK, WIN_CHUNKS, D128, SCRATCH_BUDGET = 32, 128, 128, 70 * 1024 * 1024

def _launcher_sig(text: str) -> str:
    m = re.search(r'extern\s+"C"\s+void\s+gdn_prefill_flashqla_cuda_launch\s*\(([^)]*)\)', text, re.S)
    assert m, 'extern "C" launcher not found'
    return re.sub(r"\s+", " ", m.group(1)).strip()

def _scratch_bytes(seq: int, heads: int) -> int:
    wch = min((seq + CHUNK - 1) // CHUNK, WIN_CHUNKS)
    return 4 * wch * heads * CHUNK * D128 * 2 + wch * heads * CHUNK * CHUNK * 2 + wch * heads * (CHUNK + 1) * 4 + heads * D128 * D128 * 4

def _block(text: str, anchor: str) -> str:
    i, depth = text.index(anchor) + len(anchor) - 1, 0
    for j in range(i, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0: return re.sub(r"\s+", "", text[i:j + 1])
    raise AssertionError("unbalanced block for " + anchor)

def _region(text: str, start: str, end: str) -> str:
    i = text.index(start)
    return text[i:text.index(end, i)]

CUDA_BENCH_SRC = r"""
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <vector>
typedef void (*LaunchFn)(int,int,int,const float*,const float*,const float*,const float*,const float*,const float*,float*,cudaStream_t);
typedef void (*Orfn)(int,int,int,const float*,const float*,const float*,const float*,const float*,const float*,float*);
static float det_val(size_t i, float s, float b) { return sinf((float)i * 0.017f + b) * s + cosf((float)i * 0.011f - b) * s * 0.5f; }
struct Host { std::vector<float> s0, q, k, v, a, b; };
struct Dev { float *s0, *q, *k, *v, *a, *b; };
static void fill(Host& h, int seq, int H, int D, int decay) {
    h.s0.assign((size_t)H * D * D, 0.0f); h.q.resize((size_t)seq * H * D); h.k = h.q; h.v = h.q; h.a.resize((size_t)seq * H); h.b = h.a;
    for (size_t i = 0; i < h.q.size(); ++i) { h.q[i] = det_val(i, 0.12f, 0.0f); h.k[i] = det_val(i, 0.12f, 1.1f); h.v[i] = det_val(i, 0.12f, 2.2f); }
    for (size_t i = 0; i < h.a.size(); ++i) { h.a[i] = (decay == 1 && (i & 1u)) ? 0.05f : 0.85f + 0.14f * fabsf(sinf((float)i * 0.13f)); h.b[i] = 0.15f + 0.25f * fabsf(cosf((float)i * 0.07f)); }
}
static void upd(Dev& d, const Host& h) {
    size_t n = h.q.size() * 4, m = h.a.size() * 4, s = h.s0.size() * 4;
    cudaMemcpy(d.s0, h.s0.data(), s, cudaMemcpyHostToDevice); cudaMemcpy(d.q, h.q.data(), n, cudaMemcpyHostToDevice);
    cudaMemcpy(d.k, h.k.data(), n, cudaMemcpyHostToDevice); cudaMemcpy(d.v, h.v.data(), n, cudaMemcpyHostToDevice);
    cudaMemcpy(d.a, h.a.data(), m, cudaMemcpyHostToDevice); cudaMemcpy(d.b, h.b.data(), m, cudaMemcpyHostToDevice);
}
static Dev mk(const Host& h) {
    Dev d; size_t n = h.q.size() * 4, m = h.a.size() * 4, s = h.s0.size() * 4;
    cudaMalloc(&d.s0, s); cudaMalloc(&d.q, n); cudaMalloc(&d.k, n); cudaMalloc(&d.v, n); cudaMalloc(&d.a, m); cudaMalloc(&d.b, m);
    upd(d, h); return d;
}
static void fre(Dev& d) { cudaFree(d.s0); cudaFree(d.q); cudaFree(d.k); cudaFree(d.v); cudaFree(d.a); cudaFree(d.b); }
static std::vector<float> dl(float* p, size_t n) { std::vector<float> x(n); cudaMemcpy(x.data(), p, n * 4, cudaMemcpyDeviceToHost); return x; }
static float* mz(size_t n) { float* p; cudaMalloc(&p, n * 4); cudaMemset(p, 0, n * 4); return p; }
static int bitex(const char* name, const char* ref, const std::vector<float>& r, const std::vector<float>& g) {
    size_t bd = 0; for (size_t i = 0; i < r.size(); ++i) { uint32_t x, y; memcpy(&x, &r[i], 4); memcpy(&y, &g[i], 4); bd += (x != y); }
    printf("BITEXACT %s ref=%s bitdiff=%zu/%zu\n", name, ref, bd, r.size()); return bd ? 1 : 0;
}
static int oracle_cmp(const char* name, Orfn fo, const Host& h, int seq, int H, int D, const std::vector<float>& got, int strict) {
    std::vector<float> o(got.size(), 0.0f); fo(seq, H, D, h.s0.data(), h.q.data(), h.k.data(), h.v.data(), h.a.data(), h.b.data(), o.data());
    double ma = 0, ss = 0, sr = 0;
    for (size_t i = 0; i < o.size(); ++i) { double d = fabs((double)o[i] - (double)got[i]); ma = d > ma ? d : ma; ss += d * d; sr += (double)o[i] * o[i]; }
    double rel = sqrt(ss) / (sqrt(sr) + 1e-30);
    printf("ORACLE %s max_abs=%.3e rel_l2=%.3e\n", name, ma, rel);
    if (strict && (ma > 5e-4 || rel > 5e-4)) { printf("FAIL oracle tolerance %s\n", name); return 1; }
    return 0;
}
static int parity_case(LaunchFn fw, LaunchFn fg, LaunchFn fb, Orfn fo, const char* name, int seq, int H, int D, int decay, int orc, int mutate) {
    Host h; fill(h, seq, H, D, decay); size_t n = h.q.size(); Dev in = mk(h);
    float *wo = mz(n), *go = mz(n), *bo = mz(n); int rc = 0;
    fw(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, wo, 0); fg(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, go, 0); cudaDeviceSynchronize();
    std::vector<float> g1 = dl(go, n);
    fg(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, go, 0); fb(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, bo, 0); cudaDeviceSynchronize();
    std::vector<float> wv = dl(wo, n), gn = dl(go, n), bv = dl(bo, n);
    rc |= bitex(name, "replay", g1, gn) | bitex(name, "window", wv, gn) | bitex(name, "champion", bv, gn);
    if (orc) rc |= oracle_cmp(name, fo, h, seq, H, D, gn, orc == 2);
    if (mutate) {
        fill(h, seq, H, D, 1); upd(in, h);
        fw(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, wo, 0); fg(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, go, 0);
        fb(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, bo, 0); cudaDeviceSynchronize();
        rc |= bitex(name, "mutate_window", dl(wo, n), dl(go, n)) | bitex(name, "mutate_champion", dl(bo, n), dl(go, n));
    }
    cudaFree(wo); cudaFree(go); cudaFree(bo); fre(in); return rc;
}
static int b2b_case(LaunchFn fw, LaunchFn fg, LaunchFn fb) {
    int rc = 0, sq[3] = {4096, 4097, 4096}; const char* nm[3] = {"b2b_a4096", "b2b_b4097", "b2b_c4096swap"};
    Host h[3]; Dev in[3]; float *wo[3], *go[3], *bo[3];
    for (int s = 0; s < 3; ++s) { fill(h[s], sq[s], 4, 128, 0); in[s] = mk(h[s]); wo[s] = mz(h[s].q.size()); go[s] = mz(h[s].q.size()); bo[s] = mz(h[s].q.size()); }
    for (int r = 0; r < 2; ++r) for (int s = 0; s < 3; ++s) {
        fw(sq[s], 4, 128, in[s].s0, in[s].q, in[s].k, in[s].v, in[s].a, in[s].b, wo[s], 0);
        fg(sq[s], 4, 128, in[s].s0, in[s].q, in[s].k, in[s].v, in[s].a, in[s].b, go[s], 0); cudaDeviceSynchronize();
        if (r) rc |= bitex(nm[s], "window", dl(wo[s], h[s].q.size()), dl(go[s], h[s].q.size()));
    }
    for (int s = 0; s < 3; ++s) {
        fb(sq[s], 4, 128, in[s].s0, in[s].q, in[s].k, in[s].v, in[s].a, in[s].b, bo[s], 0); cudaDeviceSynchronize();
        rc |= bitex(nm[s], "champion", dl(bo[s], h[s].q.size()), dl(go[s], h[s].q.size()));
        cudaFree(wo[s]); cudaFree(go[s]); cudaFree(bo[s]); fre(in[s]);
    }
    return rc;
}
static int saturate_case(LaunchFn fw, LaunchFn fg, LaunchFn fb) {
    int rc = 0; char nm[32];
    for (int i = 0; i < 9; ++i) {
        int seq = 1024 + i * 33; Host h; fill(h, seq, 4, 128, 0); Dev in = mk(h); size_t n = h.q.size();
        float *wo = mz(n), *go = mz(n), *bo = mz(n);
        fw(seq, 4, 128, in.s0, in.q, in.k, in.v, in.a, in.b, wo, 0); fg(seq, 4, 128, in.s0, in.q, in.k, in.v, in.a, in.b, go, 0);
        fb(seq, 4, 128, in.s0, in.q, in.k, in.v, in.a, in.b, bo, 0); cudaDeviceSynchronize();
        snprintf(nm, sizeof nm, "sat%d", i);
        rc |= bitex(nm, "window", dl(wo, n), dl(go, n)) | bitex(nm, "champion", dl(bo, n), dl(go, n));
        cudaFree(wo); cudaFree(go); cudaFree(bo); fre(in);
    }
    return rc | parity_case(fw, fg, fb, NULL, "post_sat_cached", 4097, 16, 128, 0, 0, 0);
}
static double ms_since(std::chrono::steady_clock::time_point a) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); }
static double med(std::vector<double> x) { std::sort(x.begin(), x.end()); return x[x.size() / 2]; }
static int report_case(LaunchFn fw, LaunchFn fg, int seq, int H, int D, int seq2) {
    Host h; fill(h, seq2 > seq ? seq2 : seq, H, D, 0); Dev in = mk(h); size_t n = (size_t)seq * H * D, n2 = (size_t)seq2 * H * D;
    float *wo = mz(n), *go = mz(n), *go2 = mz(n2); int rc = 0;
    fw(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, wo, 0); cudaDeviceSynchronize();
    size_t f0, f1, f2, f3, tot; cudaMemGetInfo(&f0, &tot);
    auto t0 = std::chrono::steady_clock::now(); fg(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, go, 0); double capture_ms = ms_since(t0);
    cudaDeviceSynchronize(); cudaMemGetInfo(&f1, &tot); cudaMemGetInfo(&f2, &tot);
    fg(seq2, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, go2, 0); cudaDeviceSynchronize(); cudaMemGetInfo(&f3, &tot);
    std::vector<double> gs, ws, gd, wd; cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float ms;
    for (int i = 0; i < 24; ++i) {
        auto t1 = std::chrono::steady_clock::now(); cudaEventRecord(e0); fg(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, go, 0); cudaEventRecord(e1);
        gs.push_back(ms_since(t1) * 1000.0); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); gd.push_back(ms * 1000.0);
        t1 = std::chrono::steady_clock::now(); cudaEventRecord(e0); fw(seq, H, D, in.s0, in.q, in.k, in.v, in.a, in.b, wo, 0); cudaEventRecord(e1);
        ws.push_back(ms_since(t1) * 1000.0); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); wd.push_back(ms * 1000.0);
    }
    double gsub = med(gs), wsub = med(ws);
    printf("REPORT capture_ms=%.3f graph_submit_us=%.1f window_submit_us=%.1f graph_dev_us=%.1f window_dev_us=%.1f graph_lane_mem_bytes=%zu graph_exec_bytes=%zu\n",
           capture_ms, gsub, wsub, med(gd), med(wd), f0 - f1, f2 - f3);
    if (gsub * 3.0 > wsub) { printf("FAIL submit not amortized g=%.1f w=%.1f\n", gsub, wsub); rc = 1; }
    if (capture_ms * 1000.0 < gsub * 2.0) { printf("FAIL capture not >> replay\n"); rc = 1; }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(wo); cudaFree(go); cudaFree(go2); fre(in); return rc;
}
int main(int argc, char** argv) {
    if (argc < 5) return 2;
    void *hw = dlopen(argv[1], RTLD_NOW), *hg = dlopen(argv[2], RTLD_NOW), *hb = dlopen(argv[3], RTLD_NOW), *ho = dlopen(argv[4], RTLD_NOW);
    if (!hw || !hg || !hb || !ho) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    LaunchFn fw = (LaunchFn)dlsym(hw, "gdn_prefill_flashqla_cuda_launch"), fg = (LaunchFn)dlsym(hg, "gdn_prefill_flashqla_cuda_launch");
    LaunchFn fb = (LaunchFn)dlsym(hb, "gdn_prefill_flashqla_cuda_launch"); Orfn fo = (Orfn)dlsym(ho, "gdn_prefill_flashqla_run");
    if (!fw || !fg || !fb || !fo) { fprintf(stderr, "dlsym failed\n"); return 1; }
    int rc = parity_case(fw, fg, fb, fo, "verify16", 16, 4, 128, 0, 2, 0) | parity_case(fw, fg, fb, fo, "tail4097", 4097, 16, 128, 0, 1, 0)
           | parity_case(fw, fg, fb, fo, "target1024", 1024, 16, 128, 0, 1, 0) | parity_case(fw, fg, fb, fo, "changed_inputs", 2080, 8, 128, 0, 0, 1)
           | parity_case(fw, fg, fb, fo, "extreme_tail4129", 4129, 4, 128, 1, 1, 0) | parity_case(fw, fg, fb, fo, "d32_lane", 33, 4, 32, 0, 0, 0)
           | report_case(fw, fg, 65536, 4, 128, 69633) | b2b_case(fw, fg, fb) | saturate_case(fw, fg, fb);
    if (rc == 0) printf("ALL_GDN_GRAPH_PARITY_PASS\n");
    return rc;
}
"""

def _nvcc_available() -> bool:
    if not shutil.which("nvcc"): return False
    if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).returncode != 0: return False
    return True

class GdnGraphSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chal, cls.win, cls.base = GRAPH_CU.read_text("utf-8"), WIN_CU.read_text("utf-8"), BASE_CU.read_text("utf-8")
        cls.replay, cls.capture = _region(cls.chal, "bool gw_graph_replay(", "\n}\n"), _region(cls.chal, "void gw_run_windows(", "\n}\n")

    def test_inventory_hygiene_and_loc_caps(self) -> None:
        for path in sorted(GRAPH_DIR.iterdir()):
            text = path.read_text("utf-8")
            self.assertLessEqual(len(text.splitlines()), MAX_LOC, f"{path.name} exceeds the {MAX_LOC} LoC cap")
            for token, flags in _FORBIDDEN: self.assertIsNone(re.search(token, text, flags), token)
        own = Path(__file__).read_text("utf-8")
        self.assertLessEqual(len(own.splitlines()), MAX_LOC, "test file exceeds its LoC cap")
        for token, flags in _FORBIDDEN: self.assertIsNone(re.search(token, own, flags), token)
        for hdr in ("gdn_common", "gdn_fallback_paths", "gdn_prep_window", "gdn_recur_window"):
            self.assertIn(f"../gdn_windows/{hdr}.cuh", self.chal)

    def test_capture_outside_hot_loop(self) -> None:
        for api in ("cudaStreamBeginCapture", "cudaStreamEndCapture", "cudaGraphInstantiate", "cudaGraphLaunch", "cudaGraphExecKernelNodeSetParams"):
            self.assertIn(api, self.chal)
        cap = _region(self.chal, "cudaStreamBeginCapture", "cudaStreamEndCapture")
        self.assertIn("gw_run_windows(", cap)
        self.assertNotIn("cudaMalloc", cap)
        self.assertNotIn("cudaFree", cap)
        self.assertIn("cudaMalloc", _region(self.chal, "bool gw_grow(", "\n}\n"))
        for m in re.finditer(r"cudaMalloc\(", self.chal): self.assertLess(self.chal.index("bool gw_grow("), m.start())
        self.assertEqual(_block(self.chal, "for (int w = 0; w < n_windows; ++w) {"), _block(self.win, "for (int w = 0; w < n_windows; ++w) {"), "capture body must be the windowed loop verbatim")
        launcher = self.chal[self.chal.index('extern "C"'):]
        self.assertLess(launcher.index("gw_entry_find("), launcher.index("gw_entry_build("))

    def test_no_per_window_alloc_or_stale_state(self) -> None:
        for bad in ("cudaMalloc", "cudaFree", "gw_ensure_workspace"): self.assertNotIn(bad, self.capture)
        for req in ("const float* st_in = (w == 0) ? state0 : g_gw_state;", "(w + 1 < n_windows) ? 1 : 0", "n_chunks < FG_WIN_CHUNKS ? n_chunks : FG_WIN_CHUNKS"):
            self.assertIn(req, self.capture if "st_in" in req or "n_windows" in req else self.chal)
        budgets = {_scratch_bytes(seq, 16) for seq in (4096, 32768, 262144)}
        self.assertEqual(len(budgets), 1)
        self.assertLessEqual(budgets.pop(), SCRATCH_BUDGET)

    def test_safe_pointer_update_and_event_bridge(self) -> None:
        self.assertIn("cudaStreamCreateWithFlags(&g_gw_priv, cudaStreamNonBlocking", self.chal)
        self.assertIn("cudaEventCreateWithFlags(&g_gw_ev_in, cudaEventDisableTiming", self.chal)
        self.assertIn("memcmp(&e->snap, &ps, sizeof(GwPtrSet)) != 0", self.replay)
        i_set = self.replay.index("cudaGraphExecKernelNodeSetParams")
        self.assertLess(self.replay.index("memcmp("), i_set)
        self.assertLess(i_set, self.replay.index("e->snap = ps;"))
        order = ["cudaEventRecord(g_gw_ev_in", "cudaStreamWaitEvent(g_gw_priv", "cudaGraphLaunch(e->exec", "cudaEventRecord(g_gw_ev_out", "cudaStreamWaitEvent(stream"]
        pos = [self.replay.index(s) for s in order]
        self.assertEqual(pos, sorted(pos))
        for missing in ("cudaStreamBeginCapture", "cudaGraphInstantiate", "cudaMalloc"): self.assertNotIn(missing, self.replay)

    def test_bypass_lanes(self) -> None:
        for req in (
            "cudaStreamGetCaptureInfo(stream, &cap_status", "cap_status == cudaStreamCaptureStatusNone && gw_graph_ready()",
            "if (g_gw_entry_count >= GW_MAX_ENTRIES) return nullptr;", "if (2 * n_windows > GW_MAX_NODES) return nullptr;",
            "const int fit = 2 * ((seq_len + FG_WIN_TOKENS - 1) / FG_WIN_TOKENS) <= GW_MAX_NODES",
            "if (entry == nullptr && fit) entry = gw_entry_build(", "if (entry != nullptr || fit) g_gw_graph_off = 1;",
            "if (g_gw_graph_off) return false;", "e.graph = graph;", "cudaGraphKernelNodeGetParams",
            "p.func == reinterpret_cast<void*>(gdn_win_prep_d128_kernel)",
        ): self.assertIn(req, self.chal)

    def test_abi_and_scratch_parity(self) -> None:
        self.assertEqual(_launcher_sig(self.chal), _launcher_sig(self.base))
        for req in ("if (seq_len <= 0 || H <= 0 || D <= 0) return;", "gdn_win_fused_d32_kernel<<<H, 256, 0, stream>>>", "gdn_win_generic_kernel<<<H, D, smem_bytes, stream>>>"):
            self.assertIn(req, self.chal)

class GdnGraphCpuOracleSemantics(unittest.TestCase):
    def test_c99_oracle_matches_independent_reference(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        self.assertIsNotNone(cc)
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "oracle.so"
            proc = subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(so)], capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"})
            self.assertEqual(proc.returncode, 0, proc.stderr)
            fn = ctypes.CDLL(str(so)).gdn_prefill_flashqla_run
            fn.argtypes = [ctypes.c_int] * 3 + [F32P] * 7
            seq, H, D = 7, 2, 8
            rng = np.random.default_rng(41)
            s0 = (rng.standard_normal((H, D, D)) * 0.05).astype(np.float32)
            q, k, v = [(rng.standard_normal((seq, H, D)) * 0.15).astype(np.float32) for _ in range(3)]
            a, b, out = np.full((seq, H), 0.9, np.float32), np.full((seq, H), 0.3, np.float32), np.zeros_like(q)
            fn(seq, H, D, s0.ctypes.data_as(F32P), q.ctypes.data_as(F32P), k.ctypes.data_as(F32P), v.ctypes.data_as(F32P), a.ctypes.data_as(F32P), b.ctypes.data_as(F32P), out.ctypes.data_as(F32P))
            S, ref = s0.copy(), np.zeros_like(q)
            for t in range(seq):
                for h in range(H):
                    s = S[h]; delta = b[t, h] * (v[t, h] - a[t, h] * (s.T @ k[t, h]))
                    S[h] = s = a[t, h] * s + np.outer(k[t, h], delta); ref[t, h] = s.T @ q[t, h]
            self.assertTrue(np.isfinite(out).all())
            self.assertTrue(np.allclose(out, ref, rtol=1e-4, atol=1e-6), np.abs(out - ref).max())

@unittest.skipUnless(_nvcc_available(), "nvcc / SM121 device not available on this host")
class GdnGraphSm121Parity(unittest.TestCase):
    def test_sm121_capture_replay_parity(self) -> None:
        nvcc, cc = os.environ.get("NVCC", "nvcc"), shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        self.assertIsNotNone(cc)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ptx = subprocess.run([nvcc, *NVCC_FLAGS, "-Xptxas", "-v", "-c", str(GRAPH_CU), "-o", str(t / "graph.o")], capture_output=True, text=True)
            self.assertEqual(ptx.returncode, 0, ptx.stderr)
            for line in ptx.stderr.splitlines():
                for pat in (r"(\d+) bytes stack frame", r"(\d+) bytes spill stores", r"(\d+) bytes spill loads"):
                    m = re.search(pat, line)
                    if m: self.assertEqual(int(m.group(1)), 0, f"spills detected: {line}")
            sos = {}
            for tag, src in (("win", WIN_CU), ("graph", GRAPH_CU), ("base", BASE_CU)):
                out = t / f"lib{tag}.so"
                r = subprocess.run([nvcc, *NVCC_FLAGS, "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", str(src), "-o", str(out)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr); sos[tag] = out
            orc = t / "liboracle.so"
            r = subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(orc)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            bc, bb = t / "gdn_graph_bench.cu", t / "gdn_graph_bench"
            bc.write_text(CUDA_BENCH_SRC, encoding="utf-8")
            rb = subprocess.run([nvcc, "-O3", "-cudart", "shared", str(bc), "-ldl", "-o", str(bb)], capture_output=True, text=True)
            self.assertEqual(rb.returncode, 0, rb.stderr)
            rr = subprocess.run([str(bb), str(sos["win"]), str(sos["graph"]), str(sos["base"]), str(orc)], capture_output=True, text=True)
            print("\n" + rr.stdout.strip())
            self.assertEqual(rr.returncode, 0, rr.stderr + "\n" + rr.stdout)
            self.assertIn("ALL_GDN_GRAPH_PARITY_PASS", rr.stdout)
            self.assertEqual(len(re.findall(r"bitdiff=0/", rr.stdout)), 47, rr.stdout)
            self.assertEqual(len(re.findall(r"^ORACLE ", rr.stdout, re.M)), 4, rr.stdout)
            self.assertIn("REPORT capture_ms=", rr.stdout)

if __name__ == "__main__":
    unittest.main()
