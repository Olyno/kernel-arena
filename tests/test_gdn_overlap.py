"""Double-buffered window-overlap guards and SM121 parity for the GDN prefill challenger."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
_SUB = ARENA_ROOT / "submissions" / "recurrence" / "gdn_prefill_flashqla" / "cuda_sm121"
OV_DIR, WIN_DIR = _SUB / "gdn_overlap", _SUB / "gdn_windows"
OV_CU, WIN_CU = OV_DIR / "challenger.cu", WIN_DIR / "challenger.cu"
BASE_CU = ARENA_ROOT / "algorithms" / "recurrence" / "gdn_prefill_flashqla" / "backends" / "cuda_sm121" / "champion.cu"
ORACLE_C = ARENA_ROOT / "algorithms" / "recurrence" / "gdn_prefill_flashqla" / "backends" / "cpu" / "champion.c"
NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_121a"]
LINK_FLAGS = ["-shared", "-Xcompiler", "-fPIC", "-cudart", "shared"]
F32P, MAX_LOC = ctypes.POINTER(ctypes.c_float), 380
_FORBIDDEN = [("U" "30L24", re.I), ("W" "271C", re.I), ("SP" "-", re.I), ("gx" "10", re.I), (r"\b" + "m" + "si" + r"\b", re.I)]
CHUNK, WIN_CHUNKS, D128, SCRATCH_BUDGET = 32, 128, 128, 140 * 1024 * 1024

def _launcher_sig(text: str) -> str:
    m = re.search(r'extern\s+"C"\s+void\s+gdn_prefill_flashqla_cuda_launch\s*\(([^)]*)\)', text, re.S)
    assert m, 'extern "C" launcher not found'
    return re.sub(r"\s+", " ", m.group(1)).strip()

def _scratch_bytes(heads: int, slots: int = 2) -> int:
    per_slot = (4 * WIN_CHUNKS * heads * CHUNK * D128 * 2 + WIN_CHUNKS * heads * CHUNK * CHUNK * 2
                + WIN_CHUNKS * heads * (CHUNK + 1) * 4)
    return slots * per_slot + heads * D128 * D128 * 4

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
#include <vector>
typedef void (*LaunchFn)(int,int,int,const float*,const float*,const float*,const float*,const float*,const float*,float*,cudaStream_t);
typedef void (*Orfn)(int,int,int,const float*,const float*,const float*,const float*,const float*,const float*,float*);
static float det_val(size_t i, float s, float b) { return sinf((float)i * 0.017f + b) * s + cosf((float)i * 0.011f - b) * s * 0.5f; }
struct Host { std::vector<float> s0, q, k, v, a, b; };
struct Dev { float *s0, *q, *k, *v, *a, *b; };
static void fill(Host& h, int seq, int H, int decay) {
    h.s0.assign((size_t)H * 128 * 128, 0.0f); h.q.resize((size_t)seq * H * 128); h.k = h.q; h.v = h.q; h.a.resize((size_t)seq * H); h.b = h.a;
    for (size_t i = 0; i < h.q.size(); ++i) { h.q[i] = det_val(i, 0.12f, 0.0f); h.k[i] = det_val(i, 0.12f, 1.1f); h.v[i] = det_val(i, 0.12f, 2.2f); }
    for (size_t i = 0; i < h.a.size(); ++i) { h.a[i] = (decay && (i & 1u)) ? 0.05f : 0.85f + 0.14f * fabsf(sinf((float)i * 0.13f)); h.b[i] = 0.15f + 0.25f * fabsf(cosf((float)i * 0.07f)); }
}
static Dev mk(const Host& h) {
    Dev d; size_t n = h.q.size() * 4, m = h.a.size() * 4, s = h.s0.size() * 4;
    cudaMalloc(&d.s0, s); cudaMemcpy(d.s0, h.s0.data(), s, cudaMemcpyHostToDevice);
    cudaMalloc(&d.q, n); cudaMemcpy(d.q, h.q.data(), n, cudaMemcpyHostToDevice);
    cudaMalloc(&d.k, n); cudaMemcpy(d.k, h.k.data(), n, cudaMemcpyHostToDevice);
    cudaMalloc(&d.v, n); cudaMemcpy(d.v, h.v.data(), n, cudaMemcpyHostToDevice);
    cudaMalloc(&d.a, m); cudaMemcpy(d.a, h.a.data(), m, cudaMemcpyHostToDevice);
    cudaMalloc(&d.b, m); cudaMemcpy(d.b, h.b.data(), m, cudaMemcpyHostToDevice);
    return d;
}
static void fre(Dev& d) { cudaFree(d.s0); cudaFree(d.q); cudaFree(d.k); cudaFree(d.v); cudaFree(d.a); cudaFree(d.b); }
static std::vector<float> dl(float* p, size_t n) { std::vector<float> x(n); cudaMemcpy(x.data(), p, n * 4, cudaMemcpyDeviceToHost); return x; }
static float* mz(size_t n) { float* p; cudaMalloc(&p, n * 4); cudaMemset(p, 0, n * 4); return p; }
static int bitex(const char* name, const char* ref, const std::vector<float>& r, const std::vector<float>& g) {
    size_t bd = 0; for (size_t i = 0; i < r.size(); ++i) { uint32_t x, y; memcpy(&x, &r[i], 4); memcpy(&y, &g[i], 4); bd += (x != y); }
    printf("BITEXACT %s ref=%s bitdiff=%zu/%zu\n", name, ref, bd, r.size()); return bd ? 1 : 0;
}
static int oracle_cmp(const char* name, Orfn fo, const Host& h, int seq, int H, const std::vector<float>& got, int strict) {
    std::vector<float> o(got.size(), 0.0f); fo(seq, H, 128, h.s0.data(), h.q.data(), h.k.data(), h.v.data(), h.a.data(), h.b.data(), o.data());
    double ma = 0, ss = 0, sr = 0;
    for (size_t i = 0; i < o.size(); ++i) { double e = fabs((double)o[i] - (double)got[i]); ma = e > ma ? e : ma; ss += e * e; sr += (double)o[i] * o[i]; }
    double rel = sqrt(ss) / (sqrt(sr) + 1e-30);
    printf("ORACLE %s max_abs=%.3e rel_l2=%.3e\n", name, ma, rel);
    if (strict && (ma > 5e-4 || rel > 5e-4)) { printf("FAIL oracle tolerance %s\n", name); return 1; }
    return 0;
}
static int parity(LaunchFn fv, LaunchFn fw, LaunchFn fb, Orfn fo, const char* name, int seq, int H, int decay, int orc) {
    Host h; fill(h, seq, H, decay); Dev d = mk(h); size_t n = h.q.size();
    float *wo = mz(n), *go = mz(n), *bo = mz(n); int rc = 0;
    fw(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, wo, 0);
    fv(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, go, 0); cudaDeviceSynchronize();
    std::vector<float> g1 = dl(go, n);
    fv(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, go, 0); cudaDeviceSynchronize();
    std::vector<float> g2 = dl(go, n);
    fb(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, bo, 0); cudaDeviceSynchronize();
    std::vector<float> wv = dl(wo, n), bv = dl(bo, n);
    rc |= bitex(name, "repeat", g1, g2) | bitex(name, "window", wv, g2) | bitex(name, "champion", bv, g2);
    if (orc) rc |= oracle_cmp(name, fo, h, seq, H, g2, orc == 2);
    cudaFree(wo); cudaFree(go); cudaFree(bo); fre(d); return rc;
}
static int graph_case(LaunchFn fv, LaunchFn fw, const char* name, int seq, int H) {
    Host h; fill(h, seq, H, 0); Dev d = mk(h); size_t n = h.q.size(); int rc = 0;
    float *wo = mz(n), *go = mz(n);
    fw(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, wo, 0); cudaDeviceSynchronize();
    std::vector<float> ref = dl(wo, n);
    fv(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, go, 0); cudaDeviceSynchronize();
    cudaStream_t sc; cudaStreamCreate(&sc);
    cudaGraph_t g = NULL; cudaGraphExec_t ex = NULL;
    if (cudaStreamBeginCapture(sc, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return 1;
    fv(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, go, sc);
    if (cudaStreamEndCapture(sc, &g) != cudaSuccess || cudaGraphInstantiate(&ex, g, 0ULL) != cudaSuccess) return 1;
    std::vector<float> r0;
    for (int i = 0; i < 3; ++i) {
        cudaMemset(go, 0, n * 4);
        if (cudaGraphLaunch(ex, sc) != cudaSuccess) return 1;
        cudaStreamSynchronize(sc);
        std::vector<float> v = dl(go, n);
        rc |= bitex(name, "replay_ref", ref, v);
        if (i == 0) r0 = v; else rc |= bitex(name, "replay_repeat", r0, v);
    }
    fill(h, seq, H, 1);
    cudaMemcpy(d.a, h.a.data(), h.a.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d.b, h.b.data(), h.b.size() * 4, cudaMemcpyHostToDevice);
    fw(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, wo, 0); cudaDeviceSynchronize();
    cudaMemset(go, 0, n * 4);
    if (cudaGraphLaunch(ex, sc) != cudaSuccess) return 1;
    cudaStreamSynchronize(sc);
    rc |= bitex(name, "replay_mutate", dl(wo, n), dl(go, n));
    cudaGraphExecDestroy(ex); cudaGraphDestroy(g); cudaStreamDestroy(sc);
    cudaFree(wo); cudaFree(go); fre(d); return rc;
}
static int mem_case(LaunchFn fv, LaunchFn fw) {
    int seq = 36864, H = 8; Host h; fill(h, seq, H, 0); Dev d = mk(h); size_t n = h.q.size();
    float *go = mz(n), *wo = mz(n);
    fv(4096, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, go, 0); cudaDeviceSynchronize();
    size_t f0 = 0, tot = 0, f1 = 0; cudaMemGetInfo(&f0, &tot);
    fv(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, go, 0); cudaDeviceSynchronize();
    cudaMemGetInfo(&f1, &tot);
    long long grew = (long long)f0 - (long long)f1;
    printf("MEMGROWTH grew=%lld\n", grew);
    fw(seq, H, 128, d.s0, d.q, d.k, d.v, d.a, d.b, wo, 0); cudaDeviceSynchronize();
    int rc = bitex("mem_seq36864", "window", dl(wo, n), dl(go, n));
    if (grew > (1LL << 20)) { printf("FAIL scratch grew with sequence length\n"); rc = 1; }
    cudaFree(go); cudaFree(wo); fre(d); return rc;
}
int main(int argc, char** argv) {
    if (argc < 5) return 2;
    void *hv = dlopen(argv[1], RTLD_NOW), *hw = dlopen(argv[2], RTLD_NOW), *hb = dlopen(argv[3], RTLD_NOW), *ho = dlopen(argv[4], RTLD_NOW);
    if (!hv || !hw || !hb || !ho) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    LaunchFn fv = (LaunchFn)dlsym(hv, "gdn_prefill_flashqla_cuda_launch"), fw = (LaunchFn)dlsym(hw, "gdn_prefill_flashqla_cuda_launch");
    LaunchFn fb = (LaunchFn)dlsym(hb, "gdn_prefill_flashqla_cuda_launch"); Orfn fo = (Orfn)dlsym(ho, "gdn_prefill_flashqla_run");
    if (!fv || !fw || !fb || !fo) { fprintf(stderr, "dlsym failed\n"); return 1; }
    int rc = parity(fv, fw, fb, fo, "chunk_lo31", 31, 4, 0, 2) | parity(fv, fw, fb, fo, "chunk_hi33", 33, 4, 0, 0)
           | parity(fv, fw, fb, fo, "first_win2048", 2048, 4, 0, 1) | parity(fv, fw, fb, fo, "win_exact4096", 4096, 16, 0, 1)
           | parity(fv, fw, fb, fo, "tail4097", 4097, 16, 1, 0) | parity(fv, fw, fb, fo, "odd3_8193", 8193, 8, 0, 0)
           | parity(fv, fw, fb, fo, "odd5_20481", 20481, 4, 1, 0)
           | graph_case(fv, fw, "graph_odd3_8193", 8193, 8) | graph_case(fv, fw, "graph_tail4097", 4097, 4)
           | mem_case(fv, fw);
    if (rc == 0) printf("ALL_GDN_OVERLAP_PARITY_PASS\n");
    return rc;
}
"""

def _nvcc_available() -> bool:
    if not shutil.which("nvcc"): return False
    if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).returncode != 0: return False
    return True

class GdnOverlapSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ov, cls.win, cls.base = OV_CU.read_text("utf-8"), WIN_CU.read_text("utf-8"), BASE_CU.read_text("utf-8")
        cls.serial = _region(cls.ov, "void gw_run_serial(", "\n}\n")
        cls.overlap = _region(cls.ov, "bool gw_run_overlap(", "\n}\n")

    def test_inventory_hygiene_and_loc_caps(self) -> None:
        paths = sorted(p for p in OV_DIR.iterdir() if p.is_file())
        self.assertEqual([p.name for p in paths], ["challenger.cu"])
        for path in paths + [Path(__file__)]:
            text = path.read_text("utf-8")
            self.assertLessEqual(len(text.splitlines()), MAX_LOC, f"{path.name} exceeds the {MAX_LOC} LoC cap")
            for token, flags in _FORBIDDEN: self.assertIsNone(re.search(token, text, flags), token)

    def test_reuses_window_kernels_verbatim(self) -> None:
        for hdr in ("gdn_common", "gdn_fallback_paths", "gdn_prep_window", "gdn_recur_window"):
            self.assertIn(f"../gdn_windows/{hdr}.cuh", self.ov)
        self.assertEqual(len(re.findall(r"__global__", self.ov)), 0, "no arithmetic may be re-authored")
        loop = "for (int w = 0; w < n_windows; ++w) {"
        self.assertEqual(_block(self.serial, loop), _block(self.win, loop), "fallback body must be the windowed loop verbatim")

    def test_two_bounded_slots_and_constant_scratch(self) -> None:
        self.assertIn("constexpr int GW_SLOTS = 2;", self.ov)
        self.assertIn("cudaEvent_t g_gw_ev_p[GW_SLOTS];", self.ov)
        self.assertIn("cudaEvent_t g_gw_ev_c[GW_SLOTS];", self.ov)
        self.assertIn("w % GW_SLOTS", self.overlap)
        ensure = _region(self.ov, "bool gw_ensure_workspace(", "\n}\n")
        self.assertIn("g_gw_slots = GW_SLOTS;", ensure)
        self.assertIn("g_gw_slots = 1;", ensure)
        for fn in ("gw_hslab_slot", "gw_a_slot", "gw_cg_slot"):
            self.assertRegex(self.ov, rf"size_t {fn}\(int H\) \{{[^}}]*FG_WIN_CHUNKS",
                             "slot strides must key on the full window, never the sequence length")
        self.assertNotIn("seq_len", _region(self.ov, "bool gw_ensure_workspace(", "\n}\n"))
        self.assertLessEqual(_scratch_bytes(16, 2), SCRATCH_BUDGET, "double-slot scratch busts the 140 MiB budget at H16")
        self.assertLessEqual(_scratch_bytes(16, 1), 70 * 1024 * 1024, "single-slot fallback busts the windowed 70 MiB budget")

    def test_event_protected_slot_reuse_and_strict_order(self) -> None:
        self.assertIn("cudaStreamCreateWithFlags(&g_gw_prep_stream, cudaStreamNonBlocking", self.ov)
        self.assertIn("cudaEventCreateWithFlags(&g_gw_ev_in, cudaEventDisableTiming", self.ov)
        order = [
            "cudaEventRecord(g_gw_ev_in, stream)",
            "cudaStreamWaitEvent(g_gw_prep_stream, g_gw_ev_in, 0)",
            "gw_prep_window(0, seq_len",
            "cudaEventRecord(g_gw_ev_p[0], g_gw_prep_stream)",
            "cudaStreamWaitEvent(g_gw_prep_stream, g_gw_ev_c[(w + 1) % GW_SLOTS], 0)",
            "gw_prep_window(w + 1, seq_len",
            "cudaStreamWaitEvent(stream, g_gw_ev_p[w % GW_SLOTS], 0)",
            "gdn_win_recur_pipe_kernel<<<rec_grid, 256, 0, stream>>>",
            "cudaEventRecord(g_gw_ev_c[w % GW_SLOTS], stream)",
        ]
        pos = [self.overlap.index(s) for s in order]
        self.assertEqual(pos, sorted(pos), "slot-reuse event must gate the next writer before the recurrence event closes the slot")
        self.assertIn("w + 1 >= GW_SLOTS", self.overlap)
        self.assertIn("const float* st_in = (w == 0) ? state0 : g_gw_state;", self.overlap)
        self.assertNotIn("Synchronize", self.overlap)
        self.assertEqual(len(re.findall(r"gdn_win_recur_pipe_kernel<<<", self.overlap)), 1, "all recurrences serialize on the caller stream")

    def test_single_buffer_fallback_and_capture_bypass(self) -> None:
        self.assertIn('getenv("GDN_OVERLAP_SINGLE")', self.ov)
        self.assertIn("gw_slot(0, H)", self.serial)
        launcher = self.ov[self.ov.index('extern "C"'):]
        self.assertIn("cudaStreamGetCaptureInfo(stream, &cap_status", launcher)
        self.assertIn("cap_status == cudaStreamCaptureStatusNone && gw_overlap_ready()", launcher)
        self.assertIn("g_gw_overlap_off = 1;", launcher)
        self.assertLess(launcher.index("cudaDeviceSynchronize"), launcher.index("g_gw_overlap_off = 1;"))
        self.assertLess(launcher.index("gw_run_serial(seq_len"), launcher.index("const size_t smem_bytes"))

    def test_abi_and_dispatch_parity(self) -> None:
        self.assertEqual(_launcher_sig(self.ov), _launcher_sig(self.base))
        for req in ("if (seq_len <= 0 || H <= 0 || D <= 0) return;", "gdn_win_fused_d32_kernel<<<H, 256, 0, stream>>>", "gdn_win_generic_kernel<<<H, D, smem_bytes, stream>>>"):
            self.assertIn(req, self.ov)

class GdnOverlapCpuOracleSemantics(unittest.TestCase):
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
class GdnOverlapSm121Parity(unittest.TestCase):
    def test_sm121_overlap_and_single_buffer_parity(self) -> None:
        nvcc, cc = os.environ.get("NVCC", "nvcc"), shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        self.assertIsNotNone(cc)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ptx = subprocess.run([nvcc, *NVCC_FLAGS, "-Xptxas", "-v", "-c", str(OV_CU), "-o", str(t / "ov.o")], capture_output=True, text=True)
            self.assertEqual(ptx.returncode, 0, ptx.stderr)
            for line in ptx.stderr.splitlines():
                for pat in (r"(\d+) bytes stack frame", r"(\d+) bytes spill stores", r"(\d+) bytes spill loads"):
                    m = re.search(pat, line)
                    if m: self.assertEqual(int(m.group(1)), 0, f"spills detected: {line}")
            sos = {}
            for tag, src in (("ov", OV_CU), ("win", WIN_CU), ("base", BASE_CU)):
                out = t / f"lib{tag}.so"
                r = subprocess.run([nvcc, *NVCC_FLAGS, *LINK_FLAGS, str(src), "-o", str(out)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr); sos[tag] = out
            orc = t / "liboracle.so"
            r = subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(orc)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            bc, bb = t / "gdn_overlap_bench.cu", t / "gdn_overlap_bench"
            bc.write_text(CUDA_BENCH_SRC, encoding="utf-8")
            rb = subprocess.run([nvcc, "-O3", "-cudart", "shared", str(bc), "-ldl", "-o", str(bb)], capture_output=True, text=True)
            self.assertEqual(rb.returncode, 0, rb.stderr)
            for mode, env in (("double", os.environ), ("single", {**os.environ, "GDN_OVERLAP_SINGLE": "1"})):
                rr = subprocess.run([str(bb), str(sos["ov"]), str(sos["win"]), str(sos["base"]), str(orc)], capture_output=True, text=True, env=env)
                print(f"\n[{mode}]\n" + rr.stdout.strip())
                self.assertEqual(rr.returncode, 0, f"[{mode}] " + rr.stderr + "\n" + rr.stdout)
                self.assertIn("ALL_GDN_OVERLAP_PARITY_PASS", rr.stdout)
                total = len(re.findall(r"BITEXACT ", rr.stdout))
                self.assertGreaterEqual(total, 30)
                self.assertEqual(len(re.findall(r"bitdiff=0/", rr.stdout)), total, rr.stdout)
                self.assertEqual(len(re.findall(r"^ORACLE ", rr.stdout, re.M)), 3)

if __name__ == "__main__":
    unittest.main()
