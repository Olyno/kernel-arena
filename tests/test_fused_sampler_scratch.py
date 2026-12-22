"""Scratch proof and stream-isolation suite for the fused sampler backends.

Covers the shared-global ban, file-size caps, workspace byte arithmetic,
identifier hygiene, the C99 CPU oracle contract, and — on CUDA hosts — real
SM121 multi-stream overlap, graph capture/replay and guard-region canaries.
"""
import ctypes
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "algorithms" / "sampling" / "fused_sampler" / "backends" / "cuda_sm121"
CPU_SRC = ROOT / "algorithms" / "sampling" / "fused_sampler" / "backends" / "cpu" / "champion.c"
STRICT_PTX = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
NVCC = shutil.which("nvcc")
K_SPLITS, K_MAX_K, ROW_CAP, ALIGN = 24, 64, 64, 256
TARGET, VERIFY, FALLBACK = (64, 196608), (16, 4096), [(65, 4096), (1, 252), (8, 196612), (4, 4095)]
_FORBIDDEN = (re.compile("U" "30L19"), re.compile("W" "255"),
              re.compile(r"\b" "m" "si" r"\b", re.IGNORECASE),
              re.compile(r"\b" "gx" "10" r"\b", re.IGNORECASE))


def _which(names):
    return next((found for found in map(shutil.which, names) if found), None)


def _backend_files():
    return sorted(p for p in BACKEND.rglob("*") if p.is_file())


def _align256(v):
    return (v + ALIGN - 1) & ~(ALIGN - 1)


def _single_path(rows, vocab):
    return 1 <= rows <= ROW_CAP and vocab % 4 == 0 and 256 <= vocab <= 196608


def _mirror(rows):
    cand = rows * K_SPLITS * K_MAX_K * 4
    off_maxv = _align256(cand)
    off_maxid = off_maxv + _align256(rows * K_SPLITS * 4)
    off_done = off_maxid + _align256(rows * K_SPLITS * 4)
    return cand, off_maxv, off_maxid, off_done, off_done + rows * 4


class TestFusedSamplerGuards(unittest.TestCase):
    """Static contract: no shared scratch, size caps, byte layout, hygiene."""

    def test_zero_shared_mutable_scratch_globals(self):
        banned = ("g" + "_cand_val", "g" + "_split_max_", "g" + "_row_done")
        const_like = re.compile(r"\b(const|constexpr)\b")
        for path in _backend_files():
            for line_no, line in enumerate(path.read_text().splitlines(), 1):
                stripped = line.rstrip()
                shared = any(token in line for token in banned)
                decl = stripped.startswith(("static", "__device__"))
                mutable = decl and stripped.endswith(";") and "(" not in stripped \
                    and not const_like.search(stripped)
                self.assertFalse(shared or mutable,
                                 msg=f"{path.name}:{line_no} shared or mutable scratch")

    def test_backend_and_suite_file_sizes(self):
        for path in _backend_files():
            lines = len(path.read_text().splitlines())
            self.assertLessEqual(lines, 400, msg=f"{path.name} is {lines} lines")
        self.assertLessEqual(len(Path(__file__).read_text().splitlines()), 380)

    def test_workspace_byte_arithmetic(self):
        for rows, _ in (TARGET, VERIFY):
            cand, off_maxv, off_maxid, off_done, used = _mirror(rows)
            self.assertGreaterEqual(off_maxid - off_maxv, rows * K_SPLITS * 4)
            self.assertGreaterEqual(off_done - off_maxid, rows * K_SPLITS * 4)
            self.assertEqual(used - off_done, rows * 4)
            for off in (off_maxv, off_maxid, off_done):
                self.assertEqual(off % ALIGN, 0, msg="sub-region starts must be 256-aligned")
            self.assertTrue(off_maxv >= cand and 0 <= _align256(used) - used < ALIGN)
        for rows, vocab in FALLBACK:
            self.assertFalse(_single_path(rows, vocab), msg=f"({rows}, {vocab}) must be fallback")

    def test_no_forbidden_identifiers(self):
        for path in _backend_files() + [Path(__file__)]:
            text = path.read_text()
            for pat in _FORBIDDEN:
                self.assertIsNone(pat.search(text), msg=f"{path.name} flags {pat.pattern}")

    def test_header_matches_reference_layout(self):
        cxx = _which(["c++", "g++", "clang++"])
        if not cxx:
            self.skipTest("no C++ compiler for the header cross-check")
        with tempfile.TemporaryDirectory() as tmp:
            harness, exe = Path(tmp) / "h.cpp", Path(tmp) / "h"
            harness.write_text(_HARNESS)
            subprocess.run([cxx, "-std=c++17", "-x", "c++", str(harness),
                            f"-I{BACKEND}", "-o", str(exe)], check=True, timeout=180)
            out = subprocess.run([str(exe)], capture_output=True, text=True,
                                 check=True, timeout=60).stdout
        seen = [0, 0]
        for line in out.splitlines():
            parts = [int(p) for p in line.split()[1:]]
            if line.startswith("L"):
                rows, vocab, o_v, o_i, o_d, used, res = parts
                cand, m_v, m_i, m_d, m_used = _mirror(rows)
                self.assertEqual((o_v, o_i, o_d, used), (m_v, m_i, m_d, m_used))
                self.assertEqual(res, _align256(used) if _single_path(rows, vocab) else 0)
                self.assertTrue(o_v % ALIGN == 0 and o_v >= cand
                                and (res == 0 or 0 <= res - used < ALIGN))
                seen[0] += 1
            elif line.startswith("S"):
                self.assertEqual(bool(parts[2]), _single_path(parts[0], parts[1]))
                seen[1] += 1
        self.assertTrue(seen[0] >= 5 and seen[1] >= 7, msg=f"harness lines {seen}")


_HARNESS = r"""
#define __host__
#define __device__
#include "fused_sampler_workspace.cuh"
#include <cstdio>
int main() {
  const int rows[] = {1, 16, 40, 64, 65, 64};
  const int vocs[] = {4096, 4096, 4096, 196608, 4096, 196612};
  for (int i = 0; i < 6; ++i) {
    int r = rows[i], v = vocs[i];
    printf("L %d %d %zu %zu %zu %zu %llu\n", r, v, (size_t)fs::fs_ws_off_maxv(r),
           (size_t)fs::fs_ws_off_maxid(r), (size_t)fs::fs_ws_off_done(r),
           (size_t)fs::fs_ws_used(r), fs::fs_ws_bytes(r, v));
  }
  const int s[][2] = {{0,1024},{1,1024},{64,196608},{65,196608},{64,196612},
                      {64,252},{1,256},{64,258}};
  for (auto &p : s) printf("S %d %d %d\n", p[0], p[1], fs::fs_single_path(p[0], p[1]) ? 1 : 0);
  return 0;
}
"""


def _expected(logits, vocab, top_k, temp):
    cap, inv = min(top_k, K_MAX_K), (1.0 / temp) if temp > 0.0 else 1.0
    used, scaled, top_id = [False] * vocab, [], 0
    for k in range(cap):
        best_i, best_v = 0, -1e300
        for v in range(vocab):
            if not used[v] and logits[v] > best_v:
                best_v, best_i = logits[v], v
        used[best_i] = True
        scaled.append(best_v * inv)
        if k == 0:
            top_id = best_i
    exps = [math.exp(t - scaled[0]) for t in scaled]
    return top_id, exps[0] / sum(exps)


class TestCpuOracleRegressions(unittest.TestCase):
    """The compiled C99 champion must match the reference contract exactly."""

    @classmethod
    def setUpClass(cls):
        cc = _which(["cc", "gcc", "clang"])
        if not cc:
            raise unittest.SkipTest("no C compiler available")
        cls._tmp = tempfile.TemporaryDirectory()
        lib = Path(cls._tmp.name) / "lib_fused_cpu.so"
        subprocess.run([cc, "-O2", "-std=c99", "-shared", "-fPIC", "-lm",
                        str(CPU_SRC), "-o", str(lib)], check=True, timeout=180)
        cls._lib = ctypes.CDLL(str(lib))
        cls._lib.fused_sampler_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                               ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run(self, rows, vocab, top_k, temp, logits):
        in_buf = (ctypes.c_float * len(logits))(*logits)
        out_buf = (ctypes.c_float * (rows * 2))()
        self._lib.fused_sampler_run(rows, vocab, top_k, ctypes.c_float(temp), in_buf, out_buf)
        return [(out_buf[2 * r], out_buf[2 * r + 1]) for r in range(rows)]

    def _check_row(self, row, vocab, top_k, temp):
        got = self._run(1, vocab, top_k, temp, row)[0]
        want_id, want_p = _expected(row, vocab, top_k, temp)
        self.assertEqual(int(got[0]), want_id)
        self.assertLess(abs(got[1] - want_p), 1e-4 * max(want_p, 1e-6))

    def test_random_vocabularies(self):
        for rows, vocab, top_k, temp, seed in (
                (1, 256, 1, 0.5, 1), (3, 1024, 8, 1.0, 2),
                (8, 4096, 64, 0.7, 3), (5, 32000, 32, 1.7, 4)):
            gen = random.Random(seed)
            flat = array("f", (gen.gauss(0.0, 1.0) for _ in range(rows * vocab)))
            pairs = self._run(rows, vocab, top_k, temp, flat)
            for r in range(rows):
                want_id, want_p = _expected(flat[r * vocab:(r + 1) * vocab], vocab, top_k, temp)
                self.assertEqual(int(pairs[r][0]), want_id, msg=f"{vocab}k{top_k}r{r}")
                self.assertLess(abs(pairs[r][1] - want_p), 1e-4 * max(want_p, 1e-6))

    def test_ties(self):
        self._check_row([2.0] * 512, 512, 8, 1.0)
        tied = [0.5 * v for v in range(256)]; tied[5] = tied[9] = 900.0
        self._check_row(tied, 256, 4, 1.0)
        triple = [0.25 * v for v in range(512)]
        triple[2] = triple[100] = triple[101] = 777.0
        self._check_row(triple, 512, 8, 1.0)
        self.assertAlmostEqual(self._run(1, 512, 8, 1.0, triple)[0][1], 1.0 / 3.0, delta=1e-5)

    def test_overlapping_final_reductions(self):
        shared = [1.5 * (v % 97) for v in range(512)]
        pairs = self._run(3, 512, 16, 1.0, array("f", shared * 3))
        want_id, want_p = _expected(shared, 512, 16, 1.0)
        for r in (0, 1, 2):
            self.assertEqual(int(pairs[r][0]), want_id)
            self.assertLess(abs(pairs[r][1] - want_p), 1e-4 * want_p)
        dup = [0.0] * 256
        for idx in (7, 33, 200):
            dup[idx] = 5.0
        self._check_row(dup, 256, 4, 0.5)

    def test_temperature_and_cap_edges(self):
        gen = random.Random(9)
        row = list(array("f", (gen.gauss(0.0, 2.0) for _ in range(1024))))
        for temp in (0.01, 0.5, 1.0, 2.0):
            self._check_row(row, 1024, 16, temp)
        runs = [self._run(1, 1024, 16, t, row) for t in (0.0, -3.0, 1.0)]
        self.assertEqual([runs[0]] * 3, runs)
        flat = array("f", (gen.gauss(0.0, 1.0) for _ in range(2 * 256)))
        self.assertEqual(self._run(2, 256, 64, 1.0, flat), self._run(2, 256, 100, 1.0, flat))


_DRIVER = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
extern "C" void fused_sampler_workspace_requirement(int, int, unsigned long long*, unsigned*);
extern "C" int fused_sampler_launch_ws(int, int, int, float, const float*, float*, void*, unsigned long long, cudaStream_t);
static unsigned long long g_seed = 88172645463325252ull;
static double rnd(void) { g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17; return (double)(g_seed >> 11) * 0x1.0p-53; }
static void fail(const char* m) { printf("DRIVER_FAIL %s\n", m); exit(1); }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("DRIVER_FAIL %s %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
struct Shape { int rows, vocab, k; float temp; };
struct Ctx { Shape s; float *din, *dout; char* ws; void* raw; unsigned long long bytes; long long* ids; double* pr; };
static void fill(float* p, size_t n) { for (size_t i = 0; i < n; ++i) p[i] = (float)(rnd() - 0.5) * 8.0f; }
static void scan(const unsigned char* h, size_t lo, size_t hi, const char* tag) { for (size_t i = lo; i < hi; ++i) if (h[i] != 0xA5) fail(tag); }
static void oracle(const Shape& s, const float* in, long long* ids, double* pr) {
  int cap = s.k < 64 ? s.k : 64; double inv = s.temp > 0.0f ? 1.0 / (double)s.temp : 1.0;
  unsigned char* used = (unsigned char*)calloc((size_t)s.vocab, 1u);
  for (int r = 0; r < s.rows; ++r) {
    memset(used, 0, (size_t)s.vocab); const float* row = in + (size_t)r * s.vocab; double tv[64];
    for (int i = 0; i < cap; ++i) {
      int bi = 0; double bv = -1e300;
      for (int v = 0; v < s.vocab; ++v) if (!used[v] && (double)row[v] > bv) { bv = (double)row[v]; bi = v; }
      used[bi] = 1u; tv[i] = bv * inv; ids[(size_t)r * 64 + i] = bi;
    }
    double sum = 0.0; for (int i = 0; i < cap; ++i) sum += exp(tv[i] - tv[0]); pr[(size_t)r * 64] = 1.0 / sum;
  }
  free(used);
}
static void setup(Ctx& c, int rows, int vocab, int k, float temp) {
  c.s = {rows, vocab, k, temp}; size_t n = (size_t)rows * (size_t)vocab;
  float* hin = (float*)malloc(n * 4u); fill(hin, n);
  c.ids = (long long*)malloc((size_t)rows * 64u * 8u); c.pr = (double*)malloc((size_t)rows * 64u * 8u);
  oracle(c.s, hin, c.ids, c.pr);
  unsigned al = 0; fused_sampler_workspace_requirement(rows, vocab, &c.bytes, &al);
  if (c.bytes == 0ull || al != 256u) fail("requirement");
  CK(cudaMalloc((void**)&c.din, n * 4u)); CK(cudaMemcpy(c.din, hin, n * 4u, cudaMemcpyHostToDevice));
  CK(cudaMalloc((void**)&c.dout, (size_t)rows * 8u)); CK(cudaMalloc(&c.raw, c.bytes + 1024ull));
  c.ws = (char*)((((uintptr_t)c.raw) + 512ull + 255ull) & ~(uintptr_t)255ull);
  CK(cudaMemset(c.ws, 0, c.bytes)); free(hin);
}
static int launch(Ctx& c, cudaStream_t st) { return fused_sampler_launch_ws(c.s.rows, c.s.vocab, c.s.k, c.s.temp, c.din, c.dout, c.ws, c.bytes, st); }
static void verify(Ctx& c, const char* tag) {
  float h[128]; CK(cudaMemcpy(h, c.dout, (size_t)c.s.rows * 8u, cudaMemcpyDeviceToHost));
  for (int r = 0; r < c.s.rows; ++r) {
    long long id = (long long)h[2 * r]; double got = h[2 * r + 1], want = c.pr[(size_t)r * 64];
    if (id != c.ids[(size_t)r * 64] || fabs(got - want) > 1e-3 * want + 1e-5) { printf("DRIVER_FAIL %s row %d got (%lld, %.8f) want (%lld, %.8f)\n", tag, r, id, got, c.ids[(size_t)r * 64], want); exit(1); }
  }
}
int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "isolation";
  cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2));
  if (strcmp(mode, "isolation") == 0) {
    Ctx a, b; setup(a, 64, 12288, 8, 0.7f); setup(b, 40, 2048, 32, 1.3f);
    for (int it = 0; it < 32; ++it)
      if (it & 1) { if (launch(b, s2) || launch(a, s1)) fail("rc"); }
      else { if (launch(a, s1) || launch(b, s2)) fail("rc"); }
    CK(cudaDeviceSynchronize()); verify(a, "isoA"); verify(b, "isoB");
    printf("ISOLATION_OK\n"); return 0;
  }
  if (strcmp(mode, "graphs") == 0) {
    Ctx a, b; setup(a, 24, 8192, 16, 0.5f); setup(b, 30, 4096, 4, 1.0f);
    if (launch(a, s1) || launch(b, s2)) fail("warm");
    CK(cudaDeviceSynchronize());
    cudaGraph_t g1, g2; cudaGraphExec_t e1, e2;
    CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeThreadLocal)); if (launch(a, s1)) fail("capA"); CK(cudaStreamEndCapture(s1, &g1));
    CK(cudaStreamBeginCapture(s2, cudaStreamCaptureModeThreadLocal)); if (launch(b, s2)) fail("capB"); CK(cudaStreamEndCapture(s2, &g2));
    CK(cudaGraphInstantiate(&e1, g1, 0)); CK(cudaGraphInstantiate(&e2, g2, 0));
    for (int it = 0; it < 8; ++it) { CK(cudaGraphLaunch(e1, s1)); CK(cudaGraphLaunch(e2, s2)); }
    CK(cudaDeviceSynchronize()); verify(a, "graphA"); verify(b, "graphB");
    printf("GRAPHS_OK\n"); return 0;
  }
  if (strcmp(mode, "canary") == 0) {
    Ctx a; setup(a, 12, 4096, 8, 1.0f);
    size_t total = (size_t)a.bytes + 1024ull, off = (size_t)((uintptr_t)a.ws - (uintptr_t)a.raw);
    CK(cudaMemset(a.raw, 0xA5, total)); CK(cudaMemset(a.ws, 0, a.bytes));
    if (launch(a, s1)) fail("canaryLaunch");
    CK(cudaDeviceSynchronize());
    unsigned char* h = (unsigned char*)malloc(total);
    CK(cudaMemcpy(h, a.raw, total, cudaMemcpyDeviceToHost));
    scan(h, 0, off, "canaryLeft"); scan(h, off + a.bytes, total, "canaryRight"); verify(a, "canaryOut");
    Shape f = {65, 4096, 8, 1.0f}; unsigned long long fb = 9ull;
    fused_sampler_workspace_requirement(f.rows, f.vocab, &fb, nullptr);
    if (fb != 0ull) fail("fallbackBytes");
    size_t fn = 65ull * 4096ull; float* fin = (float*)malloc(fn * 4ull); fill(fin, fn);
    float *fdin, *fdout; void* fbuf;
    CK(cudaMalloc((void**)&fdin, fn * 4ull)); CK(cudaMemcpy(fdin, fin, fn * 4ull, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**)&fdout, 65ull * 8ull)); CK(cudaMalloc(&fbuf, 8192ull)); CK(cudaMemset(fbuf, 0xA5, 8192ull));
    if (fused_sampler_launch_ws(f.rows, f.vocab, f.k, f.temp, fdin, fdout, fbuf, 0ull, s1)) fail("fallbackRc");
    if (fused_sampler_launch_ws(f.rows, f.vocab, f.k, f.temp, fdin, fdout, nullptr, 0ull, s2)) fail("fallbackNull");
    CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h, fbuf, 8192ull, cudaMemcpyDeviceToHost));
    scan(h, 0, 8192ull, "fallbackTouchedScratch");
    printf("CANARY_OK\n"); return 0;
  }
  fail("usage"); return 2;
}
"""

_SPILL = re.compile(r"spill\s+[1-9][0-9]*\s+bytes")

@unittest.skipUnless(NVCC, "nvcc not found: host has no CUDA toolchain")
class TestSM121StreamIsolation(unittest.TestCase):
    """Real SM121 evidence: overlap, graphs, canaries, strict-PTX build."""
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        src = Path(cls._tmp.name) / "fs_iso_driver.cu"; src.write_text(_DRIVER)
        exe = Path(cls._tmp.name) / "fs_iso_driver"
        build = subprocess.run([NVCC, "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v", str(src), str(BACKEND / "champion.cu"), "-o", str(exe)], capture_output=True, text=True, timeout=1200)
        if build.returncode != 0:
            raise AssertionError("backend build failed:\n" + build.stderr[-4000:])
        if STRICT_PTX and (m := _SPILL.search(build.stderr)):
            raise AssertionError(f"strict PTX: ptxas reports '{m.group(0)}'")
        cls._exe = str(exe)
    @classmethod
    def tearDownClass(cls): cls._tmp.cleanup()
    def _drive(self, mode, token):
        run = subprocess.run([self._exe, mode], capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, msg=run.stdout + run.stderr)
        self.assertIn(token, run.stdout)
    def test_multi_stream_isolation(self): self._drive("isolation", "ISOLATION_OK")
    def test_graph_capture_replay(self): self._drive("graphs", "GRAPHS_OK")
    def test_guard_region_canaries(self): self._drive("canary", "CANARY_OK")

if __name__ == "__main__": unittest.main()
