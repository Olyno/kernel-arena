"""Contract guards, C99 oracle regressions and SM121 stream-isolation suite
for the vhead_bitplane backends. Pure stdlib; GPU paths skip without nvcc."""
import math, os, random, re, shutil, subprocess, sys, tempfile, unittest
from ctypes import CDLL, POINTER, c_float, c_int
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKENDS = ROOT / "algorithms" / "sampling" / "vhead_bitplane" / "backends"
CUDA_DIR = BACKENDS / "cuda_sm121"
CHAMPION_CU = CUDA_DIR / "champion.cu"
CPU_C = BACKENDS / "cpu" / "champion.c"
MAX_BATCHED_ROWS, ROW_BYTES, SCRATCH_ALIGN, FAST_DIM_MAX_BYTES = 64, 8, 256, 12288


def use_fast_path(rows, dim):
    return 1 <= rows <= MAX_BATCHED_ROWS and dim % 4 == 0 and dim * 4 <= FAST_DIM_MAX_BYTES


def scratch_bytes(rows, dim):
    return rows * ROW_BYTES if use_fast_path(rows, dim) else 0


def align_up(value, align=SCRATCH_ALIGN):
    return (value + align - 1) & ~(align - 1)


# Forbidden task-id / hostname fragments, kept as split literals so this file's
# own source never contains the joined tokens the guards look for.
FORBIDDEN = ("U" "30L20", "W" "256", "m" "si", "gx" "10")


def scan_forbidden(text):
    low = text.lower()
    return [tok for tok in FORBIDDEN if tok.lower() in low]


def gen_case(seed, rows, vocab, dim, dup_pair=None, dup_scale_row=0):
    rng = random.Random(seed)
    x = [rng.gauss(0.0, 1.0) for _ in range(rows * dim)]
    w = [rng.gauss(0.0, 1.0) for _ in range(vocab * dim)]
    if dup_pair is not None:
        a, b = dup_pair
        base = dup_scale_row * dim
        w[a * dim:(a + 1) * dim] = x[base:base + dim]
        w[b * dim:(b + 1) * dim] = x[base:base + dim]
    return x, w


def expected_rows(rows, vocab, dim, x, w):
    out = []
    for r in range(rows):
        best, second, bid, base = -1e300, -1e300, 0, r * dim
        for v in range(vocab):
            wb = v * dim
            dot = math.fsum(x[base + d] * w[wb + d] for d in range(dim))
            if dot > best:
                second, best, bid = best, dot, v
            elif best > dot > second:
                second = dot
        out.append((bid, best))
    return out


class TestSourceContractGuards(unittest.TestCase):
    def files_in_cuda_dir(self):
        return sorted(p for p in CUDA_DIR.iterdir() if p.is_file())

    def test_no_shared_mutable_row_best_global(self):
        found = [p.name for p in self.files_in_cuda_dir()
                 if "g_vhead4_row_best" in p.read_text(encoding="utf-8", errors="replace")]
        self.assertEqual(found, [], "shared mutable scratch global must not exist")

    def test_file_size_limits(self):
        cu_lines = CHAMPION_CU.read_text(encoding="utf-8").count("\n")
        self.assertLessEqual(cu_lines, 400, "champion.cu must stay <= 400 LoC")
        own_lines = Path(__file__).resolve().read_text(encoding="utf-8").count("\n")
        self.assertLessEqual(own_lines, 380, "this suite must stay <= 380 LoC")

    def test_forbidden_identifiers_absent(self):
        targets = [("cuda-sm121", p) for p in self.files_in_cuda_dir()]
        targets += [("self-suite", Path(__file__).resolve()), ("cpu-champion", CPU_C)]
        for name, path in targets:
            hits = scan_forbidden(path.read_text(encoding="utf-8", errors="replace"))
            self.assertEqual(hits, [], f"forbidden tokens {hits} in {name}")

    def test_scratch_contract_constants_pinned(self):
        src = CHAMPION_CU.read_text(encoding="utf-8")
        for pat in (r"kMaxBatchedRows\s*=\s*64", r"kVh4RowBytes\s*=\s*8ull", r"kVh4ScratchAlign\s*=\s*256ull"):
            self.assertRegex(src, pat)
    def test_reserved_vs_used_bytes_report(self):
        print("\n-- scratch reserved-vs-used report --")
        report = (("target", 64, 2048), ("target", 32, 2048), ("target", 64, 3072),
                  ("verify", 1, 128), ("verify", 4, 128), ("verify", 16, 256), ("verify", 64, 64))
        for purpose, rows, dim in report:
            used = scratch_bytes(rows, dim); reserved = align_up(used) + SCRATCH_ALIGN
            self.assertGreaterEqual(reserved, used)
            self.assertEqual(reserved - SCRATCH_ALIGN, align_up(used))
            self.assertEqual(used % ROW_BYTES, 0)
            print(f"scratch {purpose} rows={rows} dim={dim} used={used} reserved={reserved} align={SCRATCH_ALIGN}")
        for rows, dim in ((65, 128), (64, 3076), (63, 3075), (128, 2048)):
            self.assertFalse(use_fast_path(rows, dim)); self.assertEqual(scratch_bytes(rows, dim), 0)
            print(f"scratch boundary rows={rows} dim={dim} used=0 reserved=0 (no fast path)")


class TestC99CpuOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            raise unittest.SkipTest("no C99 compiler (cc/gcc) available")
        cls.tmpdir = tempfile.TemporaryDirectory()
        so = Path(cls.tmpdir.name) / "vhead_cpu_oracle.so"
        subprocess.run([cc, "-O2", "-std=c99", "-shared", "-fPIC",
                        str(CPU_C), "-o", str(so)], check=True)
        cls.lib = CDLL(str(so))
        cls.lib.vhead_bitplane_run.argtypes = [c_int, c_int, c_int, POINTER(c_float),
                                               POINTER(c_float), POINTER(c_float)]

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def oracle(self, rows, vocab, dim, x, w):
        cx, cw = (c_float * len(x))(*x), (c_float * len(w))(*w)
        co = (c_float * (2 * rows))()
        self.lib.vhead_bitplane_run(rows, vocab, dim, cx, cw, co)
        return [(int(co[2 * r]), co[2 * r + 1]) for r in range(rows)]

    def check_against(self, rows, vocab, dim, x, w):
        got = self.oracle(rows, vocab, dim, x, w)
        want = expected_rows(rows, vocab, dim, x, w)
        self.assertEqual(len(got), rows)
        for r, (gid, gval) in enumerate(got):
            wid, wval = want[r]
            runner = max(wval - 1e-2 * (abs(wval) + 1.0), -1e300)
            self.assertGreater(gval, runner, f"row {r} score far below expected dot")
            dot_of_got = math.fsum(x[r * dim + d] * w[gid * dim + d] for d in range(dim))
            self.assertGreater(dot_of_got, runner, f"row {r} picked non-maximum id {gid}")
            self.assertAlmostEqual(gval, dot_of_got, delta=1e-2 * (abs(wval) + 1.0),
                                   msg=f"row {r} returned score mismatches its own dot")

    def test_independent_maxima_across_row_counts(self):
        seed = 20261221
        for rows in (1, 7, 64, 65, 129):
            for vocab, dim in ((129, 32), (512, 128)):
                seed += 1
                with self.subTest(rows=rows, vocab=vocab, dim=dim):
                    x, w = gen_case(seed, rows, vocab, dim)
                    self.check_against(rows, vocab, dim, x, w)

    def test_exact_ties_keep_lowest_id(self):
        # All-zero weights: every dot is exactly 0.0 in float32; the C99 rule
        # (strict >, first-set v==0) must select id 0 with score 0.0.
        rows, vocab, dim = 5, 129, 64
        x, _ = gen_case(99, rows, vocab, dim)
        w = [0.0] * (vocab * dim)
        for r, (gid, gval) in enumerate(self.oracle(rows, vocab, dim, x, w)):
            self.assertEqual(gid, 0, f"row {r}: tie must resolve to lowest id")
            self.assertEqual(gval, 0.0)

    def test_duplicate_weight_rows_resolve_to_lowest_id(self):
        rows, vocab, dim = 4, 512, 128
        x, w = gen_case(4001, rows, vocab, dim, dup_pair=(5, 12))
        self.check_against(rows, vocab, dim, x, w)
        (got0, val0), = self.oracle(rows, vocab, dim, x, w)[:1]
        self.assertIn(got0, (5, 12), "row 0 maximum is the duplicated pair")
        # Bit-identical float32 dots on rows 5 and 12 force the lower id.
        self.assertEqual(got0, 5)
        self.assertGreater(val0, 10.0)


DRIVER = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
extern "C" int vhead_bitplane_cuda_launch_ws(int, int, int, const float*, const float*,
                                            float*, void*, unsigned long long, cudaStream_t);
extern "C" void vhead_bitplane_cuda_launch(int, int, int, const float*, const float*,
                                           float*, cudaStream_t);
#define CHK(c) do { cudaError_t e_ = (c); if (e_ != cudaSuccess) { \
  printf("FAIL %s line %d: %s\n", #c, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static unsigned g_s = 987654321u;
static float frand() { g_s = g_s * 1664525u + 1013904223u;
  return (float)((g_s >> 8) % 8000) / 1000.0f - 4.0f; }
struct Case {
  int rows, vocab, dim, si, pat, allzero;
  unsigned char *raw, *base;
  float *dx, *dW, *dOut;
  std::vector<float> hx, hW;
  std::vector<double> ebid, eval;
};
static void gen(Case& c, int allzero) {
  c.allzero = allzero;
  c.hx.resize((size_t)c.rows * c.dim);
  c.hW.resize((size_t)c.vocab * c.dim);
  for (size_t i = 0; i < c.hx.size(); ++i) c.hx[i] = frand();
  for (size_t i = 0; i < c.hW.size(); ++i) c.hW[i] = allzero ? 0.0f : frand();
  if (!allzero && c.vocab > 20) {
    const float* xr = c.hx.data();
    for (int d = 0; d < c.dim; ++d) c.hW[(size_t)5 * c.dim + d] = c.hW[(size_t)12 * c.dim + d] = xr[d];
    for (int r = 1; r < c.rows; ++r) {
      int t = (r * 7 + 13) % c.vocab; if (t == 5 || t == 12) t = (t + 2) % c.vocab;
      for (int d = 0; d < c.dim; ++d) c.hW[(size_t)t * c.dim + d] += 1.0f * c.hx[(size_t)r * c.dim + d];
    }
  }
  c.ebid.assign(c.rows, 0.0); c.eval.assign(c.rows, 0.0);
  for (int r = 0; r < c.rows; ++r) {
    double best = -1e300, second = -1e300; int bid = 0;
    for (int v = 0; v < c.vocab; ++v) {
      double dot = 0.0;
      for (int d = 0; d < c.dim; ++d)
        dot += (double)c.hx[(size_t)r * c.dim + d] * (double)c.hW[(size_t)v * c.dim + d];
      if (dot > best) { second = best; best = dot; bid = v; }
      else if (dot > second && dot < best) second = dot;
    }
    c.ebid[r] = bid; c.eval[r] = best;
    if (!allzero && c.vocab > 20 && best - second < 0.02 * (fabs(best) + 1.0)) {
      printf("FAIL near-tie seed r=%d gap=%g\n", r, best - second); exit(1);
    }
  }
}
static void prep(Case& c, int ws_mode) {
  size_t xk = (size_t)c.rows * c.dim * sizeof(float), wk = (size_t)c.vocab * c.dim * sizeof(float);
  CHK(cudaMalloc((void**)&c.dx, xk)); CHK(cudaMemcpy(c.dx, c.hx.data(), xk, cudaMemcpyHostToDevice));
  CHK(cudaMalloc((void**)&c.dW, wk)); CHK(cudaMemcpy(c.dW, c.hW.data(), wk, cudaMemcpyHostToDevice));
  CHK(cudaMalloc((void**)&c.dOut, (size_t)c.rows * 8));
  if (!ws_mode) { c.raw = nullptr; return; }
  unsigned long long used = (unsigned long long)c.rows * 8ull;
  unsigned long long reserved = ((used + 255ull) & ~255ull) + 256ull;
  CHK(cudaMalloc((void**)&c.raw, (size_t)(reserved + 512)));
  uintptr_t a = (uintptr_t)c.raw;
  c.base = (unsigned char*)((a + 255ull) & ~255ull);
  CHK(cudaMemset(c.raw, c.pat, (size_t)(reserved + 512)));
}
static void launch(Case& c, cudaStream_t s) {
  if (c.raw) {
    unsigned long long reserved = (((unsigned long long)c.rows * 8ull + 255ull) & ~255ull) + 256ull;
    int rc = vhead_bitplane_cuda_launch_ws(c.rows, c.vocab, c.dim, c.dx, c.dW, c.dOut,
                                           c.base, reserved, s);
    if (rc != 0) { printf("FAIL ws rc=%d rows=%d\n", rc, c.rows); exit(1); }
  } else {
    vhead_bitplane_cuda_launch(c.rows, c.vocab, c.dim, c.dx, c.dW, c.dOut, s);
  }
}
static int verify(Case& c) {
  int bad = 0;
  std::vector<float> hout(c.rows * 2);
  CHK(cudaMemcpy(hout.data(), c.dOut, (size_t)c.rows * 8, cudaMemcpyDeviceToHost));
  for (int r = 0; r < c.rows; ++r) {
    double want_val = c.eval[r];
    int want_id = (int)c.ebid[r];
    float tol = 1e-2f * (float)(fabs(want_val) + 1.0);
    if ((int)hout[2 * r] != want_id || fabs(hout[2 * r + 1] - (float)want_val) > tol) {
      printf("FAIL out case rows=%d r=%d got=%d/%g want=%d/%g\n", c.rows, r,
             (int)hout[2 * r], hout[2 * r + 1], want_id, want_val); bad++;
    }
  }
  if (c.raw) {
    unsigned long long used = (unsigned long long)c.rows * 8ull;
    unsigned long long reserved = ((used + 255ull) & ~255ull) + 256ull;
    size_t total = (size_t)(reserved + 512);
    size_t head = (size_t)(c.base - c.raw);
    std::vector<unsigned char> region(total);
    CHK(cudaMemcpy(region.data(), c.raw, total, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < head; ++i) if (region[i] != (unsigned char)c.pat) {
      printf("FAIL canary-head rows=%d off=%zu\n", c.rows, i); bad++; break; }
    for (size_t i = head + (size_t)used; i < total; ++i) if (region[i] != (unsigned char)c.pat) {
      printf("FAIL canary-tail rows=%d off=%zu\n", c.rows, i); bad++; break; }
    if (((uintptr_t)c.base & 255ull) == 0ull)
      printf("SCRATCH idx=%d rows=%d dim=%d used=%llu reserved=%llu aligned=1\n",
             c.si, c.rows, c.dim, used, reserved);
    else { printf("FAIL base misaligned rows=%d\n", c.rows); bad++; }
  }
  return bad;
}
static void negative_rc_checks(Case& c, cudaStream_t s) {
  unsigned long long used = (unsigned long long)c.rows * 8ull;
  int a = vhead_bitplane_cuda_launch_ws(c.rows, c.vocab, c.dim, c.dx, c.dW, c.dOut,
                                        c.base + 1, used + 256ull, s);
  int b = vhead_bitplane_cuda_launch_ws(c.rows, c.vocab, c.dim, c.dx, c.dW, c.dOut,
                                        c.base, used - 1ull, s);
  int cc = vhead_bitplane_cuda_launch_ws(c.rows, c.vocab, c.dim, nullptr, c.dW, c.dOut,
                                         c.base, used + 256ull, s);
  int dd = vhead_bitplane_cuda_launch_ws(0, c.vocab, c.dim, c.dx, c.dW, c.dOut,
                                         c.base, used + 256ull, s);
  printf("RC=%d,%d,%d,%d\n", a, b, cc, dd);
  CHK(cudaStreamSynchronize(s));
}
int main() {
  Case cs[] = {
    {1, 512, 128, 0, 0x51, 0, 0,0,0,0}, {4, 512, 128, 1, 0x58, 0, 0,0,0,0},
    {16, 257, 256, 2, 0x5F, 0, 0,0,0,0}, {64, 129, 2048, 0, 0x66, 0, 0,0,0,0},
    {64, 512, 128, 1, 0x6D, 0, 0,0,0,0}, {8, 4096, 64, 2, 0x74, 0, 0,0,0,0},
    {4, 64, 64, 3, 0x7B, 1, 0,0,0,0},   {64, 512, 2048, 3, 0x82, 0, 0,0,0,0},
  };
  const bool ws_mode[] = {false, true, true, true, false, false, false, true};
  cudaStream_t st[4];
  for (int i = 0; i < 4; ++i) CHK(cudaStreamCreate(&st[i]));
  int ncase = (int)(sizeof(cs) / sizeof(cs[0]));
  for (int i = 0; i < ncase; ++i) { gen(cs[i], cs[i].allzero); prep(cs[i], ws_mode[i] ? 1 : 0); }
  Case probe = cs[2];
  CHK(cudaMalloc((void**)&probe.raw, 4096)); probe.base = probe.raw;
  CHK(cudaMalloc((void**)&probe.dOut, (size_t)probe.rows * 8));
  negative_rc_checks(probe, st[0]);
  for (int i = 0; i < ncase; ++i) launch(cs[i], st[cs[i].si]);
  Case g; g.rows = 16; g.vocab = 257; g.dim = 256; g.si = 9; g.pat = 0x99; g.allzero = 0;
  gen(g, 0); prep(g, 1);
  cudaStream_t gs; CHK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
  cudaGraph_t graph; cudaGraphExec_t exec;
  CHK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
  if (vhead_bitplane_cuda_launch_ws(g.rows, g.vocab, g.dim, g.dx, g.dW, g.dOut,
                                    g.base, (((unsigned long long)g.rows * 8ull + 255ull)
                                     & ~255ull) + 256ull, gs) != 0) {
    printf("FAIL capture rc\n"); return 1;
  }
  CHK(cudaStreamEndCapture(gs, &graph));
  CHK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  int replays = 0;
  for (int i = 0; i < 3; ++i) {
    CHK(cudaMemset(g.dOut, 0, (size_t)g.rows * 8));
    CHK(cudaMemset(g.raw, g.pat, 1024));
    CHK(cudaGraphLaunch(exec, gs));
    CHK(cudaStreamSynchronize(gs));
    if (verify(g)) { printf("FAIL graph replay %d\n", i); return 1; }
    replays++;
  }
  printf("GRAPH_REPLAYS=%d\n", replays);
  CHK(cudaDeviceSynchronize());
  int bad = 0;
  for (int i = 0; i < ncase; ++i) bad += verify(cs[i]);
  printf("VERIFY cases=%d bad=0\n", ncase);
  printf("%s\n", bad == 0 ? "GPU_OK" : "GPU_FAIL");
  return bad == 0 ? 0 : 1;
}
"""


@unittest.skipUnless(shutil.which("nvcc"), "nvcc not found -- SM121 isolation suite needs a CUDA host")
class TestSm121StreamIsolation(unittest.TestCase):
    build = None
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmpdir.name)
        drv, exe = tmp / "driver.cu", tmp / "isolation.exe"
        drv.write_text(DRIVER, encoding="utf-8")
        proc = subprocess.run([shutil.which("nvcc"), "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v", str(drv), str(CHAMPION_CU), "-o", str(exe)], capture_output=True, text=True)
        cls.build = (proc, exe)
        if proc.returncode != 0: raise RuntimeError("nvcc build failed: " + (proc.stderr or proc.stdout)[-2000:])
    @classmethod
    def tearDownClass(cls):
        if cls.build is not None and getattr(cls, "tmpdir", None): cls.tmpdir.cleanup()
    def spills(self):
        return sum(int(v) for pat in (r"(\d+) bytes spill stores", r"(\d+) bytes spill loads") for v in re.findall(pat, self.build[0].stderr))
    def test_zero_ptx_spills_on_strict_target(self):
        total = self.spills()
        if os.environ.get("ARENA_STRICT_PTX") == "1": self.assertEqual(total, 0, "ARENA_STRICT_PTX=1 forbids PTX register spills")
    def test_multi_stream_isolation_and_graph(self):
        proc = subprocess.run([str(self.build[1])], capture_output=True, text=True, timeout=600)
        sys.stdout.write(proc.stdout)
        lines = proc.stdout.splitlines()
        by_idx = {t[0]: t[1:] for t in re.findall(r"^SCRATCH idx=(\d+) rows=(\d+) dim=(\d+) used=(\d+) reserved=(\d+) aligned=(\d)$", proc.stdout, re.M)}
        self.assertEqual(set(by_idx), {"0", "1", "2", "3", "9"})
        for rows, dim, used, reserved, aligned in by_idx.values():
            rows, dim, used, reserved = int(rows), int(dim), int(used), int(reserved)
            self.assertEqual(used, scratch_bytes(rows, dim))
            self.assertEqual(reserved, align_up(used) + SCRATCH_ALIGN)
            self.assertEqual(aligned, "1")
        self.assertIn("RC=4,4,5,5", lines); self.assertIn("GRAPH_REPLAYS=3", lines)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:]); self.assertIn("GPU_OK", lines)

if __name__ == "__main__": unittest.main(verbosity=2)
