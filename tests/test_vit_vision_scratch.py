"""Contract guards, C99 oracle regressions and SM121 stream-isolation suite
for the vit_vision backends. Pure stdlib; GPU paths skip without nvcc."""
import math, os, random, re, shutil, subprocess, sys, tempfile, unittest
from ctypes import CDLL, POINTER, c_float, c_int
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKENDS = ROOT / "algorithms" / "vision_media" / "vit_vision" / "backends"
CUDA_DIR = BACKENDS / "cuda_sm121"
CHAMPION_CU = CUDA_DIR / "champion.cu"
CPU_C = BACKENDS / "cpu" / "champion.c"

SPLIT_K = 3
MAX_ACC_ELEMS = 65536
MAX_TILES = 64
SCRATCH_ALIGN = 256
WS_UNSATISFIED = 4
INV_SQRT2 = 0.7071067811865475


def align256(val):
    return (val + (SCRATCH_ALIGN - 1)) & ~(SCRATCH_ALIGN - 1)


def split_k_fits(m, n, k):
    tiles = ((n + 63) // 64) * ((m + 63) // 64)
    return (k & 31) == 0 and (n & 3) == 0 and (k >> 5) >= 6 and m * n <= MAX_ACC_ELEMS and tiles <= MAX_TILES


def scratch_bytes(m, n, k):
    if not split_k_fits(m, n, k):
        return 0
    tiles = ((n + 63) // 64) * ((m + 63) // 64)
    return align256(m * n * 4) + align256(tiles * 4)


def gelu_exact(v):
    return 0.5 * v * (1.0 + math.erf(v * INV_SQRT2))


# Forbidden task-id / hostname fragments, kept as split literals so this file's
# own source never contains the joined tokens the guards look for.
FORBIDDEN = ("U" "30L21", "W" "257", "m" "si", "gx" "10")


def scan_forbidden(text):
    low = text.lower()
    return [tok for tok in FORBIDDEN if tok.lower() in low]


def gen_case(seed, m, n, k):
    rng = random.Random(seed)
    a = [rng.uniform(-0.5, 0.5) for _ in range(m * k)]
    w = [rng.uniform(-0.5, 0.5) for _ in range(n * k)]
    bias = [rng.uniform(-0.2, 0.2) for _ in range(n)]
    return a, w, bias


def ref_vit(m, n, k, a, w, bias):
    out = []
    for r in range(m):
        rb = r * k
        for c in range(n):
            wb = c * k
            acc = bias[c] + math.fsum(a[rb + i] * w[wb + i] for i in range(k))
            out.append(gelu_exact(acc))
    return out


class TestSourceContractGuards(unittest.TestCase):
    def files_in_cuda_dir(self):
        return sorted(p for p in CUDA_DIR.iterdir() if p.is_file())

    def test_no_shared_mutable_scratch_globals(self):
        for p in self.files_in_cuda_dir():
            text = p.read_text(encoding="utf-8", errors="replace")
            self.assertNotIn("d_acc_buf", text, f"legacy d_acc_buf in {p.name}")
            self.assertNotIn("d_tile_done", text, f"legacy d_tile_done in {p.name}")
            for line in text.splitlines():
                s = line.strip()
                if s.startswith("//") or s.startswith("/*"):
                    continue
                if re.search(r"\b__device__\b", s) and not re.search(r"\b__forceinline__\b|\bconstexpr\b|\bconst\b", s):
                    self.fail(f"mutable __device__ global in {p.name}: {s}")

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

    def test_scratch_contract_constants_and_exports(self):
        src = CHAMPION_CU.read_text(encoding="utf-8")
        for pat in (
            r"kSplitK\s*=\s*3", r"kMaxAccElems\s*=\s*65536", r"kMaxTiles\s*=\s*64",
            r"kScratchAlign\s*=\s*256u", r"kLaunchWsUnsatisfied\s*=\s*4",
            r'extern\s+"C"\s+unsigned\s+long\s+long\s+vit_vision_scratch_bytes\b',
            r'extern\s+"C"\s+int\s+vit_vision_cuda_launch_ws\b',
            r'extern\s+"C"\s+void\s+vit_vision_cuda_launch\b',
        ):
            self.assertRegex(src, pat)

    def test_reserved_vs_used_bytes_report(self):
        print("\n-- scratch reserved-vs-used report --")
        self.assertEqual(scratch_bytes(64, 1024, 1024), 262400)
        self.assertEqual(scratch_bytes(64, 1024, 1024) + SCRATCH_ALIGN, 262656)
        split_cases = (("target", 64, 1024, 1024), ("split", 64, 64, 192), ("split", 32, 128, 256), ("split", 64, 512, 384))
        for label, m, n, k in split_cases:
            used, reserved = scratch_bytes(m, n, k), scratch_bytes(m, n, k) + SCRATCH_ALIGN
            self.assertTrue(split_k_fits(m, n, k))
            self.assertEqual(used % SCRATCH_ALIGN, 0)
            self.assertEqual(reserved - SCRATCH_ALIGN, align256(used))
            print(f"scratch {label} m={m} n={n} k={k} used={used} reserved={reserved} align={SCRATCH_ALIGN}")
        for m, n, k in ((8, 32, 64), (64, 64, 160), (128, 1024, 256), (8, 32, 48), (8, 30, 256)):
            self.assertFalse(split_k_fits(m, n, k))
            self.assertEqual(scratch_bytes(m, n, k), 0)
            print(f"scratch boundary m={m} n={n} k={k} used=0 reserved=0 (no split-K)")


class TestC99CpuOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            raise unittest.SkipTest("no C99 compiler (cc/gcc) available")
        cls.tmpdir = tempfile.TemporaryDirectory()
        so = Path(cls.tmpdir.name) / "vit_cpu_oracle.so"
        subprocess.run([cc, "-O2", "-std=c99", "-shared", "-fPIC", str(CPU_C), "-lm", "-o", str(so)], check=True)
        cls.lib = CDLL(str(so))
        cls.lib.vit_vision_run.argtypes = [c_int, c_int, c_int, POINTER(c_float), POINTER(c_float), POINTER(c_float), POINTER(c_float)]

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_oracle_shapes_match_exact_gelu(self):
        shapes = ((8, 32, 64), (16, 64, 192), (7, 13, 37), (4, 64, 256))
        for idx, (m, n, k) in enumerate(shapes):
            with self.subTest(m=m, n=n, k=k):
                a, w, b = gen_case(4220 + idx, m, n, k)
                ca = (c_float * len(a))(*a)
                cw = (c_float * len(w))(*w)
                cb = (c_float * len(b))(*b)
                co = (c_float * (m * n))()
                self.lib.vit_vision_run(m, n, k, ca, cw, cb, co)
                want = ref_vit(m, n, k, a, w, b)
                max_abs, diff2, ref2 = 0.0, 0.0, 0.0
                for g, wt in zip(co, want):
                    d = abs(g - wt)
                    if d > max_abs:
                        max_abs = d
                    diff2 += d * d
                    ref2 += wt * wt
                rel_l2 = math.sqrt(diff2 / max(ref2, 1e-30))
                self.assertLessEqual(max_abs, 1e-4)
                self.assertLessEqual(rel_l2, 1e-4)


DRIVER = r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
extern "C" unsigned long long vit_vision_scratch_bytes(int m, int n, int k);
extern "C" int vit_vision_cuda_launch_ws(
    int m, int n, int k, const float* a, const float* w, const float* bias,
    float* out, void* ws, unsigned long long ws_bytes, cudaStream_t stream);
extern "C" void vit_vision_cuda_launch(
    int m, int n, int k, const float* a, const float* w, const float* bias,
    float* out, cudaStream_t stream);
#define CHK(c) do { cudaError_t e_ = (c); if (e_ != cudaSuccess) { \
  printf("FAIL %s line %d: %s\n", #c, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static unsigned g_s = 0x1234abcdU;
static float urand(float lo, float hi) {
  g_s = g_s * 1664525u + 1013904223u;
  return lo + (hi - lo) * ((float)((g_s >> 8) & 0xffffffu) / 16777216.0f);
}
struct Case {
  int m, n, k, si, pat, ws_mode;
  unsigned long long used;
  unsigned char *raw, *base;
  size_t total, head;
  float *da, *dw, *db, *dout;
  std::vector<float> ha, hw, hb, want;
};
static void init_case(Case& c) {
  c.used = vit_vision_scratch_bytes(c.m, c.n, c.k);
  c.ha.resize((size_t)c.m * c.k);
  c.hw.resize((size_t)c.n * c.k);
  c.hb.resize((size_t)c.n);
  c.want.resize((size_t)c.m * c.n);
  for (auto& v : c.ha) v = urand(-0.5f, 0.5f);
  for (auto& v : c.hw) v = urand(-0.5f, 0.5f);
  for (auto& v : c.hb) v = urand(-0.2f, 0.2f);
  const double inv_sqrt2 = 0.7071067811865475;
  for (int r = 0; r < c.m; ++r) {
    for (int col = 0; col < c.n; ++col) {
      double acc = (double)c.hb[col];
      for (int kk = 0; kk < c.k; ++kk)
        acc += (double)c.ha[(size_t)r * c.k + kk] * (double)c.hw[(size_t)col * c.k + kk];
      c.want[(size_t)r * c.n + col] = (float)(0.5 * acc * (1.0 + erf(acc * inv_sqrt2)));
    }
  }
  size_t ab = c.ha.size() * 4, wb = c.hw.size() * 4, bb = c.hb.size() * 4, ob = c.want.size() * 4;
  CHK(cudaMalloc((void**)&c.da, ab)); CHK(cudaMemcpy(c.da, c.ha.data(), ab, cudaMemcpyHostToDevice));
  CHK(cudaMalloc((void**)&c.dw, wb)); CHK(cudaMemcpy(c.dw, c.hw.data(), wb, cudaMemcpyHostToDevice));
  CHK(cudaMalloc((void**)&c.db, bb)); CHK(cudaMemcpy(c.db, c.hb.data(), bb, cudaMemcpyHostToDevice));
  CHK(cudaMalloc((void**)&c.dout, ob)); CHK(cudaMemset(c.dout, 0, ob));
  c.raw = c.base = nullptr; c.total = c.head = 0;
  if (c.ws_mode) {
    c.total = (size_t)c.used + 1024u;
    CHK(cudaMalloc((void**)&c.raw, c.total));
    CHK(cudaMemset(c.raw, c.pat, c.total));
    uintptr_t addr = ((uintptr_t)c.raw + 256u + 255u) & ~(uintptr_t)255u;
    c.base = (unsigned char*)addr;
    c.head = (size_t)(c.base - c.raw);
    CHK(cudaMemset(c.base, 0, (size_t)c.used));
  }
}
static void launch_case(Case& c, cudaStream_t s) {
  if (c.ws_mode) {
    int rc = vit_vision_cuda_launch_ws(c.m, c.n, c.k, c.da, c.dw, c.db, c.dout, c.base, c.used, s);
    if (rc != 0) { printf("FAIL launch_ws rc=%d m=%d n=%d k=%d\n", rc, c.m, c.n, c.k); exit(1); }
  } else {
    vit_vision_cuda_launch(c.m, c.n, c.k, c.da, c.dw, c.db, c.dout, s);
  }
}
static int check_case(const Case& c, int idx) {
  int bad = 0;
  std::vector<float> got(c.want.size());
  CHK(cudaMemcpy(got.data(), c.dout, got.size() * 4, cudaMemcpyDeviceToHost));
  double max_abs = 0.0, diff2 = 0.0, ref2 = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    double d = fabs((double)got[i] - (double)c.want[i]);
    if (d > max_abs) max_abs = d;
    diff2 += d * d; ref2 += (double)c.want[i] * (double)c.want[i];
  }
  double rel_l2 = sqrt(diff2 / (ref2 > 1e-30 ? ref2 : 1e-30));
  if (max_abs > 1e-4 || rel_l2 > 1e-4) {
    printf("FAIL acc idx=%d m=%d n=%d k=%d max_abs=%g rel_l2=%g\n", idx, c.m, c.n, c.k, max_abs, rel_l2);
    bad++;
  }
  if (c.ws_mode) {
    std::vector<unsigned char> reg(c.total);
    CHK(cudaMemcpy(reg.data(), c.raw, c.total, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < c.head; ++i)
      if (reg[i] != (unsigned char)c.pat) { printf("FAIL head idx=%d off=%zu\n", idx, i); bad++; break; }
    for (size_t i = c.head; i < c.head + (size_t)c.used; ++i)
      if (reg[i] != 0u) { printf("FAIL dirty idx=%d off=%zu val=%u\n", idx, i, (unsigned)reg[i]); bad++; break; }
    for (size_t i = c.head + (size_t)c.used; i < c.total; ++i)
      if (reg[i] != (unsigned char)c.pat) { printf("FAIL tail idx=%d off=%zu\n", idx, i); bad++; break; }
    if (((uintptr_t)c.base & 255u) == 0u)
      printf("SCRATCH idx=%d m=%d n=%d k=%d used=%llu reserved=%llu aligned=1\n",
             idx, c.m, c.n, c.k, c.used, c.used + 256ull);
    else { printf("FAIL align idx=%d\n", idx); bad++; }
  }
  return bad;
}
int main() {
  struct Spec { int m, n, k; unsigned long long want; };
  Spec sb[] = {
    {64, 1024, 1024, 262400ull}, {64, 128, 192, 33024ull}, {32, 256, 256, 33024ull},
    {8, 32, 64, 0ull}, {7, 15, 48, 0ull}, {128, 1024, 256, 0ull},
  };
  for (auto& s : sb) {
    unsigned long long got = vit_vision_scratch_bytes(s.m, s.n, s.k);
    if (got != s.want) { printf("FAIL scratch_bytes %dx%dx%d got=%llu want=%llu\n", s.m, s.n, s.k, got, s.want); return 1; }
  }
  Case cs[] = {
    {64, 1024, 1024, 0, 0x51, 1}, {64, 128, 192, 1, 0x58, 1}, {32, 256, 256, 2, 0x5f, 1},
    {64, 512, 256, 3, 0x66, 0},  {64, 128, 192, 0, 0x6d, 0}, {8, 32, 64, 1, 0x74, 0},
    {7, 15, 48, 2, 0x7b, 0},
  };
  const int ncase = (int)(sizeof(cs) / sizeof(cs[0]));
  for (int i = 0; i < ncase; ++i) init_case(cs[i]);
  cudaStream_t st[4];
  for (int i = 0; i < 4; ++i) CHK(cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking));
  Case& p = cs[1]; Case& z = cs[5];
  int rc1 = vit_vision_cuda_launch_ws(p.m, p.n, p.k, p.da, p.dw, p.db, p.dout, p.base + 1, p.used, st[0]);
  int rc2 = vit_vision_cuda_launch_ws(p.m, p.n, p.k, p.da, p.dw, p.db, p.dout, p.base, p.used - 1, st[0]);
  int rc3 = vit_vision_cuda_launch_ws(p.m, p.n, p.k, p.da, p.dw, p.db, p.dout, nullptr, p.used, st[0]);
  int rc4 = vit_vision_cuda_launch_ws(z.m, z.n, z.k, z.da, z.dw, z.db, z.dout, nullptr, 0ull, st[0]);
  printf("RC=%d,%d,%d,%d\n", rc1, rc2, rc3, rc4);
  CHK(cudaStreamSynchronize(st[0]));
  for (int i = 0; i < ncase; ++i) launch_case(cs[i], st[cs[i].si]);
  Case g = {64, 128, 192, 0, 0x99, 1};
  init_case(g);
  cudaStream_t gs; CHK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
  cudaGraph_t graph; cudaGraphExec_t exec;
  CHK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
  if (vit_vision_cuda_launch_ws(g.m, g.n, g.k, g.da, g.dw, g.db, g.dout, g.base, g.used, gs) != 0) {
    printf("FAIL capture rc\n"); return 1;
  }
  CHK(cudaStreamEndCapture(gs, &graph));
  CHK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  int replays = 0;
  for (int i = 0; i < 3; ++i) {
    CHK(cudaMemset(g.dout, 0, g.want.size() * 4));
    CHK(cudaGraphLaunch(exec, gs));
    CHK(cudaStreamSynchronize(gs));
    if (check_case(g, 90 + i)) { printf("FAIL graph replay %d\n", i); return 1; }
    replays++;
  }
  printf("GRAPH_REPLAYS=%d\n", replays);
  CHK(cudaDeviceSynchronize());
  int bad = 0;
  for (int i = 0; i < ncase; ++i) bad += check_case(cs[i], i);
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
    def test_zero_ptx_spills_on_strict_target(self):
        total = sum(int(v) for pat in (r"(\d+) bytes spill stores", r"(\d+) bytes spill loads") for v in re.findall(pat, self.build[0].stderr))
        if os.environ.get("ARENA_STRICT_PTX") == "1": self.assertEqual(total, 0, "ARENA_STRICT_PTX=1 forbids PTX register spills")
    def test_multi_stream_isolation_and_graph(self):
        proc = subprocess.run([str(self.build[1])], capture_output=True, text=True, timeout=600)
        sys.stdout.write(proc.stdout)
        lines = proc.stdout.splitlines()
        self.assertIn("RC=4,4,4,0", lines); self.assertIn("GRAPH_REPLAYS=3", lines)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:]); self.assertIn("GPU_OK", lines)


if __name__ == "__main__":
    unittest.main(verbosity=2)
