"""Lossless early-cutoff radix selection tests for `sampling/fused_sampler` on cuda_sm121."""
from __future__ import annotations
import ctypes, importlib.util, json, os, re, shutil, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
ALGO_DIR = ARENA_ROOT / "algorithms" / "sampling" / "fused_sampler"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CHAMPION_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
CHALL_DIR = ARENA_ROOT / "submissions" / "sampling" / "fused_sampler" / "cuda_sm121" / "radix_cutoff"
CHALLENGER = CHALL_DIR / "challenger.cu"
COMMON_CUH = CHALL_DIR / "radix_cutoff_common.cuh"
RADIX_BASE = ARENA_ROOT / "submissions" / "sampling" / "fused_sampler" / "cuda_sm121" / "radix_topk" / "challenger.cu"
_BUILD_ENV = dict(os.environ, CCACHE_DISABLE="1")
_B, _F, _P, _S, _U64 = ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulonglong
_PI, _PP = ctypes.POINTER(_B), ctypes.POINTER(_P)
_FP32P = ctypes.POINTER(_F)
_gcc = lambda: shutil.which("gcc") or shutil.which("clang") or "cc"
_KSPLITS = 24


def _bucket_logits(rows: int, vocab: int, top_count: int, seed: int) -> np.ndarray:
    """Create logits where pass 0 puts exactly `top_count` values in the top MSB bucket per row."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-10.0, -1.0, (rows, vocab)).astype(np.float32)
    hi_vals = np.linspace(2.0, 2.9, top_count, dtype=np.float32)
    for r in range(rows):
        idx = rng.choice(vocab, size=top_count, replace=False)
        x[r, idx] = hi_vals
    return x


class _Cuda:
    _API = [("cudaGetDeviceCount", (_PI,)), ("cudaDeviceGetAttribute", (_PI, _B, _B)),
            ("cudaMalloc", (_PP, _S)), ("cudaFree", (_P,)), ("cudaMemcpy", (_P, _P, _S, _B)),
            ("cudaMemset", (_P, _B, _S)), ("cudaDeviceSynchronize", ()),
            ("cudaStreamCreateWithFlags", (_PP, _B)), ("cudaStreamDestroy", (_P,)),
            ("cudaEventCreate", (_PP,)), ("cudaEventDestroy", (_P,)),
            ("cudaEventRecord", (_P, _P)), ("cudaEventSynchronize", (_P,)),
            ("cudaEventElapsedTime", (ctypes.POINTER(_F), _P, _P)),
            ("cudaStreamBeginCapture", (_P, _B)), ("cudaStreamEndCapture", (_P, _PP)),
            ("cudaGraphInstantiateWithFlags", (_PP, _P, _S)), ("cudaGraphLaunch", (_P, _P)),
            ("cudaGraphDestroy", (_P,)), ("cudaGraphExecDestroy", (_P,))]

    def __init__(self) -> None:
        self.rt = ctypes.CDLL("libcudart.so")
        for name, argtypes in self._API:
            fn = getattr(self.rt, name); fn.argtypes, fn.restype = list(argtypes), _B

    def call(self, name: str, *args) -> None:
        rc = int(getattr(self.rt, name)(*args)); assert rc == 0, f"{name} failed with {rc}"

    def malloc(self, nbytes: int) -> int:
        p = ctypes.c_void_p(); self.call("cudaMalloc", ctypes.byref(p), nbytes); return int(p.value or 0)

    def free(self, ptr: int) -> None: self.call("cudaFree", ptr)
    def h2d(self, ptr: int, arr: np.ndarray) -> None: self.call("cudaMemcpy", ptr, arr.ctypes.data, arr.nbytes, 1)
    def d2h(self, ptr: int, arr: np.ndarray) -> None: self.call("cudaMemcpy", arr.ctypes.data, ptr, arr.nbytes, 2)
    def sync(self) -> None: self.call("cudaDeviceSynchronize")

    def stream(self) -> int:
        s = ctypes.c_void_p(); self.call("cudaStreamCreateWithFlags", ctypes.byref(s), 1); return int(s.value or 0)

    def device_ok(self) -> bool:
        n = ctypes.c_int(0)
        if int(self.rt.cudaGetDeviceCount(ctypes.byref(n))) != 0 or n.value == 0: return False
        maj, mn = ctypes.c_int(0), ctypes.c_int(0)
        self.call("cudaDeviceGetAttribute", ctypes.byref(maj), 75, 0)
        self.call("cudaDeviceGetAttribute", ctypes.byref(mn), 76, 0)
        return (maj.value, mn.value) == (12, 1)


def _build_nvcc(tag: str, src: Path, tmp: Path, inc_dir: Path | None = None) -> tuple[Path, str]:
    so = tmp / f"{tag}.so"
    cmd = [shutil.which("nvcc"), "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v",
           "-cudart", "shared", "-shared", "-Xcompiler", "-fPIC"]
    if inc_dir is not None:
        cmd += ["-I", str(inc_dir)]
    cmd += [str(src), "-o", str(so)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=_BUILD_ENV)
    if proc.returncode != 0:
        raise unittest.SkipTest(f"sm_121a build failed for {tag}: {proc.stderr[-300:]}")
    return so, proc.stderr


class _Launcher:
    def __init__(self, so: Path, with_stats: bool = False) -> None:
        self.lib = ctypes.CDLL(str(so))
        self.launch_fn = self.lib.fused_sampler_cuda_launch
        self.launch_fn.argtypes, self.launch_fn.restype = [_B, _B, _B, _F, _P, _P, _P], None
        self.stats_fn = None
        self.ws_req = None
        self.launch_ws = None
        if with_stats:
            self.stats_fn = self.lib.fused_sampler_radix_cutoff_stats
            self.stats_fn.argtypes, self.stats_fn.restype = [_B, _B, _B, _F, _P, _P, _P, _P], None
            self.ws_req = self.lib.fused_sampler_workspace_requirement
            self.ws_req.argtypes, self.ws_req.restype = [_B, _B, ctypes.POINTER(_U64), ctypes.POINTER(ctypes.c_uint)], None
            self.launch_ws = self.lib.fused_sampler_launch_ws
            self.launch_ws.argtypes, self.launch_ws.restype = [_B, _B, _B, _F, _P, _P, _P, _U64, _P], _B

    def launch(self, rows: int, vocab: int, top_k: int, temp: float, lp: int, op: int, stream: int = 0) -> None:
        self.launch_fn(rows, vocab, top_k, temp, lp, op, stream)


class RadixCutoffStatic(unittest.TestCase):
    def test_file_lengths_and_contracts(self) -> None:
        for p in (CHALLENGER, COMMON_CUH, Path(__file__)):
            self.assertLessEqual(len(p.read_text(encoding="utf-8").splitlines()), 400, p.name)
        spec_mod = importlib.util.spec_from_file_location("ka_bench", ARENA_ROOT / "scripts" / "bench.py")
        bench = importlib.util.module_from_spec(spec_mod); spec_mod.loader.exec_module(bench)
        spec = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
        self.assertEqual(bench.resolve_cuda_launch_symbol(CHALLENGER, spec, "fused_sampler"), "fused_sampler_cuda_launch")
        src = COMMON_CUH.read_text(encoding="utf-8") + "\n" + CHALLENGER.read_text(encoding="utf-8")
        for banned in ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaMemcpy", "cudaMalloc(", "cudaFree("):
            self.assertNotIn(banned, src, banned)
        for req in ("restore_split_order_64", "total_cands <= static_cast<uint32_t>(kMaxK)", "cudaMallocAsync", "cudaFreeAsync"):
            self.assertIn(req, src, req)


class RadixCutoffOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "oracle.so"
        b = subprocess.run([_gcc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                            str(ORACLE_C), "-lm", "-o", str(so)], capture_output=True, text=True, env=_BUILD_ENV)
        assert b.returncode == 0, b.stderr
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.fused_sampler_run.argtypes = [_B, _B, _B, _F, _FP32P, _FP32P]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @classmethod
    def run_oracle(cls, x: np.ndarray, top_k: int, temp: float) -> np.ndarray:
        rows, vocab = x.shape
        out = np.full((rows, 2), np.nan, dtype=np.float32)
        cls.lib.fused_sampler_run(rows, vocab, top_k, temp, x.ctypes.data_as(_FP32P), out.ctypes.data_as(_FP32P))
        assert not np.isnan(out).any()
        return out


@unittest.skipUnless(shutil.which("nvcc"), "nvcc unavailable")
class RadixCutoffGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.chall_so, cls.chall_stderr = _build_nvcc("radix_cutoff", CHALLENGER, Path(cls._tmp.name), CHALL_DIR)
        cls.champ_so, _ = _build_nvcc("champion", CHAMPION_CU, Path(cls._tmp.name), ALGO_DIR / "backends" / "cuda_sm121")
        cls.base_so, _ = _build_nvcc("radix_topk", RADIX_BASE, Path(cls._tmp.name))
        try:
            cls.cuda = _Cuda()
            cls.chall = _Launcher(cls.chall_so, with_stats=True)
            cls.champ = _Launcher(cls.champ_so)
            cls.base = _Launcher(cls.base_so)
        except OSError as exc:
            raise unittest.SkipTest(f"CUDA runtime unavailable: {exc}") from exc
        if not cls.cuda.device_ok():
            raise unittest.SkipTest("no SM121 device")
        RadixCutoffOracle.setUpClass()

    @classmethod
    def tearDownClass(cls) -> None:
        RadixCutoffOracle.tearDownClass()
        cls._tmp.cleanup()

    def _run_compare(self, x: np.ndarray, top_k: int, temp: float, check_oracle: bool = True,
                     want_stats: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        rows, vocab = x.shape
        lp = self.cuda.malloc(x.nbytes)
        oc = self.cuda.malloc(rows * 2 * 4)
        or_ = self.cuda.malloc(rows * 2 * 4)
        pp = self.cuda.malloc(rows * _KSPLITS * 4) if want_stats else 0
        try:
            self.cuda.h2d(lp, x)
            if want_stats:
                self.cuda.call("cudaMemset", pp, 0, rows * _KSPLITS * 4)
                self.chall.stats_fn(rows, vocab, top_k, temp, lp, oc, pp, 0)
            else:
                self.chall.launch(rows, vocab, top_k, temp, lp, oc, 0)
            self.champ.launch(rows, vocab, top_k, temp, lp, or_, 0)
            self.cuda.sync()
            got = np.zeros((rows, 2), dtype=np.float32)
            ref = np.zeros_like(got)
            self.cuda.d2h(oc, got); self.cuda.d2h(or_, ref)
            self.assertTrue(
                np.array_equal(got.view(np.uint8), ref.view(np.uint8)),
                f"bitwise mismatch (shape={x.shape}, K={top_k}, temp={temp}):\ngot={got}\nref={ref}")
            if check_oracle:
                ora = RadixCutoffOracle.run_oracle(x, top_k, temp)
                self.assertTrue(np.array_equal(got[:, 0], ora[:, 0]), f"id mismatch vs oracle: {got[:,0]} vs {ora[:,0]}")
                self.assertLess(float(np.max(np.abs(got[:, 1] - ora[:, 1]))), 1e-4)
            passes = None
            if want_stats:
                passes = np.zeros((rows, _KSPLITS), dtype=np.int32)
                self.cuda.d2h(pp, passes)
            return got, passes
        finally:
            self.cuda.free(lp); self.cuda.free(oc); self.cuda.free(or_)
            if pp:
                self.cuda.free(pp)

    def test_k_sweep_bitwise_and_oracle(self) -> None:
        rng = np.random.default_rng(4216)
        x = rng.normal(0.0, 2.0, (4, 1024)).astype(np.float32)
        for k in (1, 8, 50, 64):
            with self.subTest(k=k):
                self._run_compare(x, k, 0.8, check_oracle=True, want_stats=True)

    def test_all_ties_and_boundary_ties_bitwise(self) -> None:
        self._run_compare(np.full((4, 512), 1.25, dtype=np.float32), 50, 0.8, check_oracle=True)
        self._run_compare(np.zeros((2, 256), dtype=np.float32), 64, 1.0, check_oracle=True)
        x = np.full((3, 1024), -2.0, dtype=np.float32)
        x[:, :40] = 3.0
        x[:, 40:120] = 1.5  # exact boundary tie across K=50 and K=64
        for k in (1, 8, 50, 64):
            with self.subTest(boundary_k=k):
                self._run_compare(x, k, 0.8, check_oracle=True)

    def test_cutoff_counts_63_64_65_bitwise_and_pass_trigger(self) -> None:
        # Single row, vocab=256 (all 256 elements in split 0..23); test full split count via large vocab
        for cnt in (63, 64, 65):
            # Place all `cnt` high values in split 0 (first 16 indices? No, stride=256*4=1024)
            x = np.full((1, 24 * 256 * 4), -10.0, dtype=np.float32)
            # Every split gets `cnt` items in the top bucket by spacing by split chunk size (1024)
            for s in range(24):
                x[0, s * 1024 : s * 1024 + cnt] = np.linspace(2.0, 2.9, cnt, dtype=np.float32)
            _, passes = self._run_compare(x, 50, 0.8, check_oracle=False, want_stats=True)
            with self.subTest(count=cnt, passes=passes[0].tolist()):
                if cnt <= 64:
                    self.assertTrue((passes == 1).all(), f"expected 1 pass for count={cnt}, got {passes}")
                else:
                    self.assertTrue((passes >= 2).all(), f"expected >=2 passes for count={cnt}, got {passes}")

    def test_uneven_splits_and_fallback_bitwise(self) -> None:
        rng = np.random.default_rng(77)
        for rows, vocab, k in ((3, 260, 50), (2, 1004, 64), (5, 2500, 8), (2, 259, 8), (1, 17, 8)):
            with self.subTest(shape=(rows, vocab), k=k):
                x = rng.normal(0.0, 1.5, (rows, vocab)).astype(np.float32)
                self._run_compare(x, k, 0.8, check_oracle=True)

    def test_target_8x151936_bitwise_and_fewer_passes(self) -> None:
        rng = np.random.default_rng(4216)
        x = rng.normal(0.0, 3.0, (8, 151936)).astype(np.float32)
        for k in (1, 8, 50, 64):
            with self.subTest(k=k):
                _, passes = self._run_compare(x, k, 0.8, check_oracle=False, want_stats=True)
                self.assertLess(float(passes.mean()), 4.0, f"no early cutoff at K={k}: mean={passes.mean():.2f}")

    def test_target_8x151936_distinct_logits_fewer_passes(self) -> None:
        # Matches spec.json distinct_logits init (step=0.002)
        vocab = 151936
        rows = 8
        base = (np.arange(vocab, dtype=np.float32) * 0.002)[None, :]
        x = np.broadcast_to(base, (rows, vocab)).copy()
        for r in range(rows):
            np.random.default_rng(4216 + r).shuffle(x[r])
        _, passes = self._run_compare(x, 50, 0.8, check_oracle=False, want_stats=True)
        self.assertLess(float(passes.mean()), 4.0, f"expected fewer than 4 passes, got {passes.mean():.2f}")

    def test_graph_capture_ws_matches_eager(self) -> None:
        rows, vocab, k, temp = 4, 4096, 50, 0.8
        x = _bucket_logits(rows, vocab, 63, 99)
        ws_b, align = _U64(0), ctypes.c_uint(0)
        self.chall.ws_req(rows, vocab, ctypes.byref(ws_b), ctypes.byref(align))
        self.assertGreater(ws_b.value, 0)
        self.assertEqual(align.value, 256)
        lp = self.cuda.malloc(x.nbytes)
        ws = self.cuda.malloc(int(ws_b.value))
        ea = self.cuda.malloc(rows * 2 * 4)
        rp = self.cuda.malloc(rows * 2 * 4)
        st = self.cuda.stream()
        g, ex = ctypes.c_void_p(), ctypes.c_void_p()
        try:
            self.cuda.h2d(lp, x)
            self.cuda.call("cudaMemset", ws, 0, int(ws_b.value))
            self.assertEqual(self.chall.launch_ws(rows, vocab, k, temp, lp, ea, ws, ws_b.value, st), 0)
            self.cuda.sync()
            self.cuda.call("cudaStreamBeginCapture", st, 0)
            self.assertEqual(self.chall.launch_ws(rows, vocab, k, temp, lp, rp, ws, ws_b.value, st), 0)
            self.cuda.call("cudaStreamEndCapture", st, ctypes.byref(g))
            self.cuda.call("cudaGraphInstantiateWithFlags", ctypes.byref(ex), g, 0)
            for _ in range(3):
                self.cuda.call("cudaGraphLaunch", ex, st)
            self.cuda.sync()
            ga, gr = np.zeros((rows, 2), dtype=np.float32), np.zeros((rows, 2), dtype=np.float32)
            self.cuda.d2h(ea, ga); self.cuda.d2h(rp, gr)
            self.assertTrue(np.array_equal(ga.view(np.uint8), gr.view(np.uint8)))
        finally:
            self.cuda.call("cudaGraphExecDestroy", ex); self.cuda.call("cudaGraphDestroy", g)
            self.cuda.call("cudaStreamDestroy", st)
            self.cuda.free(lp); self.cuda.free(ws); self.cuda.free(ea); self.cuda.free(rp)

    def test_strict_ptx_zero_spills_and_odd_ur(self) -> None:
        if os.environ.get("ARENA_STRICT_PTX", "0") != "1":
            self.skipTest("ARENA_STRICT_PTX=1 not set")
        lines = [ln for ln in self.chall_stderr.splitlines() if "spill stores" in ln]
        self.assertTrue(lines, "no ptxas spill report lines")
        for ln in lines:
            self.assertEqual(int(re.search(r"(\d+) bytes spill stores", ln).group(1)), 0, ln)
            self.assertEqual(int(re.search(r"(\d+) bytes spill loads", ln).group(1)), 0, ln)
        dump = subprocess.run(["cuobjdump", "--dump-sass", str(self.chall_so)], capture_output=True, text=True, check=True).stdout
        odd = re.findall(r"\b(?:LDCU|ULDC)\.64\b[^\n]*\bUR(?:[13579]|[1-9][13579])\b", dump)
        self.assertEqual(len(odd), 0, f"odd UR descriptors: {odd[:5]}")


if __name__ == "__main__":
    unittest.main()
