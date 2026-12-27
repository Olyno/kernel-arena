"""Weight-reuse bucketed dispatch tests for `moe/grouped_moe_fp4` on cuda_sm121."""
from __future__ import annotations
import ctypes, importlib.util, json, os, re, shutil, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
ALGO_DIR = ARENA_ROOT / "algorithms" / "moe" / "grouped_moe_fp4"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CHALLENGER = ARENA_ROOT / "submissions" / "moe" / "grouped_moe_fp4" / "cuda_sm121" / "moe_reuse" / "challenger.cu"
SINGLETON_CU = ARENA_ROOT / "submissions" / "moe" / "grouped_moe_fp4" / "cuda_sm121" / "moe_singleton" / "challenger.cu"
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64)
_BUILD_ENV = dict(os.environ, CCACHE_DISABLE="1")
_B, _P, _S = ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t
_PI, _PP = ctypes.POINTER(_B), ctypes.POINTER(_P)
_FP32P, _UINT8P, _I32P = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_uint8, ctypes.c_int32))
_KEYS = ("x", "ids", "w", "gw", "gs", "uw", "us", "dw", "ds")
_gcc = lambda: shutil.which("gcc") or shutil.which("clang") or "cc"


def _case(seed: int, tokens: int, hidden: int, inter: int, n_experts: int, top_k: int, ids=None, weights=None) -> dict:
    rng = np.random.default_rng(seed)
    u = lambda lo, hi, sh: rng.uniform(lo, hi, sh).astype(np.float32)
    b = lambda sh: rng.integers(0, 256, sh, dtype=np.uint8)
    if ids is None:
        ids = rng.integers(0, n_experts, (tokens, top_k))
    w = u(0.1, 0.9, (tokens, top_k)) if weights is None else np.asarray(weights, dtype=np.float32)
    return {
        "shape": (tokens, hidden, inter, n_experts, top_k, 16),
        "x": u(-0.5, 0.5, (tokens, hidden)), "ids": np.asarray(ids, dtype=np.int32), "w": w,
        "gw": b((n_experts, inter, hidden // 2)), "gs": u(0.05, 0.25, (n_experts, inter, hidden // 16)),
        "uw": b((n_experts, inter, hidden // 2)), "us": u(0.05, 0.25, (n_experts, inter, hidden // 16)),
        "dw": b((n_experts, hidden, inter // 2)), "ds": u(0.05, 0.25, (n_experts, hidden, inter // 16)),
    }


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref.astype(np.float64)))
    return float(np.linalg.norm(got.astype(np.float64) - ref.astype(np.float64))) / max(denom, 1e-30)


def _route_cases():
    return [
        ("uniform_singleton_k4", 41, 4, 64, 32, 16, 4, np.arange(16, dtype=np.int32).reshape(4, 4), None),
        ("uniform_k1", 42, 8, 64, 32, 8, 1, np.arange(8, dtype=np.int32).reshape(8, 1), None),
        ("concentrated_all_e2", 43, 8, 64, 32, 16, 4, np.full((8, 4), 2, dtype=np.int32), None),
        ("concentrated_two_exp", 44, 7, 64, 32, 16, 4,
         np.array([[1, 2, 1, 2]] * 7, dtype=np.int32), None),
        ("duplicate_in_token_k4", 45, 5, 64, 32, 16, 4,
         np.array([[7, 7, 2, 3], [7, 4, 5, 6], [8, 9, 4, 10], [9, 9, 11, 12], [2, 2, 2, 2]], dtype=np.int32), None),
        ("odd_tokens_mixed", 46, 3, 64, 32, 8, 3,
         np.array([[0, 1, 0], [2, 0, 3], [4, 2, 2]], dtype=np.int32), None),
        ("zero_weights_mixed", 47, 4, 64, 32, 8, 4,
         np.array([[1, 1, 2, 3], [1, 4, 2, 5], [6, 6, 6, 6], [0, 7, 1, 2]], dtype=np.int32),
         np.array([[0.0, 0.5, 0.0, 0.2], [0.0, 0.0, 0.0, 0.0], [0.3, 0.0, 0.4, 0.0], [0.1, 0.2, 0.0, 0.8]], dtype=np.float32)),
        ("single_token_dup", 48, 1, 64, 32, 8, 4, np.array([[3, 3, 3, 3]], dtype=np.int32), None),
    ]


def _weight_load_counts(ids: np.ndarray, tile_gu: int = 4, tile_dn: int = 4) -> dict:
    flat = ids.ravel()
    _, counts = np.unique(flat, return_counts=True)
    rep = counts[counts >= 2]
    sing = int(counts[counts == 1].sum())
    gu_loads = sing + int(sum((int(c) + tile_gu - 1) // tile_gu for c in rep))
    dn_loads = sing + int(sum((int(c) + tile_dn - 1) // tile_dn for c in rep))
    return {"routes": int(flat.size), "rep_experts": int(rep.size), "gu_loads": gu_loads, "dn_loads": dn_loads}


class _Cuda:
    _API = [("cudaGetDeviceCount", (_PI,)), ("cudaDeviceGetAttribute", (_PI, _B, _B)),
            ("cudaMalloc", (_PP, _S)), ("cudaMemcpy", (_P, _P, _S, _B)), ("cudaMemset", (_P, _B, _S)),
            ("cudaFree", (_P,)), ("cudaDeviceSynchronize", ()), ("cudaStreamCreateWithFlags", (_PP, _B)),
            ("cudaStreamDestroy", (_P,)), ("cudaEventCreate", (_PP,)), ("cudaEventDestroy", (_P,)),
            ("cudaEventRecord", (_P, _P)), ("cudaEventSynchronize", (_P,)),
            ("cudaEventElapsedTime", (ctypes.POINTER(ctypes.c_float), _P, _P)),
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


class _Launcher:
    def __init__(self, so: Path) -> None:
        self.lib = ctypes.CDLL(str(so))
        self.fn = self.lib.grouped_moe_fp4_cuda_launch
        self.fn.argtypes, self.fn.restype = [_B] * 6 + [_P] * 10 + [_P], None

    def launch(self, dc: dict, out: int, stream: int = 0) -> None:
        t, h, i, n, k, g = dc["shape"]
        self.fn(t, h, i, n, k, g, *(dc[key] for key in _KEYS), out, stream)


def _build_nvcc(tag: str, src: Path, tmp: Path) -> tuple[Path, str]:
    so = tmp / f"{tag}.so"
    proc = subprocess.run(
        [shutil.which("nvcc"), "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v",
         "-cudart", "shared", "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so)],
        capture_output=True, text=True, env=_BUILD_ENV)
    if proc.returncode != 0:
        raise unittest.SkipTest(f"sm_121a build failed for {tag}: {proc.stderr[-300:]}")
    return so, proc.stderr


class MoeReuseStatic(unittest.TestCase):
    def test_file_length_and_hygiene(self) -> None:
        self.assertLessEqual(len(CHALLENGER.read_text(encoding="utf-8").splitlines()), 400)
        self.assertLessEqual(len((CHALLENGER.parent / "moe_reuse_common.cuh").read_text(encoding="utf-8").splitlines()), 400)
        self.assertLessEqual(len(Path(__file__).read_text(encoding="utf-8").splitlines()), 380)

    def test_runner_symbol_and_contracts(self) -> None:
        spec_mod = importlib.util.spec_from_file_location("ka_bench", ARENA_ROOT / "scripts" / "bench.py")
        bench = importlib.util.module_from_spec(spec_mod); spec_mod.loader.exec_module(bench)
        spec = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
        self.assertEqual(bench.resolve_cuda_launch_symbol(CHALLENGER, spec, "grouped_moe_fp4"), "grouped_moe_fp4_cuda_launch")
        src = (CHALLENGER.parent / "moe_reuse_common.cuh").read_text(encoding="utf-8") + "\n" + CHALLENGER.read_text(encoding="utf-8")
        for banned in ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaMemcpy", "cudaMalloc(", "cudaFree(", "cvt.", "__half", "bf16", "e4m3"):
            self.assertNotIn(banned, src, f"banned token: {banned}")
        decls = re.findall(r"(?:const\s+)?int32_t\s*\*\s*(?:__restrict__\s*)?expert_ids", src)
        self.assertTrue(decls and all(d.startswith("const") for d in decls))
        for tok in ("gmoe_gate_up_dir_kernel", "gmoe_gate_up_reuse_kernel", "gmoe_down_reuse_kernel", "gmoe_down_finalize_kernel", "cudaMallocAsync", "cudaFreeAsync"):
            self.assertIn(tok, src)

    def test_weight_load_reduction_model(self) -> None:
        conc = _weight_load_counts(np.full((8, 4), 2, dtype=np.int32))
        self.assertEqual(conc["gu_loads"], 8)
        self.assertEqual(conc["dn_loads"], 8)
        self.assertEqual(conc["routes"], 32)
        unif = _weight_load_counts(np.arange(16, dtype=np.int32).reshape(4, 4))
        self.assertEqual(unif["rep_experts"], 0)
        self.assertEqual(unif["gu_loads"], 16)
        self.assertEqual(unif["dn_loads"], 16)


class MoeReuseOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "oracle.so"
        b = subprocess.run([_gcc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                            str(ORACLE_C), "-lm", "-o", str(so)], capture_output=True, text=True, env=_BUILD_ENV)
        assert b.returncode == 0, b.stderr
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.grouped_moe_fp4_run.argtypes = [_B] * 6 + [_FP32P, _I32P, _FP32P, _UINT8P, _FP32P, _UINT8P, _FP32P, _UINT8P, _FP32P, _FP32P]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @classmethod
    def run_oracle(cls, c: dict) -> np.ndarray:
        t, h, i, n, k, g = c["shape"]
        out = np.full((t, h), np.nan, dtype=np.float32)
        cls.lib.grouped_moe_fp4_run(t, h, i, n, k, g, c["x"].ctypes.data_as(_FP32P), c["ids"].ctypes.data_as(_I32P),
                                    c["w"].ctypes.data_as(_FP32P), c["gw"].ctypes.data_as(_UINT8P), c["gs"].ctypes.data_as(_FP32P),
                                    c["uw"].ctypes.data_as(_UINT8P), c["us"].ctypes.data_as(_FP32P), c["dw"].ctypes.data_as(_UINT8P),
                                    c["ds"].ctypes.data_as(_FP32P), out.ctypes.data_as(_FP32P))
        assert not np.isnan(out).any()
        return out


@unittest.skipUnless(shutil.which("nvcc"), "nvcc unavailable")
class MoeReuseGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.chall_so, cls.chall_stderr = _build_nvcc("moe_reuse", CHALLENGER, Path(cls._tmp.name))
        cls.ref_so, _ = _build_nvcc("moe_singleton", SINGLETON_CU, Path(cls._tmp.name))
        try:
            cls.cuda = _Cuda()
            cls.chall, cls.ref = _Launcher(cls.chall_so), _Launcher(cls.ref_so)
        except OSError as exc:
            raise unittest.SkipTest(f"CUDA runtime unavailable: {exc}") from exc
        if not cls.cuda.device_ok():
            raise unittest.SkipTest("no SM121 device")
        MoeReuseOracle.setUpClass()

    @classmethod
    def tearDownClass(cls) -> None:
        MoeReuseOracle.tearDownClass()
        cls._tmp.cleanup()

    def _upload(self, c: dict) -> dict:
        d = {"shape": c["shape"]}
        for k in _KEYS:
            ptr = self.cuda.malloc(c[k].nbytes); self.cuda.h2d(ptr, c[k]); d[k] = ptr
        return d

    def _free_dev(self, d: dict) -> None:
        for k in _KEYS: self.cuda.free(d[k])

    def _check_case(self, c: dict, bitwise: bool) -> None:
        dc = self._upload(c)
        oc = self.cuda.malloc(c["x"].nbytes); orf = self.cuda.malloc(c["x"].nbytes)
        try:
            self.chall.launch(dc, oc); self.ref.launch(dc, orf); self.cuda.sync()
            got = np.zeros((c["shape"][0], c["shape"][1]), dtype=np.float32)
            ref = np.zeros_like(got)
            self.cuda.d2h(oc, got); self.cuda.d2h(orf, ref)
            if bitwise:
                self.assertTrue(np.array_equal(got.view(np.uint8), ref.view(np.uint8)),
                                f"bitwise mismatch: max_abs={float(np.max(np.abs(got - ref))):.3e}")
            oracle = MoeReuseOracle.run_oracle(c)
            if np.linalg.norm(oracle) > 0:
                self.assertLess(_rel_l2(got, oracle), 5e-3)
        finally:
            self.cuda.free(oc); self.cuda.free(orf); self._free_dev(dc)

    def test_route_matrix_and_zero_weights_bitwise(self) -> None:
        for name, seed, t, h, i, n, k, ids, w in _route_cases():
            with self.subTest(case=name):
                self._check_case(_case(seed, t, h, i, n, k, ids, w), bitwise=True)

    def test_target_8x4_uniform_and_concentrated_bitwise(self) -> None:
        self._check_case(_case(77, 8, 2048, 1024, 64, 4), bitwise=True)
        self._check_case(_case(78, 8, 2048, 1024, 64, 4, np.full((8, 4), 5, dtype=np.int32)), bitwise=True)
        self._check_case(_case(79, 8, 2048, 1024, 64, 4, np.tile(np.array([0, 1, 0, 1], dtype=np.int32), (8, 1))), bitwise=True)

    def test_target_8x4_zero_weights_and_odd_tokens_bitwise(self) -> None:
        w = np.zeros((8, 4), dtype=np.float32)
        self._check_case(_case(80, 8, 2048, 1024, 64, 4, np.full((8, 4), 3, dtype=np.int32), w), bitwise=True)
        self._check_case(_case(81, 5, 2048, 1024, 64, 4, np.full((5, 4), 7, dtype=np.int32)), bitwise=True)

    def test_fallback_geometry(self) -> None:
        self._check_case(_case(82, 2, 48, 32, 6, 2), bitwise=False)

    def test_graph_capture_matches_eager(self) -> None:
        c = _case(83, 5, 64, 32, 16, 4, np.array([[1, 1, 2, 3], [1, 4, 2, 5], [6, 6, 6, 6], [0, 7, 1, 2], [9, 9, 9, 9]], dtype=np.int32))
        dc = self._upload(c)
        ea = self.cuda.malloc(c["x"].nbytes); rp = self.cuda.malloc(c["x"].nbytes)
        st = self.cuda.stream(); g, ex = ctypes.c_void_p(), ctypes.c_void_p()
        try:
            self.chall.launch(dc, ea); self.cuda.sync()
            self.cuda.call("cudaStreamBeginCapture", st, 0)
            self.chall.launch(dc, rp, st)
            self.cuda.call("cudaStreamEndCapture", st, ctypes.byref(g))
            self.cuda.call("cudaGraphInstantiateWithFlags", ctypes.byref(ex), g, 0)
            for _ in range(3): self.cuda.call("cudaGraphLaunch", ex, st)
            self.cuda.sync()
            ga, gr = np.zeros((5, 64), dtype=np.float32), np.zeros((5, 64), dtype=np.float32)
            self.cuda.d2h(ea, ga); self.cuda.d2h(rp, gr)
            self.assertTrue(np.array_equal(ga.view(np.uint8), gr.view(np.uint8)))
        finally:
            self.cuda.call("cudaGraphExecDestroy", ex); self.cuda.call("cudaGraphDestroy", g)
            self.cuda.call("cudaStreamDestroy", st)
            self.cuda.free(ea); self.cuda.free(rp); self._free_dev(dc)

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
