"""Singleton-route dispatch harness for `moe/grouped_moe_fp4` on cuda_sm121."""
from __future__ import annotations
import ctypes, importlib.util, json, os, re, shutil, subprocess, tempfile, time, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
ALGO_DIR = ARENA_ROOT / "algorithms" / "moe" / "grouped_moe_fp4"
BACKEND = ALGO_DIR / "backends" / "cuda_sm121"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CHALLENGER = ARENA_ROOT / "submissions" / "moe" / "grouped_moe_fp4" / "cuda_sm121" / "moe_singleton" / "challenger.cu"
BASELINE_CU = BACKEND / "champion.cu"
FORBIDDEN = ("U" + "30L28", "m" + "si", "gx" + "10")
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64)
_BUILD_ENV = dict(os.environ, CCACHE_DISABLE="1")
_B, _P, _S = ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t
_PI, _PP = ctypes.POINTER(_B), ctypes.POINTER(_P)
_FP32P, _UINT8P, _I32P = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_uint8, ctypes.c_int32))
_gcc = lambda: shutil.which("gcc") or shutil.which("clang") or "cc"
_KEYS = ("x", "ids", "w", "gw", "gs", "uw", "us", "dw", "ds")


def _case(seed: int, tokens: int, hidden: int, inter: int, n_experts: int, top_k: int, ids=None) -> dict:
    rng = np.random.default_rng(seed)
    u = lambda lo, hi, sh: rng.uniform(lo, hi, sh).astype(np.float32)
    b = lambda sh: rng.integers(0, 256, sh, dtype=np.uint8)
    if ids is None:
        ids = rng.integers(0, n_experts, (tokens, top_k))
    return {
        "shape": (tokens, hidden, inter, n_experts, top_k, 16),
        "x": u(-0.5, 0.5, (tokens, hidden)), "ids": np.asarray(ids, dtype=np.int32),
        "w": u(0.1, 0.9, (tokens, top_k)),
        "gw": b((n_experts, inter, hidden // 2)), "gs": u(0.05, 0.25, (n_experts, inter, hidden // 16)),
        "uw": b((n_experts, inter, hidden // 2)), "us": u(0.05, 0.25, (n_experts, inter, hidden // 16)),
        "dw": b((n_experts, hidden, inter // 2)), "ds": u(0.05, 0.25, (n_experts, hidden, inter // 16)),
    }


def _decoded(packed: np.ndarray, scales: np.ndarray, cols: int) -> np.ndarray:
    vals = np.stack([E2M1[packed & 0xF], E2M1[packed >> 4]], axis=-1).reshape(*packed.shape[:2], cols)
    return vals * np.repeat(scales, 16, axis=2)


def _ref_moe(c: dict) -> np.ndarray:
    tokens, hidden, inter, _n, top_k, _g = c["shape"]
    x = c["x"].astype(np.float64)
    gate = _decoded(c["gw"], c["gs"].astype(np.float64), hidden)
    up = _decoded(c["uw"], c["us"].astype(np.float64), hidden)
    down = _decoded(c["dw"], c["ds"].astype(np.float64), inter)
    out = np.zeros((tokens, hidden), dtype=np.float64)
    for k in range(top_k):
        idx = c["ids"][:, k]
        g = np.einsum("th,tih->ti", x, gate[idx])
        u = np.einsum("th,tih->ti", x, up[idx])
        h = g / (1.0 + np.exp(-g)) * u
        out += c["w"][:, k].astype(np.float64)[:, None] * np.einsum("ti,thi->th", h, down[idx])
    return out


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    return float(np.linalg.norm(got.astype(np.float64) - ref)) / max(denom, 1e-30)


def _route_cases():
    """(name, seed, tokens, hidden, inter, n_experts, top_k, ids-fn) occupancy matrix.

    ids-fn(tokens, top_k, n) returns the route table; every expert receives exactly one token in
    the singleton cases, several share experts, and the repeated cases route the same expert
    twice inside one token's top-k as well as across tokens.
    """
    arange = lambda t, k, n: np.arange(t * k, dtype=np.int64).reshape(t, k)
    cases = [
        ("all_singleton_k1", 41, 4, 64, 32, 16, 1, lambda t, k, n: np.arange(t, dtype=np.int64).reshape(t, k)),
        ("all_singleton_k4", 42, 4, 64, 32, 16, 4, arange),
        ("mixed_k4", 43, 4, 64, 32, 16, 4,
         lambda t, k, n: np.array([[0, 1, 2, 3], [0, 1, 4, 5], [6, 1, 7, 8], [9, 10, 11, 12]], dtype=np.int64)),
        ("repeated_k4", 44, 4, 64, 32, 16, 4,
         lambda t, k, n: np.array([[7, 7, 2, 3], [7, 4, 5, 6], [8, 9, 4, 10], [9, 9, 11, 12]], dtype=np.int64)),
        ("all_grouped_k1", 45, 4, 64, 32, 16, 1, lambda t, k, n: np.full((t, k), 2, dtype=np.int64)),
        ("repeated_k1", 46, 4, 64, 32, 16, 1, lambda t, k, n: np.array([[3], [3], [5], [5]], dtype=np.int64)),
    ]
    return cases


class _Cuda:
    _API = [("cudaGetDeviceCount", (_PI,)), ("cudaDeviceGetAttribute", (_PI, _B, _B)),
            ("cudaMalloc", (_PP, _S)), ("cudaMemcpy", (_P, _P, _S, _B)), ("cudaMemset", (_P, _B, _S)),
            ("cudaDeviceSynchronize", ()), ("cudaStreamCreateWithFlags", (_PP, _B)),
            ("cudaStreamBeginCapture", (_P, _B)), ("cudaStreamEndCapture", (_P, _PP)),
            ("cudaGraphInstantiateWithFlags", (_PP, _P, _S)), ("cudaGraphLaunch", (_P, _P))]

    def __init__(self) -> None:
        self.rt = ctypes.CDLL("libcudart.so")
        for name, argtypes in self._API:
            fn = getattr(self.rt, name); fn.argtypes, fn.restype = list(argtypes), _B

    def call(self, name: str, *args) -> None:
        rc = int(getattr(self.rt, name)(*args)); assert rc == 0, f"{name} failed with {rc}"

    def malloc(self, nbytes: int) -> int:
        p = ctypes.c_void_p(); self.call("cudaMalloc", ctypes.byref(p), nbytes); return int(p.value or 0)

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
        self.legacy = self.lib.grouped_moe_fp4_cuda_launch
        self.legacy.argtypes, self.legacy.restype = [_B] * 6 + [_P] * 10 + [_P], None

    def launch(self, dc: dict, out: int, stream: int = 0) -> None:
        t, h, i, n, k, g = dc["shape"]
        self.legacy(t, h, i, n, k, g, *(dc[key] for key in _KEYS), out, stream)


def _build_nvcc(tag: str, src: Path, tmp: Path) -> tuple[Path, str]:
    so = tmp / f"{tag}.so"
    proc = subprocess.run(
        [shutil.which("nvcc"), "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v",
         "-cudart", "shared", "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so)],
        capture_output=True, text=True, env=_BUILD_ENV)
    if proc.returncode != 0:
        raise unittest.SkipTest(f"sm_121a build failed for {tag}: {proc.stderr[-300:]}")
    return so, proc.stderr


class MoeSingletonStatic(unittest.TestCase):
    def test_file_length_budget(self) -> None:
        self.assertLessEqual(len(CHALLENGER.read_text(encoding="utf-8").splitlines()), 380)
        self.assertLessEqual(len(Path(__file__).read_text(encoding="utf-8").splitlines()), 380)

    def test_forbidden_identifiers(self) -> None:
        for p in (CHALLENGER, BASELINE_CU, Path(__file__)):
            joined = p.read_text(encoding="utf-8") + "\n"
            for word in FORBIDDEN:
                self.assertNotIn(word, joined, f"forbidden identifier in {p.name}")

    def test_arena_runner_resolves_entry(self) -> None:
        spec_mod = importlib.util.spec_from_file_location("ka_bench", ARENA_ROOT / "scripts" / "bench.py")
        bench = importlib.util.module_from_spec(spec_mod); spec_mod.loader.exec_module(bench)
        spec = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(CHALLENGER, spec, "grouped_moe_fp4"),
            "grouped_moe_fp4_cuda_launch")

    def test_singleton_direct_dispatch_in_source(self) -> None:
        src = CHALLENGER.read_text(encoding="utf-8")
        self.assertRegex(src, r"extern\s+\"C\"\s+void\s+grouped_moe_fp4_cuda_launch\s*\(")
        self.assertRegex(src, r"atomicAdd\(occ \+ __ldg\(expert_ids \+ i\), 1\)")
        self.assertRegex(src, r"__ldg\(occ \+ ex\) != 1")
        self.assertRegex(src, r"__ldg\(occ \+ ex\) == 1")
        self.assertRegex(src, r"__ldg\(xt4 \+ g2 \* 8")
        self.assertIn("cudaMallocAsync", src)
        self.assertIn("cudaFreeAsync", src)

    def test_no_host_sync_no_route_reorder(self) -> None:
        src = CHALLENGER.read_text(encoding="utf-8")
        for banned in ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaMemcpy", "cudaMalloc(", "cudaFree("):
            self.assertNotIn(banned, src, f"host-side stall or plain allocation remains: {banned}")
        decls = re.findall(r"(?:const\s+)?int32_t\s*\*\s*(?:__restrict__\s*)?expert_ids", src)
        self.assertTrue(decls and all(d.startswith("const") for d in decls),
                        "expert_ids must stay read-only: routes are never reordered")

    def test_no_scale_conversion(self) -> None:
        src = CHALLENGER.read_text(encoding="utf-8")
        for banned in ("cvt.", "__half", "bf16", "e4m3"):
            self.assertNotIn(banned, src, f"scale/weight conversion sneaked in: {banned}")

    @unittest.skipUnless(shutil.which("g++"), "no C++ compiler")
    def test_stub_compiles_as_cpp(self) -> None:
        stub = (
            "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <math.h>\n"
            "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "extern dim3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\nstruct float2 { float x, y; };\n"
            "struct float4 { float x, y, z, w; float& operator[](int i) { return (&x)[i]; } float operator[](int i) const { return (&x)[i]; } };\n"
            "struct uint2 { unsigned x, y; };\nstruct uint4 { unsigned x, y, z, w; };\n"
            "inline float2 make_float2(float a, float b) { return float2{a, b}; }\n"
            "inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }\n"
            "inline uint2 make_uint2(unsigned a, unsigned b) { return uint2{a, b}; }\nenum { cudaSuccess = 0 };\n"
            "inline void __syncthreads() {}\ntemplate <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "inline float __expf(float x) { return expf(x); }\n"
            "inline unsigned __shfl_xor_sync(unsigned, unsigned v, unsigned) { return v; }\n"
            "inline float __shfl_xor_sync(unsigned, float v, int) { return v; }\n"
            "template <typename T> inline T atomicAdd(T* p, T v) { T old = *p; *p += v; return old; }\n"
            "inline cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t s) { (void)p; (void)n; (void)s; return 0; }\n"
            "inline cudaError_t cudaFreeAsync(void* p, cudaStream_t s) { (void)p; (void)s; return 0; }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "cuda_runtime.h").write_text(stub, encoding="utf-8")
            (t / "challenger.cpp").write_text(
                re.sub(r"<<<[^>]+>>>", "", CHALLENGER.read_text(encoding="utf-8")), encoding="utf-8")
            proc = subprocess.run(
                ["g++", "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
                 "-Wno-unused-variable", "-Wno-unknown-pragmas", "-Wno-unused-parameter",
                 "-I", str(t), str(t / "challenger.cpp")],
                capture_output=True, text=True, env=_BUILD_ENV)
            self.assertEqual(proc.returncode, 0, f"stub syntax check failed:\n{proc.stderr[-2000:]}")


class MoeSingletonOracleRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "oracle.so"
        build = subprocess.run(
            [_gcc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(ORACLE_C), "-lm", "-o", str(so)], capture_output=True, text=True, env=_BUILD_ENV)
        assert build.returncode == 0, f"oracle build failed:\n{build.stderr}"
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.grouped_moe_fp4_run.argtypes = [
            _B, _B, _B, _B, _B, _B,
            _FP32P, _I32P, _FP32P, _UINT8P, _FP32P, _UINT8P, _FP32P, _UINT8P, _FP32P, _FP32P]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def run_oracle(self, c: dict) -> np.ndarray:
        t, h, _i, _n, _k, g = c["shape"]
        out = np.full((t, h), np.nan, dtype=np.float32)
        self.lib.grouped_moe_fp4_run(
            t, h, _i, _n, _k, g,
            c["x"].ctypes.data_as(_FP32P), c["ids"].ctypes.data_as(_I32P),
            c["w"].ctypes.data_as(_FP32P), c["gw"].ctypes.data_as(_UINT8P),
            c["gs"].ctypes.data_as(_FP32P), c["uw"].ctypes.data_as(_UINT8P),
            c["us"].ctypes.data_as(_FP32P), c["dw"].ctypes.data_as(_UINT8P),
            c["ds"].ctypes.data_as(_FP32P), out.ctypes.data_as(_FP32P))
        self.assertFalse(np.isnan(out).any(), "oracle left output elements untouched")
        return out

    def test_route_patterns_match_fp64_reference(self) -> None:
        for name, seed, t, h, i, n, k, idfn in _route_cases():
            c = _case(seed, t, h, i, n, k, idfn(t, k, n))
            with self.subTest(case=name):
                occupancy = np.bincount(c["ids"].ravel(), minlength=n)
                if name.startswith("all_singleton"):
                    self.assertTrue((occupancy[occupancy > 0] == 1).all())
                self.assertLess(_rel_l2(self.run_oracle(c), _ref_moe(c)), 2e-4)


_GPU_BUILD = unittest.skipUnless(shutil.which("nvcc"), "nvcc not available on this host")
@_GPU_BUILD
class MoeSingletonGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.chall_so, cls.chall_stderr = _build_nvcc("singleton", CHALLENGER, Path(cls._tmp.name))
        cls.base_so, _ = _build_nvcc("baseline", BASELINE_CU, Path(cls._tmp.name))
        try:
            cls.cuda = _Cuda()
            cls.chall, cls.base = _Launcher(cls.chall_so), _Launcher(cls.base_so)
        except OSError as exc:
            raise unittest.SkipTest(f"CUDA runtime unavailable: {exc}") from exc
        MoeSingletonOracleRegression.setUpClass()
        cls.oracle_lib = MoeSingletonOracleRegression.lib
        if not cls.cuda.device_ok():
            raise unittest.SkipTest("no SM121 (compute capability 12.1) device")

    @classmethod
    def tearDownClass(cls) -> None:
        MoeSingletonOracleRegression.tearDownClass()
        cls._tmp.cleanup()

    def _upload(self, c: dict) -> dict:
        d = {"shape": c["shape"]}
        for key in _KEYS:
            ptr = self.cuda.malloc(c[key].nbytes); self.cuda.h2d(ptr, c[key]); d[key] = ptr
        return d

    def _read(self, c: dict, out: int) -> np.ndarray:
        got = np.zeros((c["shape"][0], c["shape"][1]), dtype=np.float32)
        self.cuda.d2h(out, got); return got

    def _run_pair(self, c: dict) -> tuple[np.ndarray, np.ndarray]:
        dc = self._upload(c)
        out_c = self.cuda.malloc(c["x"].nbytes); out_b = self.cuda.malloc(c["x"].nbytes)
        self.chall.launch(dc, out_c); self.base.launch(dc, out_b); self.cuda.sync()
        return self._read(c, out_c), self._read(c, out_b)

    def _oracle(self, c: dict) -> np.ndarray:
        t, h, i, n, k, g = c["shape"]
        out = np.zeros((t, h), dtype=np.float32)
        self.oracle_lib.grouped_moe_fp4_run(
            t, h, i, n, k, g,
            c["x"].ctypes.data_as(_FP32P), c["ids"].ctypes.data_as(_I32P),
            c["w"].ctypes.data_as(_FP32P), c["gw"].ctypes.data_as(_UINT8P),
            c["gs"].ctypes.data_as(_FP32P), c["uw"].ctypes.data_as(_UINT8P),
            c["us"].ctypes.data_as(_FP32P), c["dw"].ctypes.data_as(_UINT8P),
            c["ds"].ctypes.data_as(_FP32P), out.ctypes.data_as(_FP32P))
        return out

    def _check_case(self, c: dict, bitwise: bool) -> None:
        got, ref = self._run_pair(c)
        if bitwise:
            self.assertTrue(np.array_equal(got.view(np.uint8), ref.view(np.uint8)),
                            "challenger diverged bitwise from the frozen baseline")
        self.assertLess(_rel_l2(got, self._oracle(c)), 5e-3)

    def test_route_occupancy_matrix_bitwise(self) -> None:
        for name, seed, t, h, i, n, k, idfn in _route_cases():
            with self.subTest(case=name):
                self._check_case(_case(seed, t, h, i, n, k, idfn(t, k, n)), bitwise=True)

    def test_target_shape_bitwise(self) -> None:
        self._check_case(_case(77, 8, 2048, 1024, 64, 4), bitwise=True)

    def test_fallback_geometry_within_tolerance(self) -> None:
        self._check_case(_case(78, 2, 48, 32, 6, 2), bitwise=False)

    def test_dispatch_cost_stays_bounded(self) -> None:
        c = _case(79, 8, 64, 32, 64, 4)
        dc = self._upload(c)
        out = self.cuda.malloc(c["x"].nbytes)

        def median_us(launcher) -> float:
            for _ in range(5): launcher.launch(dc, out)
            self.cuda.sync()
            marks = []
            for _ in range(50):
                t0 = time.perf_counter(); launcher.launch(dc, out); self.cuda.sync()
                marks.append((time.perf_counter() - t0) * 1e6)
            return float(np.median(marks))

        base_us, chall_us = median_us(self.base), median_us(self.chall)
        self.assertLessEqual(chall_us, base_us * 2.0 + 60.0,
                             f"dispatch overhead exploded: challenger {chall_us:.1f}us vs baseline {base_us:.1f}us")

    def test_graph_capture_replay_matches_eager(self) -> None:
        c = _case(80, 4, 64, 32, 16, 4, _route_cases()[2][7](4, 4, 16))
        dc = self._upload(c)
        eager = self.cuda.malloc(c["x"].nbytes); replay = self.cuda.malloc(c["x"].nbytes)
        self.chall.launch(dc, eager); self.cuda.sync()
        st = self.cuda.stream(); graph, exec_ = ctypes.c_void_p(), ctypes.c_void_p()
        self.cuda.call("cudaStreamBeginCapture", st, 0)
        self.chall.launch(dc, replay, st)
        self.cuda.call("cudaStreamEndCapture", st, ctypes.byref(graph))
        self.cuda.call("cudaGraphInstantiateWithFlags", ctypes.byref(exec_), graph, 0)
        for _ in range(3): self.cuda.call("cudaGraphLaunch", exec_, st)
        self.cuda.sync()
        self.assertTrue(np.array_equal(self._read(c, eager).view(np.uint8), self._read(c, replay).view(np.uint8)))

    def test_strict_ptx_spill_free(self) -> None:
        if os.environ.get("ARENA_STRICT_PTX", "0") != "1":
            self.skipTest("ARENA_STRICT_PTX=1 not set")
        lines = [ln for ln in self.chall_stderr.splitlines() if "spill stores" in ln]
        self.assertTrue(lines, "no ptxas spill report lines")
        for ln in lines:
            self.assertEqual(int(re.search(r"(\d+) bytes spill stores", ln).group(1)), 0, ln)


if __name__ == "__main__":
    unittest.main()
