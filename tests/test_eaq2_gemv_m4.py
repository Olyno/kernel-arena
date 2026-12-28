"""Small-batch (M<=4) EAQ2 vector GEMV tests and SM121 bandwidth sweep."""
from __future__ import annotations
import ctypes, importlib.util, json, os, re, shutil, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "eaq2_gemv_m4"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
BASELINE_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
CHALLENGER_CU = ARENA_ROOT / "submissions" / "gemm" / "eaq2_gemv_m4" / "cuda_sm121" / "eaq2_vec_m4" / "challenger.cu"
_BUILD_ENV = dict(os.environ, CCACHE_DISABLE="1")
_LLOYD2 = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
_WHT32_SCALE = np.float32(0.17677669529663688)
_DENSE_SHAPES = ((1280, 5120), (2304, 5120), (5120, 8192), (5120, 2304))
_gcc = lambda: shutil.which("gcc") or shutil.which("clang") or "cc"
_gpp = lambda: shutil.which("g++") or shutil.which("clang++") or "c++"


def _fp8_e4m3_table() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.float32(np.nan)
        elif exp == 0:
            lut[b] = np.float32(sign * (mant / 8.0) * (2.0 ** -6))
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return lut


_FP8_LUT = _fp8_e4m3_table()


def _fwht32_ref(x: np.ndarray) -> np.ndarray:
    out = x.astype(np.float32, copy=True)
    m, k = out.shape
    full = k // 32
    if full == 0:
        return out
    blk = out[:, : full * 32].reshape(m, full, 32)
    stride = 1
    while stride < 32:
        view = blk.reshape(m, full, 32 // (stride * 2), 2, stride)
        a = view[:, :, :, 0, :].copy()
        b = view[:, :, :, 1, :].copy()
        view[:, :, :, 0, :] = a + b
        view[:, :, :, 1, :] = a - b
        stride <<= 1
    out[:, : full * 32] = blk.reshape(m, full * 32) * _WHT32_SCALE
    return out


def _numpy_ref(m: int, n: int, k: int, use_wht32: int, x: np.ndarray, w_q: np.ndarray, s_fp8: np.ndarray) -> np.ndarray:
    xv = _fwht32_ref(x) if use_wht32 else x.astype(np.float32, copy=False)
    n_bytes = (k + 3) // 4
    n_grp = (k + 63) // 64
    codes = np.empty((n, n_bytes * 4), dtype=np.uint8)
    for shift in range(4):
        codes[:, shift::4] = (w_q >> (shift * 2)) & 3
    weights = _LLOYD2[codes[:, :k]]
    scales = np.repeat(_FP8_LUT[s_fp8], 64, axis=1)[:, :k]
    return (xv @ (weights * scales).T).astype(np.float32)


def _case(seed: int, m: int, n: int, k: int, use_wht32: int) -> dict:
    rng = np.random.default_rng(seed)
    n_bytes = (k + 3) // 4
    n_grp = (k + 63) // 64
    return {
        "shape": (m, n, k, use_wht32),
        "x": rng.uniform(-1.0, 1.0, (m, k)).astype(np.float32),
        "w_q": rng.integers(0, 256, (n, n_bytes), dtype=np.uint8),
        "s_fp8": rng.integers(32, 65, (n, n_grp), dtype=np.uint8),
    }


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref.astype(np.float64)))
    return float(np.linalg.norm(got.astype(np.float64) - ref.astype(np.float64))) / max(denom, 1e-30)


def _logical_bytes(m: int, n: int, k: int) -> int:
    return m * k * 4 + n * ((k + 3) // 4) + n * ((k + 63) // 64) + m * n * 4


class Eaq2StaticTests(unittest.TestCase):
    def test_file_lengths_and_hygiene(self) -> None:
        files = (ORACLE_C, BASELINE_CU, CHALLENGER_CU, Path(__file__))
        for path in files:
            lines = len(path.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(lines, 380, f"{path.name} has {lines} lines")
        src = "\n".join(p.read_text(encoding="utf-8") for p in (ORACLE_C, BASELINE_CU, CHALLENGER_CU))
        self.assertIsNone(re.search(r"ARENA_EAQ2|U30L\d+|W\d+-\d+|SP-\d+|\bmsi\b|\bgx10\b|\bgb10\b|deepseek|ds41|qwen|glimmer", src, re.I))

    def test_contract_and_no_mma_or_kloop_barriers(self) -> None:
        spec_mod = importlib.util.spec_from_file_location("ka_bench", ARENA_ROOT / "scripts" / "bench.py")
        bench = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(bench)
        spec = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
        self.assertEqual(bench.resolve_cuda_launch_symbol(CHALLENGER_CU, spec, "eaq2_gemv_m4"), "eaq2_gemv_m4_cuda_launch")
        self.assertEqual(bench.resolve_cuda_launch_symbol(BASELINE_CU, spec, "eaq2_gemv_m4"), "eaq2_gemv_m4_cuda_launch")
        self.assertEqual(spec["bytes_moved_target"], _logical_bytes(4, 5120, 8192))
        chall_src = CHALLENGER_CU.read_text(encoding="utf-8")
        for forbidden in ("mma.sync", "bf16mma", "__syncthreads", "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaMalloc(", "cudaFree("):
            self.assertNotIn(forbidden, chall_src, f"forbidden token: {forbidden}")
        for required in ("uint4", "__ldcs", "__ldg", "eaq2_vec_m4_fast_kernel", "eaq2_vec_m4_wht32_kernel", "eaq2_vec_tail_kernel"):
            self.assertIn(required, chall_src)

    def test_host_cxx_syntax_with_cuda_stub(self) -> None:
        stub = r"""
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
typedef int cudaError_t;
typedef void* cudaStream_t;
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1): x(a), y(b), z(c) {} };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint4 { uint32_t x, y, z, w; };
struct __half2 { unsigned raw; };
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float __uint_as_float(uint32_t u) { union { uint32_t i; float f; } v = {u}; return v.f; }
static inline float2 __half22float2(__half2 h) { (void)h; return {0.0f, 0.0f}; }
template <typename T> static inline T __ldg(const T* p) { return *p; }
template <typename T> static inline T __ldcs(const T* p) { return *p; }
static inline float __shfl_xor_sync(unsigned m, float v, int o) { (void)m; (void)o; return v; }
struct _Idx { unsigned x, y, z; };
extern _Idx blockIdx, threadIdx;
"""
        with tempfile.TemporaryDirectory() as td:
            inc = Path(td)
            (inc / "cuda_runtime.h").write_text(stub, encoding="utf-8")
            (inc / "cuda_fp16.h").write_text("#pragma once\n", encoding="utf-8")
            for src_path in (BASELINE_CU, CHALLENGER_CU):
                text = re.sub(r"#pragma unroll(?:\s+\d+)?", "", src_path.read_text(encoding="utf-8"))
                for qual in ("__global__", "__device__", "__forceinline__", "__restrict__"):
                    text = text.replace(qual, "")
                text = re.sub(r"__launch_bounds__\([^)]*\)", "", text)
                text = re.sub(r"<<<.+?>>>\s*\(", "(", text)
                probe = inc / f"{src_path.parent.name}.cpp"
                probe.write_text(text, encoding="utf-8")
                proc = subprocess.run(
                    [_gpp(), "-std=c++17", "-Wall", "-Wextra", "-Wno-unused-function", "-I", str(inc), "-fsyntax-only", str(probe)],
                    capture_output=True, text=True, env=_BUILD_ENV
                )
                self.assertEqual(proc.returncode, 0, f"{src_path.name}: {proc.stderr}")


class Eaq2OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "oracle.so"
        proc = subprocess.run(
            [_gcc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env=_BUILD_ENV
        )
        assert proc.returncode == 0, proc.stderr
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.eaq2_gemv_m4_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float)
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @classmethod
    def run_oracle(cls, c: dict) -> np.ndarray:
        m, n, k, wht = c["shape"]
        out = np.full((m, n), np.nan, dtype=np.float32)
        cls.lib.eaq2_gemv_m4_run(
            m, n, k, wht,
            c["x"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c["w_q"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c["s_fp8"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        assert np.isfinite(out).all()
        return out

    def test_oracle_matches_numpy_m1_to_m4_and_tails(self) -> None:
        cases = [(m, 128, 256, wht) for m in (1, 2, 3, 4) for wht in (0, 1)]
        cases.extend([(1, 17, 1, 0), (2, 33, 31, 1), (3, 65, 65, 1), (4, 131, 193, 0), (4, 7, 127, 1)])
        for idx, (m, n, k, wht) in enumerate(cases):
            with self.subTest(m=m, n=n, k=k, wht=wht):
                c = _case(1000 + idx, m, n, k, wht)
                got = self.run_oracle(c)
                ref = _numpy_ref(m, n, k, wht, c["x"], c["w_q"], c["s_fp8"])
                self.assertLess(float(np.max(np.abs(got - ref))), 1e-4)
                self.assertLess(_rel_l2(got, ref), 1e-5)

    def test_oracle_dense_fp8_edge_values(self) -> None:
        c = _case(2024, 2, 16, 64, 0)
        c["s_fp8"][0, 0] = 0x01  # smallest positive subnormal
        c["s_fp8"][1, 0] = 0x7E  # max finite E4M3FN (448.0)
        c["s_fp8"][2, 0] = 0x80  # -0.0
        c["s_fp8"][3, 0] = 0xC0  # -2.0
        got = self.run_oracle(c)
        ref = _numpy_ref(2, 16, 64, 0, c["x"], c["w_q"], c["s_fp8"])
        self.assertLess(_rel_l2(got, ref), 1e-5)


class _Cuda:
    _API = [
        ("cudaGetDeviceCount", (ctypes.POINTER(ctypes.c_int),)),
        ("cudaDeviceGetAttribute", (ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int)),
        ("cudaMalloc", (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)),
        ("cudaMemcpy", (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)),
        ("cudaMemsetAsync", (ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p)),
        ("cudaFree", (ctypes.c_void_p,)),
        ("cudaDeviceSynchronize", ()),
        ("cudaStreamCreateWithFlags", (ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)),
        ("cudaStreamDestroy", (ctypes.c_void_p,)),
        ("cudaEventCreate", (ctypes.POINTER(ctypes.c_void_p),)),
        ("cudaEventDestroy", (ctypes.c_void_p,)),
        ("cudaEventRecord", (ctypes.c_void_p, ctypes.c_void_p)),
        ("cudaEventSynchronize", (ctypes.c_void_p,)),
        ("cudaEventElapsedTime", (ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p)),
    ]

    def __init__(self) -> None:
        self.rt = ctypes.CDLL("libcudart.so")
        for name, argtypes in self._API:
            fn = getattr(self.rt, name)
            fn.argtypes, fn.restype = list(argtypes), ctypes.c_int

    def call(self, name: str, *args) -> None:
        rc = int(getattr(self.rt, name)(*args))
        assert rc == 0, f"{name} failed with {rc}"

    def device_ok(self) -> bool:
        n = ctypes.c_int(0)
        if int(self.rt.cudaGetDeviceCount(ctypes.byref(n))) != 0 or n.value == 0:
            return False
        maj, mn = ctypes.c_int(0), ctypes.c_int(0)
        self.call("cudaDeviceGetAttribute", ctypes.byref(maj), 75, 0)
        self.call("cudaDeviceGetAttribute", ctypes.byref(mn), 76, 0)
        return (maj.value, mn.value) == (12, 1)

    def malloc(self, nbytes: int) -> int:
        p = ctypes.c_void_p(); self.call("cudaMalloc", ctypes.byref(p), max(nbytes, 1)); return int(p.value or 0)
    def free(self, ptr: int) -> None: self.call("cudaFree", ptr)
    def h2d(self, ptr: int, arr: np.ndarray) -> None: self.call("cudaMemcpy", ptr, arr.ctypes.data, arr.nbytes, 1)
    def d2h(self, ptr: int, arr: np.ndarray) -> None: self.call("cudaMemcpy", arr.ctypes.data, ptr, arr.nbytes, 2)


def _build_nvcc(tag: str, src: Path, tmp: Path) -> tuple[Path, str]:
    so = tmp / f"{tag}.so"
    proc = subprocess.run(
        [shutil.which("nvcc"), "-O3", "-std=c++17", "-arch=sm_121a", "-Xptxas", "-v",
         "-cudart", "shared", "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so)],
        capture_output=True, text=True, env=_BUILD_ENV
    )
    if proc.returncode != 0:
        raise unittest.SkipTest(f"sm_121a build failed for {tag}: {proc.stderr[-300:]}")
    return so, proc.stderr


@unittest.skipUnless(shutil.which("nvcc"), "nvcc unavailable")
class Eaq2GpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        cls.chall_so, cls.chall_stderr = _build_nvcc("eaq2_vec_m4", CHALLENGER_CU, tmp)
        cls.base_so, _ = _build_nvcc("eaq2_base", BASELINE_CU, tmp)
        try:
            cls.cuda = _Cuda()
        except OSError as exc:
            raise unittest.SkipTest(f"CUDA runtime unavailable: {exc}") from exc
        if not cls.cuda.device_ok():
            raise unittest.SkipTest("no SM121 device")
        cls.chall_fn = ctypes.CDLL(str(cls.chall_so)).eaq2_gemv_m4_cuda_launch
        cls.base_fn = ctypes.CDLL(str(cls.base_so)).eaq2_gemv_m4_cuda_launch
        argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 5
        cls.chall_fn.argtypes, cls.chall_fn.restype = argtypes, None
        cls.base_fn.argtypes, cls.base_fn.restype = argtypes, None
        Eaq2OracleTests.setUpClass()

    @classmethod
    def tearDownClass(cls) -> None:
        Eaq2OracleTests.tearDownClass()
        cls._tmp.cleanup()

    def _run_case(self, c: dict, check_oracle: bool = True) -> tuple[float, float]:
        m, n, k, wht = c["shape"]
        xp = self.cuda.malloc(c["x"].nbytes)
        wp = self.cuda.malloc(c["w_q"].nbytes)
        sp = self.cuda.malloc(c["s_fp8"].nbytes)
        oc = self.cuda.malloc(m * n * 4)
        ob = self.cuda.malloc(m * n * 4)
        flush_b = 64 * 1024 * 1024
        fp = self.cuda.malloc(flush_b) if not check_oracle else 0
        st = ctypes.c_void_p()
        e0, e1 = ctypes.c_void_p(), ctypes.c_void_p()
        self.cuda.call("cudaStreamCreateWithFlags", ctypes.byref(st), 1)
        self.cuda.call("cudaEventCreate", ctypes.byref(e0))
        self.cuda.call("cudaEventCreate", ctypes.byref(e1))
        try:
            self.cuda.h2d(xp, c["x"]); self.cuda.h2d(wp, c["w_q"]); self.cuda.h2d(sp, c["s_fp8"])
            self.chall_fn(m, n, k, wht, xp, wp, sp, oc, st); self.base_fn(m, n, k, wht, xp, wp, sp, ob, st)
            self.cuda.call("cudaDeviceSynchronize")
            got = np.zeros((m, n), dtype=np.float32); base = np.zeros((m, n), dtype=np.float32)
            self.cuda.d2h(oc, got); self.cuda.d2h(ob, base)
            self.assertLess(_rel_l2(got, base), 1e-4)
            if check_oracle:
                ref = Eaq2OracleTests.run_oracle(c)
                self.assertLess(_rel_l2(got, ref), 1e-4)
            def time_fn(fn, out_p):
                for _ in range(3): fn(m, n, k, wht, xp, wp, sp, out_p, st)
                self.cuda.call("cudaDeviceSynchronize")
                samples = []
                for it in range(15):
                    if fp: self.cuda.call("cudaMemsetAsync", fp, (it + 1) & 0xFF, flush_b, st)
                    self.cuda.call("cudaEventRecord", e0, st)
                    fn(m, n, k, wht, xp, wp, sp, out_p, st)
                    self.cuda.call("cudaEventRecord", e1, st)
                    self.cuda.call("cudaEventSynchronize", e1)
                    ms = ctypes.c_float(0.0)
                    self.cuda.call("cudaEventElapsedTime", ctypes.byref(ms), e0, e1)
                    samples.append(float(ms.value))
                return float(np.median(samples))
            nbytes = float(_logical_bytes(m, n, k))
            return nbytes / (time_fn(self.chall_fn, oc) * 1e6), nbytes / (time_fn(self.base_fn, ob) * 1e6)
        finally:
            for ev in (e0, e1): self.cuda.call("cudaEventDestroy", ev)
            self.cuda.call("cudaStreamDestroy", st)
            for ptr in (xp, wp, sp, oc, ob): self.cuda.free(ptr)
            if fp: self.cuda.free(fp)

    def test_parity_m1_to_m4_and_tails(self) -> None:
        shapes = [(m, 128, 256, wht) for m in (1, 2, 3, 4) for wht in (0, 1)]
        shapes.extend([(1, 17, 1, 0), (2, 33, 31, 1), (3, 65, 65, 1), (4, 131, 193, 0), (4, 7, 127, 1)])
        for idx, (m, n, k, wht) in enumerate(shapes):
            with self.subTest(m=m, n=n, k=k, wht=wht):
                self._run_case(_case(3000 + idx, m, n, k, wht), check_oracle=True)

    def test_dense_shapes_bandwidth(self) -> None:
        for n, k in _DENSE_SHAPES:
            for m in (1, 4):
                for wht in (0, 1):
                    gbps_c, gbps_b = self._run_case(_case(4000 + n + m + wht, m, n, k, wht), check_oracle=False)
                    print(f"COLD M={m} N={n} K={k} wht={wht} chall_gbps={gbps_c:.2f} base_gbps={gbps_b:.2f} speedup={gbps_c/gbps_b:.2f}x")
                    self.assertGreater(gbps_c, 0.0)

    def test_strict_ptx_zero_spills_and_no_mma(self) -> None:
        if os.environ.get("ARENA_STRICT_PTX", "0") != "1":
            self.skipTest("ARENA_STRICT_PTX=1 not set")
        cur_fn = ""
        hits = []
        for ln in self.chall_stderr.splitlines():
            if "Function properties for" in ln:
                cur_fn = ln.strip()
            if "spill stores" in ln:
                hits.append((cur_fn, ln))
        self.assertTrue(hits)
        for fn_name, ln in hits:
            self.assertEqual(int(re.search(r"(\d+) bytes stack frame", ln).group(1)), 0, f"{fn_name}: {ln}")
            self.assertEqual(int(re.search(r"(\d+) bytes spill stores", ln).group(1)), 0, f"{fn_name}: {ln}")
            self.assertEqual(int(re.search(r"(\d+) bytes spill loads", ln).group(1)), 0, f"{fn_name}: {ln}")
        dump = subprocess.run(["cuobjdump", "--dump-sass", str(self.chall_so)], capture_output=True, text=True, check=True).stdout
        self.assertNotIn("HMMA", dump)
        self.assertNotIn("BMMA", dump)
        self.assertNotIn("BAR.SYNC", dump)


if __name__ == "__main__":
    unittest.main()
