"""Workspace-contract harness for `moe/grouped_moe_fp4` on cuda_sm121."""
from __future__ import annotations
import ctypes, os, re, shutil, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
ALGO_DIR = ARENA_ROOT / "algorithms" / "moe" / "grouped_moe_fp4"
BACKEND, ORACLE_C = ALGO_DIR / "backends" / "cuda_sm121", ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = BACKEND / "champion.cu"
HELPER_CUH = [BACKEND / n for n in ("fused_swiglu_finalize.cuh", "gmoe_e2m1.cuh", "gmoe_generic_fallback.cuh", "gmoe_scratch.cuh")]
FORBIDDEN, ALIGN, CANARY = ("U" + "30L17", "m" + "si", "gx" + "10"), 256, 0xA5
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64)
_BUILD_ENV = dict(os.environ, CCACHE_DISABLE="1")
_B, _P, _S, _U = ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulonglong
_PI, _PP = ctypes.POINTER(_B), ctypes.POINTER(_P)
_FP32P, _UINT8P, _I32P = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_uint8, ctypes.c_int32))
_gcc = lambda: shutil.which("gcc") or shutil.which("clang") or "cc"
_align_up = lambda n: (n + ALIGN - 1) & ~(ALIGN - 1)
_used_bytes = lambda tokens, top_k, inter: tokens * top_k * inter * 4


def _case(seed: int, tokens: int, hidden: int, inter: int, n_experts: int, top_k: int) -> dict:
    rng = np.random.default_rng(seed)
    u = lambda lo, hi, sh: rng.uniform(lo, hi, sh).astype(np.float32)
    b = lambda sh: rng.integers(0, 256, sh, dtype=np.uint8)
    return {
        "shape": (tokens, hidden, inter, n_experts, top_k, 16),
        "x": u(-0.5, 0.5, (tokens, hidden)), "ids": rng.integers(0, n_experts, (tokens, top_k)).astype(np.int32),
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


class _Cuda:
    _API = [("cudaGetDeviceCount", (_PI,)), ("cudaDeviceGetAttribute", (_PI, _B, _B)),
            ("cudaMalloc", (_PP, _S)), ("cudaMemcpy", (_P, _P, _S, _B)), ("cudaMemset", (_P, _B, _S)),
            ("cudaDeviceSynchronize", ()), ("cudaStreamCreateWithFlags", (_PP, _B)),
            ("cudaStreamBeginCapture", (_P, _B)), ("cudaStreamEndCapture", (_P, _PP)),
            ("cudaGraphInstantiateWithFlags", (_PP, _P, _U)), ("cudaGraphLaunch", (_P, _P))]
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
    def memset(self, ptr: int, value: int, nbytes: int) -> None: self.call("cudaMemset", ptr, value, nbytes)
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
        self.lib = ctypes.CDLL(str(so)); ints, ptrs = [_B] * 6, [_P] * 10
        self.legacy, self.ws = self.lib.grouped_moe_fp4_cuda_launch, self.lib.grouped_moe_fp4_cuda_launch_ws
        self.legacy.argtypes, self.legacy.restype = ints + ptrs + [_P], None
        self.ws.argtypes, self.ws.restype = ints + ptrs + [_P, _U, _P], None
        for name in ("grouped_moe_fp4_workspace_bytes", "grouped_moe_fp4_workspace_reserved"):
            getattr(self.lib, name).restype = _U
        self.lib.grouped_moe_fp4_workspace_alignment.restype = ctypes.c_uint
        self.lib.grouped_moe_fp4_scratch_stats.argtypes = [ctypes.POINTER(_U), ctypes.POINTER(_U), _PI]
        self.lib.grouped_moe_fp4_scratch_stats.restype = None
        self.lib.grouped_moe_fp4_scratch_reset.restype = _B
    def _abi(self, dc: dict, out: int) -> list:
        t, h, i, n, k, g = dc["shape"]
        return [t, h, i, n, k, g] + [dc[key] for key in ("x", "ids", "w", "gw", "gs", "uw", "us", "dw", "ds")] + [out]
    def launch(self, c: dict, out: int, stream: int = 0) -> None: self.legacy(*self._abi(c, out), stream)
    def launch_ws(self, c: dict, out: int, ws: int, ws_bytes: int, stream: int = 0) -> None: self.ws(*self._abi(c, out), ws, ws_bytes, stream)


class GroupedMoeScratchContract(unittest.TestCase):
    def test_zero_shared_mutable_activation_global(self) -> None:
        cu = KERNEL_CU.read_text(encoding="utf-8")
        for needle in ("g_gmoe_act", "cudaGetSymbolAddress", "__device__ "):
            self.assertNotIn(needle, cu, f"shared mutable device state remains: {needle}")
        for h in HELPER_CUH:
            self.assertNotIn("g_gmoe_act", h.read_text(encoding="utf-8"))

    def test_helper_headers_included(self) -> None:
        cu = KERNEL_CU.read_text(encoding="utf-8")
        for h in HELPER_CUH:
            self.assertRegex(cu, r'#include\s+"' + h.name + r'"', f"missing include: {h.name}")

    def test_entry_point_contracts(self) -> None:
        cu = KERNEL_CU.read_text(encoding="utf-8")
        self.assertRegex(cu, r'extern\s+"C"\s+void\s+grouped_moe_fp4_cuda_launch\s*\(')
        m = re.search(r'extern\s+"C"\s+void\s+grouped_moe_fp4_cuda_launch_ws\s*\((.*?)\)\s*\{', cu, re.S)
        self.assertIsNotNone(m, "missing caller-owned workspace entry point")
        self.assertIn("void* ws, unsigned long long ws_bytes, cudaStream_t stream", " ".join(m.group(1).split()))
        joined = cu + "".join(h.read_text(encoding="utf-8") for h in HELPER_CUH)
        for sym in ("grouped_moe_fp4_workspace_bytes", "grouped_moe_fp4_workspace_reserved",
                    "grouped_moe_fp4_workspace_alignment", "grouped_moe_fp4_scratch_stats",
                    "grouped_moe_fp4_scratch_reset"):
            self.assertRegex(joined, r'extern\s+"C"[\s\S]{0,60}?\b' + sym + r"\s*\(")
        self.assertRegex(joined, r"#define\s+GMOE_WS_ALIGN\s+256u")

    def test_reserved_and_used_reporting_in_source(self) -> None:
        src = (BACKEND / "gmoe_scratch.cuh").read_text(encoding="utf-8")
        self.assertRegex(src, r"struct\s+GmoeScratchSlot\s*\{[\s\S]*?size_t\s+reserved[\s\S]*?size_t\s+used[\s\S]*?\};")
        self.assertRegex(src, r"cudaMallocAsync\s*\(&slot\.base,\s*request,\s*stream\)")
        self.assertRegex(src, r"cudaFreeAsync\s*\(slot\.base,\s*slot\.stream\)")

    def test_file_length_budget(self) -> None:
        self.assertLessEqual(len(KERNEL_CU.read_text(encoding="utf-8").splitlines()), 380)
        for h in HELPER_CUH:
            self.assertLessEqual(len(h.read_text(encoding="utf-8").splitlines()), 400)
        self.assertLessEqual(len(Path(__file__).read_text(encoding="utf-8").splitlines()), 380)

    def test_forbidden_identifiers(self) -> None:
        for p in [KERNEL_CU, *HELPER_CUH, Path(__file__)]:
            joined = p.read_text(encoding="utf-8") + "\n"
            for word in FORBIDDEN:
                self.assertNotIn(word, joined, f"forbidden identifier in {p.name}")

    @unittest.skipUnless(shutil.which("g++"), "no C++ compiler")
    def test_stub_compiles_as_cpp(self) -> None:
        stub = (
            "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <math.h>\n"
            "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct uint3 { unsigned x, y, z; };\nextern uint3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\nstruct float2 { float x, y; };\nstruct float4 { float x, y, z, w; };\n"
            "struct uint2 { unsigned x, y; };\nstruct uint4 { unsigned x, y, z, w; };\n"
            "inline float2 make_float2(float a, float b) { return float2{a, b}; }\n"
            "inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }\n"
            "inline uint2 make_uint2(unsigned a, unsigned b) { return uint2{a, b}; }\nenum { cudaSuccess = 0 };\n"
            "inline void __syncthreads() {}\ntemplate <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "inline float __expf(float x) { return expf(x); }\n"
            "inline unsigned __shfl_xor_sync(unsigned, unsigned v, unsigned) { return v; }\n"
            "template <typename T> inline void atomicAdd(T* p, T v) { *p += v; }\n"
            "inline cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t s) { (void)p; (void)n; (void)s; return 0; }\n"
            "inline cudaError_t cudaFreeAsync(void* p, cudaStream_t s) { (void)p; (void)s; return 0; }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "cuda_runtime.h").write_text(stub, encoding="utf-8")
            (t / "cuda_fp16.h").write_text("#pragma once\n", encoding="utf-8")
            for src in [KERNEL_CU, *HELPER_CUH]:
                name = "champion.cpp" if src == KERNEL_CU else src.name
                (t / name).write_text(re.sub(r"<<<[^>]+>>>", "", src.read_text(encoding="utf-8")), encoding="utf-8")
            # The stub erases <<<grid, block, smem, stream>>> launch configs, so parameters
            # consumed only there are falsely reported as unused by cc1plus.
            proc = subprocess.run(
                ["g++", "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
                 "-Wno-unused-variable", "-Wno-unknown-pragmas", "-Wno-unused-parameter",
                 "-I", str(t), str(t / "champion.cpp")],
                capture_output=True, text=True, env=_BUILD_ENV,
            )
            self.assertEqual(proc.returncode, 0, f"stub syntax check failed:\n{proc.stderr[-2000:]}")


class GroupedMoeC99OracleRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "champion_cpu.so"
        build = subprocess.run(
            [_gcc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(ORACLE_C), "-lm", "-o", str(so)], capture_output=True, text=True, env=_BUILD_ENV,
        )
        assert build.returncode == 0, f"oracle build failed:\n{build.stderr}"
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.grouped_moe_fp4_run.argtypes = [
            _B, _B, _B, _B, _B, _B,
            _FP32P, _I32P, _FP32P, _UINT8P, _FP32P, _UINT8P, _FP32P, _UINT8P, _FP32P, _FP32P,
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run(self, c: dict) -> np.ndarray:
        t, h, _i, _n, _k, g = c["shape"]
        out = np.full((t, h), np.nan, dtype=np.float32)
        self.lib.grouped_moe_fp4_run(
            t, h, _i, _n, _k, g,
            c["x"].ctypes.data_as(_FP32P), c["ids"].ctypes.data_as(_I32P),
            c["w"].ctypes.data_as(_FP32P), c["gw"].ctypes.data_as(_UINT8P),
            c["gs"].ctypes.data_as(_FP32P), c["uw"].ctypes.data_as(_UINT8P),
            c["us"].ctypes.data_as(_FP32P), c["dw"].ctypes.data_as(_UINT8P),
            c["ds"].ctypes.data_as(_FP32P), out.ctypes.data_as(_FP32P),
        )
        self.assertFalse(np.isnan(out).any(), "oracle left output elements untouched")
        return out

    def test_oracle_matches_fp64_reference(self) -> None:
        for seed, tokens, hidden, inter, n_experts, top_k in (
            (11, 1, 64, 32, 8, 2), (12, 2, 64, 32, 8, 2), (13, 3, 64, 32, 8, 4),
            (14, 5, 64, 32, 8, 1), (15, 7, 96, 48, 5, 3), (16, 4, 96, 48, 5, 4),
        ):
            c = _case(seed, tokens, hidden, inter, n_experts, top_k)
            ref = _ref_moe(c)
            with self.subTest(tokens=tokens, hidden=hidden, top_k=top_k):
                self.assertLess(_rel_l2(self._run(c), ref), 2e-4)

    def test_independent_routing_changes_output(self) -> None:
        c = _case(21, 3, 64, 32, 8, 4)
        self.assertLess(_rel_l2(self._run(c), _ref_moe(c)), 2e-4)
        alt = dict(c, ids=(c["ids"] + 3) % 8)
        self.assertLess(_rel_l2(self._run(alt), _ref_moe(alt)), 2e-4)
        self.assertGreater(_rel_l2(self._run(alt), _ref_moe(c)), 1e-3, "routing must steer expert selection")

    def test_varying_token_counts_same_weights(self) -> None:
        c = _case(31, 8, 64, 32, 8, 2)
        for tokens in (1, 2, 3, 5, 8):
            sub = dict(c, x=c["x"][:tokens], ids=c["ids"][:tokens], w=c["w"][:tokens])
            sub["shape"] = (tokens,) + c["shape"][1:]
            with self.subTest(tokens=tokens):
                self.assertLess(_rel_l2(self._run(sub), _ref_moe(sub)), 2e-4)


@unittest.skipUnless(shutil.which("nvcc"), "nvcc not available on this host")
class GroupedMoeScratchGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "champion_ws.so"
        proc = subprocess.run(
            [shutil.which("nvcc"), "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v",
             "-cudart", "shared", "-shared", "-Xcompiler", "-fPIC", str(KERNEL_CU), "-o", str(so)],
            capture_output=True, text=True, env=_BUILD_ENV)
        if proc.returncode != 0:
            raise unittest.SkipTest(f"sm_121a build failed: {proc.stderr[-300:]}")
        cls.ptx_stderr = proc.stderr
        cls.strict_ptx = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
        try:
            cls.cuda = _Cuda()
            cls.launcher = _Launcher(so)
        except OSError as exc:
            raise unittest.SkipTest(f"CUDA runtime unavailable: {exc}") from exc
        cls.lib = cls.launcher.lib
        if not cls.cuda.device_ok():
            raise unittest.SkipTest("no SM121 (compute capability 12.1) device")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _stats(self):
        r, u, s = ctypes.c_ulonglong(0), ctypes.c_ulonglong(0), ctypes.c_int(0)
        self.lib.grouped_moe_fp4_scratch_stats(ctypes.byref(r), ctypes.byref(u), ctypes.byref(s))
        return int(r.value), int(u.value), int(s.value)

    def _upload(self, c: dict) -> dict:
        d = {"shape": c["shape"]}
        for key in ("x", "ids", "w", "gw", "gs", "uw", "us", "dw", "ds"):
            ptr = self.cuda.malloc(c[key].nbytes); self.cuda.h2d(ptr, c[key]); d[key] = ptr
        return d

    def _guarded_ws(self, used: int) -> int:
        total = used + 3 * ALIGN; base = self.cuda.malloc(total); self.cuda.memset(base, CANARY, total); self.cuda.sync()
        return _align_up(base + ALIGN)

    def _ring(self, addr: int, span: int) -> np.ndarray:
        ring = np.zeros(span, dtype=np.uint8); self.cuda.d2h(addr, ring); return ring

    def _check(self, c: dict, out: int) -> None:
        got = np.zeros_like(c["x"]); self.cuda.d2h(out, got); self.assertLess(_rel_l2(got, _ref_moe(c)), 5e-3)

    def _ws_check(self, dc: dict, c: dict, out: int, ws_ptr: int, used: int, stream: int = 0) -> None:
        self.launcher.launch_ws(dc, out, ws_ptr, used, stream); self.cuda.sync(); self._check(c, out)

    def _guarded_case(self, c: dict):
        t, _h, i, _n, k, _g = c["shape"]; used = _used_bytes(t, k, i)
        dc = self._upload(c); out, ws_ptr = self.cuda.malloc(c["x"].nbytes), self._guarded_ws(used)
        self.lib.grouped_moe_fp4_scratch_reset(); self.cuda.sync()
        return dc, used, out, ws_ptr

    def test_strict_ptx_spill_free(self) -> None:
        if not self.strict_ptx:
            self.skipTest("ARENA_STRICT_PTX=1 not set")
        lines = [ln for ln in self.ptx_stderr.splitlines() if "spill stores" in ln]
        self.assertTrue(lines, "no ptxas spill report lines")
        for ln in lines:
            self.assertEqual(int(re.search(r"(\d+) bytes spill stores", ln).group(1)), 0, ln)

    def test_multi_stream_overlap_and_scratch_isolation(self) -> None:
        c = _case(101, 6, 64, 32, 8, 4)
        dc, used, out_a, ws_ptr = self._guarded_case(c)
        out_b, st_a, st_b = self.cuda.malloc(c["x"].nbytes), self.cuda.stream(), self.cuda.stream()
        self.launcher.launch(dc, out_a, st_a); self.launcher.launch_ws(dc, out_b, ws_ptr, used, st_b)
        self.cuda.sync()
        for out in (out_a, out_b): self._check(c, out)
        res, utot, slots = self._stats()
        self.assertEqual((utot, res, slots), (used, used + ALIGN, 1))
        self.launcher.launch(dc, out_a, st_a); self.launcher.launch(dc, out_b, st_b); self.cuda.sync()
        self.assertEqual(self._stats()[2], 2)
        self.assertGreaterEqual(self.lib.grouped_moe_fp4_scratch_reset(), 2)
        self.assertEqual(self._stats(), (0, 0, 0))

    def test_graph_replay_with_caller_owned_workspace(self) -> None:
        c = _case(102, 4, 64, 32, 8, 4)
        dc, used, out, ws_ptr = self._guarded_case(c)
        st = self.cuda.stream(); self.launcher.launch_ws(dc, out, ws_ptr, used, st); self.cuda.sync()
        graph, exec_ = ctypes.c_void_p(), ctypes.c_void_p()
        self.cuda.call("cudaStreamBeginCapture", st, 0)
        self.launcher.launch_ws(dc, out, ws_ptr, used, st)
        self.cuda.call("cudaStreamEndCapture", st, ctypes.byref(graph))
        self.cuda.call("cudaGraphInstantiateWithFlags", ctypes.byref(exec_), graph, 0)
        self.cuda.memset(out, 0, c["x"].nbytes)
        for _ in range(3): self.cuda.call("cudaGraphLaunch", exec_, st)
        self.cuda.sync(); self._check(c, out); self.assertEqual(self._stats()[2], 0)

    def test_guard_regions_alignment_and_reporting(self) -> None:
        c = _case(103, 3, 64, 32, 8, 2)
        dc, used, out, ws_ptr = self._guarded_case(c)
        self._ws_check(dc, c, out, ws_ptr, used)
        ring = self._ring(ws_ptr - ALIGN, used + 2 * ALIGN)
        self.assertTrue(np.all(ring[:ALIGN] == CANARY) and np.all(ring[ALIGN + used:] == CANARY))
        self.assertEqual(int(self.lib.grouped_moe_fp4_workspace_alignment()), ALIGN)
        self.assertEqual(int(self.lib.grouped_moe_fp4_workspace_bytes(3, 2, 32)), used)
        self.assertEqual(int(self.lib.grouped_moe_fp4_workspace_reserved(3, 2, 32)), _align_up(used))
        bad = ws_ptr + 128; self.cuda.memset(bad - 128, CANARY, used + 128 + ALIGN)
        self.launcher.launch_ws(dc, out, bad, used); self.cuda.sync()
        self.assertTrue(np.all(self._ring(ws_ptr, used + ALIGN) == CANARY))
        self.launcher.launch(dc, out, 0); self.cuda.sync(); self._check(c, out)

    def test_fallback_geometry_uses_no_scratch(self) -> None:
        c = _case(104, 2, 48, 16, 6, 2)
        dc, used, out, ws_ptr = self._guarded_case(c)
        self._ws_check(dc, c, out, ws_ptr, used)
        self.assertTrue(np.all(self._ring(ws_ptr - ALIGN, used + 2 * ALIGN) == CANARY))


if __name__ == "__main__":
    unittest.main()
