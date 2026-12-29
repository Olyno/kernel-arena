"""Math, contract, and SM121 tests for gemm/exl3_trellis_decode."""

from __future__ import annotations

import ctypes, json, os, re, shutil, subprocess, sys, tempfile, textwrap, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
sys.path.insert(0, str(ARENA_ROOT / "tests"))
import bench, _cuda_harness as cuda_harness  # noqa: E402

ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "exl3_trellis_decode"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))

CUDA_STUB_H = textwrap.dedent(
    """
    #pragma once
    #include <stdint.h>
    #include <stddef.h>
    #include <math.h>
    typedef int cudaError_t;
    typedef struct CUstream_st* cudaStream_t;
    struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1): x(a), y(b), z(c) {} };
    extern struct uint3 { unsigned x, y, z; } blockIdx, threadIdx, blockDim;
    struct uint4 { unsigned x, y, z, w; };
    #define __global__
    #define __device__
    #define __host__
    #define __shared__
    #define __forceinline__ inline
    #define __launch_bounds__(...)
    #define __restrict__
    #define __align__(x)
    inline void __syncthreads() {}
    template <typename T> inline T __ldg(const T* p) { return *p; }
    inline unsigned __cvta_generic_to_shared(const void*) { return 0u; }
    inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return uint4{a, b, c, d}; }
    """
)
CUDA_FP16_STUB_H = textwrap.dedent(
    """
    #pragma once
    #include <stdint.h>
    struct __half { uint16_t bits; };
    struct __half2 { uint32_t bits; };
    inline __half2 __floats2half2_rn(float, float) { return __half2{0u}; }
    inline __half2 __hfma2(__half2, __half2, __half2) { return __half2{0u}; }
    inline __half2 __hadd2(__half2, __half2) { return __half2{0u}; }
    inline unsigned __byte_perm(unsigned, unsigned, unsigned) { return 0u; }
    inline unsigned __dp4a(unsigned, unsigned, unsigned) { return 0u; }
    """
)


def _cc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    return env


def _window_end_bits(k2: int, p: int) -> int:
    p1 = p + 1
    return p1 * (k2 // 2) if k2 % 2 == 0 else (p1 * k2 - (p1 & 1)) // 2


def _ref_codebook(states: np.ndarray, codebook: int) -> np.ndarray:
    s = states.astype(np.uint64)
    if codebook == 2:
        x = (s * 0x83DCD12D) & 0xFFFFFFFF
        b = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
        h = (0x6400 + b).astype(np.uint16).view(np.float16).astype(np.float64)
        sc = np.float64(np.uint16(0x1EEE).view(np.float16))
        bi = np.float64(np.uint16(0xC931).view(np.float16))
        return (h * sc + bi).astype(np.float16).astype(np.float32)
    if codebook == 1:
        x = (s * 0xCBAC1FED) & 0xFFFFFFFF
    else:
        x = (s * 89226354 + 64248484) & 0xFFFFFFFF
    y = ((x & 0x8FFF8FFF) ^ 0x3B603B60)
    lo = (y & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float64)
    hi = ((y >> 16) & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float64)
    return (lo + hi).astype(np.float16).astype(np.float32)


def _ref_decode_tile(words: np.ndarray, k2: int, codebook: int) -> np.ndarray:
    tw = 4 * k2
    ring = tw * 32
    w = np.asarray(words, dtype=np.uint32)
    bits = ((w[:, None] >> np.arange(31, -1, -1, dtype=np.uint32)[None, :]) & 1).reshape(-1)
    ends = np.array([_window_end_bits(k2, p) for p in range(256)], dtype=np.int64)
    starts = (ends - 16) % ring
    idx = (starts[:, None] + np.arange(16, dtype=np.int64)[None, :]) % ring
    weights = (1 << np.arange(15, -1, -1, dtype=np.int64))
    states = (bits[idx].astype(np.int64) * weights[None, :]).sum(axis=1).astype(np.uint16)
    vals = _ref_codebook(states, codebook)
    out = np.zeros((16, 16), dtype=np.float32)
    for p in range(256):
        lane, j = p // 8, p % 8
        row = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1)
        col = (lane >> 2) + 8 * (j >> 2)
        out[row, col] = vals[p]
    return out


def _ref_gemm(M: int, N: int, K: int, k2: int, codebook: int, trellis: np.ndarray, x: np.ndarray) -> np.ndarray:
    kt, nt, tw = K // 16, N // 16, 4 * k2
    ref = np.zeros((M, N), dtype=np.float32)
    xr = x.reshape(M, K)
    for kk in range(kt):
        for nn in range(nt):
            off = (kk * nt + nn) * tw
            tile = trellis[off:off + tw].astype(np.uint32)
            w = _ref_decode_tile(tile, k2, codebook)
            ref[:, nn * 16:(nn + 1) * 16] += xr[:, kk * 16:(kk + 1) * 16] @ w
    return ref


class Exl3TrellisCpuOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        so = Path(cls.tmp.name) / "exl3_oracle.so"
        build = subprocess.run(
            [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fpic",
             str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env=_env(),
        )
        if build.returncode != 0:
            raise AssertionError(f"oracle build failed:\n{build.stderr}")
        cls.lib = ctypes.CDLL(str(so))
        cls.fn = cls.lib.exl3_trellis_decode_run
        cls.fn.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 3
        cls.fn.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def _run(self, M: int, N: int, K: int, k2: int, cb: int, trellis: np.ndarray, x: np.ndarray) -> np.ndarray:
        out = np.zeros(M * N, dtype=np.float32)
        self.fn(M, N, K, k2, cb, trellis.ctypes.data, x.ctypes.data, out.ctypes.data)
        return out.reshape(M, N)

    def test_all_widths_codebooks_and_odd_shapes(self) -> None:
        rng = np.random.default_rng(50701)
        cases = [(1, 16, 16), (3, 48, 80), (17, 80, 112), (4, 64, 128)]
        for k2 in (2, 3, 4, 5, 7):
            for cb in (0, 1, 2):
                M, N, K = cases[(k2 + cb) % len(cases)]
                kt, nt, tw = K // 16, N // 16, 4 * k2
                words = rng.integers(-2**31, 2**31, size=kt * nt * tw, dtype=np.int64).astype(np.int32)
                x = rng.uniform(-1.0, 1.0, size=M * K).astype(np.float32)
                got = self._run(M, N, K, k2, cb, words, x)
                ref = _ref_gemm(M, N, K, k2, cb, words, x)
                with self.subTest(k2=k2, cb=cb, M=M, N=N, K=K):
                    self.assertLessEqual(float(np.max(np.abs(got - ref))), 1e-3)
                    self.assertLessEqual(
                        float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12)), 1e-5)

    def test_invalid_arguments_noop(self) -> None:
        words = np.zeros(8, dtype=np.int32)
        x = np.ones(16, dtype=np.float32)
        out = np.full(16, 7.0, dtype=np.float32)
        for args in ((0, 16, 16, 2, 0), (1, 15, 16, 2, 0), (1, 16, 24, 2, 0),
                     (1, 16, 16, 6, 0), (1, 16, 16, 2, 3)):
            self.fn(*args, words.ctypes.data, x.ctypes.data, out.ctypes.data)
            self.assertTrue(np.all(out == 7.0))
        self.fn(1, 16, 16, 5, 2, None, x.ctypes.data, out.ctypes.data)
        self.assertTrue(np.all(out == 7.0))


class Exl3TrellisContract(unittest.TestCase):
    def test_cuda_champion_launch_symbol(self) -> None:
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "gemm/exl3_trellis_decode")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
            "exl3_trellis_decode_cuda_launch",
        )
        txt = KERNEL_CU.read_text(encoding="utf-8")
        self.assertRegex(txt, r'extern\s+"C"\s+void\s+exl3_trellis_decode_cuda_launch\s*\(')

    def test_tensor_core_circular_bitstream_and_codebook_features(self) -> None:
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for marker in (
            r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.f16\.f16\.f32",
            r"ldmatrix\.sync\.aligned\.m8n8\.x4\.shared\.b16",
            r"cp\.async\.cg\.shared\.global",
            r"cp\.async\.wait_group",
            r"0x83DCD12D",
            r"0xCBAC1FED",
            r"89226354",
            r"0x8FFF8FFF",
            r"0x3B603B60",
            r"0x6400",
            r"laneRingStart<K2>\(lane, laneWord, laneBit\)",
        ):
            self.assertRegex(txt, marker)
        # Lane offset hoist and next-step double-buffered lane-word prefetch.
        self.assertLess(txt.index("laneRingStart<K2>(lane, laneWord, laneBit)"), txt.index("for (int step = 0;"))
        self.assertLess(txt.index("fetchLaneWords<K2>(sW[now][sub + 1][warp], laneWord, words)"), txt.index("tensorMma(acc[mt][0]"))

    def test_cuda_champion_cxx_syntax_with_runtime_stubs(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "cuda_runtime.h").write_text(CUDA_STUB_H, encoding="utf-8")
            (tp / "cuda_fp16.h").write_text(CUDA_FP16_STUB_H, encoding="utf-8")
            src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
            cpp = tp / "champion_syntax.cpp"
            cpp.write_text(src, encoding="utf-8")
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tp), str(cpp)],
                capture_output=True, text=True, env=_env(),
            )
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_registered_in_catalog_and_sync_check_ok(self) -> None:
        report = bench.run_sync_check(ARENA_ROOT)
        self.assertTrue(report["ok"], f"sync-check errors: {report['errors']}")

    def test_spec_logical_bytes_and_loc_budget(self) -> None:
        self.assertEqual(bench.logical_bytes_moved(SPEC), int(SPEC["bytes_moved_target"]))
        for path in (ORACLE_C, KERNEL_CU):
            self.assertLessEqual(len(path.read_text(encoding="utf-8").splitlines()), 380, path.name)

    def test_no_internal_or_model_names(self) -> None:
        bad = ["m" + "si", "g" + "x10", "edge" + "xpert", "REX" + "L3", "Oly" + "no"]
        pat = re.compile(r"\b(?:" + "|".join(bad) + r")\b|ARENA_")
        for path in (ORACLE_C, KERNEL_CU, ALGO_DIR / "spec.json"):
            self.assertEqual(pat.findall(path.read_text(encoding="utf-8")), [], path.name)


class Exl3TrellisSm121(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if cuda_harness.find_nvcc() is None:
            raise unittest.SkipTest("GPU-only: no nvcc on this host")
        if not cuda_harness.has_sm121_gpu():
            raise unittest.SkipTest("GPU-only: no SM121 device on this host")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls.tmp.name) / "exl3_champion.so"
        built = cuda_harness.compile_shared_so(KERNEL_CU, cls.so, arch="sm_121a", extra_flags=("--use_fast_math",))
        assert built["spills_bytes"] == 0, f"SM121a champion must stay spill-free: {built['spills_bytes']} bytes"
        cls.ptx_log = built["log"]
        oracle_so = Path(cls.tmp.name) / "exl3_oracle.so"
        proc = subprocess.run(
            [_cc(), "-O3", "-shared", "-fpic", str(ORACLE_C), "-lm", "-o", str(oracle_so)],
            capture_output=True, text=True, env=_env(),
        )
        assert proc.returncode == 0, proc.stderr
        cls.gpu = ctypes.CDLL(str(cls.so))
        cls.cpu = ctypes.CDLL(str(oracle_so))
        cls.cudart = cuda_harness.load_cudart()
        argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 3
        cls.gpu.exl3_trellis_decode_cuda_launch.argtypes = argtypes + [ctypes.c_void_p]
        cls.gpu.exl3_trellis_decode_cuda_launch.restype = None
        cls.cpu.exl3_trellis_decode_run.argtypes = argtypes
        cls.cpu.exl3_trellis_decode_run.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def _run(self, M: int, N: int, K: int, k2: int, cb: int):
        rng = np.random.default_rng(701 + k2 * 31 + cb)
        kt, nt, tw = K // 16, N // 16, 4 * k2
        words = rng.integers(-2**31, 2**31, size=kt * nt * tw, dtype=np.int64).astype(np.int32)
        x = rng.uniform(-1.0, 1.0, size=M * K).astype(np.float32)
        d_in = cuda_harness.DeviceBuf(self.cudart, words.nbytes)
        d_x = cuda_harness.DeviceBuf(self.cudart, x.nbytes)
        d_out = cuda_harness.DeviceBuf(self.cudart, M * N * 4)
        d_in.copy_from_bytes(words.tobytes())
        d_x.copy_from_bytes(x.tobytes())
        self.gpu.exl3_trellis_decode_cuda_launch(
            M, N, K, k2, cb, d_in.ptr, d_x.ptr, d_out.ptr, None)
        self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0, "CUDA execution failed")
        got = np.frombuffer(d_out.copy_to_bytes(M * N * 4), dtype=np.float32).reshape(M, N).copy()
        for buf in (d_in, d_x, d_out):
            buf.close()
        ref = np.zeros(M * N, dtype=np.float32)
        self.cpu.exl3_trellis_decode_run(
            M, N, K, k2, cb, words.ctypes.data, x.ctypes.data, ref.ctypes.data)
        return got, ref.reshape(M, N)

    def test_gpu_matches_oracle_within_tolerance(self) -> None:
        tol = SPEC["tolerances"]
        cases = [
            (4, 64, 128, 5, 2),
            (1, 16, 16, 2, 0),
            (3, 48, 80, 3, 0),
            (17, 80, 112, 7, 2),
            (32, 64, 128, 4, 1),
        ]
        for (M, N, K, k2, cb) in cases:
            with self.subTest(M=M, N=N, K=K, k2=k2, cb=cb):
                got, ref = self._run(M, N, K, k2, cb)
                self.assertTrue(np.all(np.isfinite(got)))
                self.assertLessEqual(float(np.max(np.abs(got - ref))), tol["max_abs_err"])
                self.assertLessEqual(
                    float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12)),
                    tol["rel_l2"],
                )

    def test_stub_log_has_no_spills(self) -> None:
        self.assertNotRegex(self.ptx_log, r"\b[1-9]\d*\s+bytes spill (stores|loads)\b")


if __name__ == "__main__":
    unittest.main()
