"""Math, contract, and SM121a tests for recurrence/tree_wy_gdn."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
sys.path.insert(0, str(ARENA_ROOT / "tests"))
import _cuda_harness as cuda_harness  # noqa: E402
import bench  # noqa: E402

ALGO_DIR = ARENA_ROOT / "algorithms" / "recurrence" / "tree_wy_gdn"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
SUB_CU = ARENA_ROOT / "submissions" / "recurrence" / "tree_wy_gdn" / "cuda_sm121" / "tree_wy_twig" / "champion.cu"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))

_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")
_FORBIDDEN_NAME_RE = re.compile(
    r"\b("
    + "|".join(
        (
            "gem" + "ma",
            "qw" + "en",
            "deep" + "seek",
            "mis" + "tral",
            "lla" + "ma",
            "glim" + "mer",
            "clau" + "de",
            "m" + "si",
            "gx" + "10",
            r"AR_[A-Z0-9_]+",
            r"ARENA_[A-Z0-9_]+",
            r"SP-[0-9]+",
            r"W[0-9]+-[0-9]+",
        )
    )
    + r")\b",
    re.IGNORECASE,
)


def _cc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    return env


def _sequential_tree_replay(
    state0: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    parent_idx: np.ndarray,
) -> np.ndarray:
    """Naive per-branch sequential Gated DeltaNet replay (ground-truth oracle)."""
    w_nodes, n_heads, dim = q.shape
    out = np.zeros((w_nodes, n_heads, dim), dtype=np.float32)
    for node in range(w_nodes):
        path: list[int] = []
        cur = int(node)
        while cur >= 0:
            path.append(cur)
            cur = int(parent_idx[cur])
        path.reverse()
        for head in range(n_heads):
            state = state0[head].astype(np.float64).copy()
            for step in path:
                a_val = float(alpha[step, head])
                b_val = float(beta[step, head])
                k_vec = k[step, head].astype(np.float64)
                v_vec = v[step, head].astype(np.float64)
                pred = k_vec @ state
                delta = b_val * (v_vec - a_val * pred)
                state = a_val * state + np.outer(k_vec, delta)
            q_vec = q[node, head].astype(np.float64)
            out[node, head] = (q_vec @ state).astype(np.float32)
    return out


def _make_tree_shapes() -> list[tuple[str, np.ndarray]]:
    cases: list[tuple[str, np.ndarray]] = [
        ("single_root_w1", np.array([-1], dtype=np.int32)),
        ("chain_w8", np.array([-1] + list(range(7)), dtype=np.int32)),
        ("chain_w16", np.array([-1] + list(range(15)), dtype=np.int32)),
        ("binary_w8", np.array([-1] + [(i - 1) // 2 for i in range(1, 8)], dtype=np.int32)),
        ("binary_w16", np.array([-1] + [(i - 1) // 2 for i in range(1, 16)], dtype=np.int32)),
        ("binary_w32", np.array([-1] + [(i - 1) // 2 for i in range(1, 32)], dtype=np.int32)),
        ("star_w8", np.array([-1] + [0] * 7, dtype=np.int32)),
        ("star_w16", np.array([-1] + [0] * 15, dtype=np.int32)),
        ("star_w32", np.array([-1] + [0] * 31, dtype=np.int32)),
        (
            "deep_skewed_w32_d16",
            np.array(
                [-1] + list(range(15)) + [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                dtype=np.int32,
            ),
        ),
        (
            "forest_w16",
            np.array([-1, 0, 0, 1, 2, -1, 5, 5, 6, 7, 8, -1, 11, 12, 12, 13], dtype=np.int32),
        ),
    ]
    return cases


class TreeWyGdnCpuOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls.tmp.name) / "tree_wy_oracle.so"
        proc = subprocess.run(
            [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(cls.so)],
            capture_output=True,
            text=True,
            env=_env(),
        )
        assert proc.returncode == 0, f"C oracle build failed:\n{proc.stderr}"
        cls.lib = ctypes.CDLL(str(cls.so))
        cls.lib.tree_wy_gdn_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib.tree_wy_gdn_run.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_parity_all_tree_shapes_vs_sequential_replay(self) -> None:
        tol = SPEC["tolerances"]
        for idx, (label, parent_idx) in enumerate(_make_tree_shapes()):
            w_nodes = int(parent_idx.shape[0])
            n_heads = 4
            dim = 48 if label == "binary_w16" else 32
            with self.subTest(tree=label, W=w_nodes, H=n_heads, D=dim):
                rng = np.random.default_rng(4612 + idx * 31)
                state0 = rng.uniform(-0.1, 0.1, size=(n_heads, dim, dim)).astype(np.float32)
                q = rng.uniform(-0.5, 0.5, size=(w_nodes, n_heads, dim)).astype(np.float32)
                k = rng.uniform(-0.3, 0.3, size=(w_nodes, n_heads, dim)).astype(np.float32)
                v = rng.uniform(-0.5, 0.5, size=(w_nodes, n_heads, dim)).astype(np.float32)
                alpha = rng.uniform(0.75, 0.98, size=(w_nodes, n_heads)).astype(np.float32)
                beta = rng.uniform(0.05, 0.35, size=(w_nodes, n_heads)).astype(np.float32)
                got = np.zeros((w_nodes, n_heads, dim), dtype=np.float32)
                self.lib.tree_wy_gdn_run(
                    w_nodes, n_heads, dim,
                    state0.ctypes.data, q.ctypes.data, k.ctypes.data, v.ctypes.data,
                    alpha.ctypes.data, beta.ctypes.data, parent_idx.ctypes.data, got.ctypes.data,
                )
                want = _sequential_tree_replay(state0, q, k, v, alpha, beta, parent_idx)
                max_abs = float(np.max(np.abs(got - want)))
                rel_l2 = float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-12))
                self.assertTrue(np.isfinite(got).all())
                self.assertLessEqual(max_abs, tol["max_abs_err"], f"{label}: max_abs={max_abs}")
                self.assertLessEqual(rel_l2, tol["rel_l2"], f"{label}: rel_l2={rel_l2}")

    def test_zero_alpha_no_division_nan(self) -> None:
        w_nodes, n_heads, dim = 16, 4, 32
        parent_idx = np.array([-1] + [(i - 1) // 2 for i in range(1, w_nodes)], dtype=np.int32)
        rng = np.random.default_rng(7711)
        state0 = rng.uniform(-0.1, 0.1, size=(n_heads, dim, dim)).astype(np.float32)
        q = rng.uniform(-0.5, 0.5, size=(w_nodes, n_heads, dim)).astype(np.float32)
        k = rng.uniform(-0.3, 0.3, size=(w_nodes, n_heads, dim)).astype(np.float32)
        v = rng.uniform(-0.5, 0.5, size=(w_nodes, n_heads, dim)).astype(np.float32)
        alpha = rng.uniform(0.75, 0.98, size=(w_nodes, n_heads)).astype(np.float32)
        alpha[0, :] = 0.0
        alpha[3, 1] = 0.0
        alpha[7, 2] = 0.0
        beta = rng.uniform(0.05, 0.35, size=(w_nodes, n_heads)).astype(np.float32)
        got = np.zeros((w_nodes, n_heads, dim), dtype=np.float32)
        self.lib.tree_wy_gdn_run(
            w_nodes, n_heads, dim,
            state0.ctypes.data, q.ctypes.data, k.ctypes.data, v.ctypes.data,
            alpha.ctypes.data, beta.ctypes.data, parent_idx.ctypes.data, got.ctypes.data,
        )
        want = _sequential_tree_replay(state0, q, k, v, alpha, beta, parent_idx)
        self.assertTrue(np.isfinite(got).all())
        self.assertLessEqual(float(np.max(np.abs(got - want))), 1e-4)

    def test_invalid_parent_rejected_safely(self) -> None:
        w_nodes, n_heads, dim = 4, 2, 16
        bad_parent = np.array([-1, 0, 2, 1], dtype=np.int32)
        zeros = np.zeros((w_nodes, n_heads, dim), dtype=np.float32)
        state0 = np.zeros((n_heads, dim, dim), dtype=np.float32)
        alpha = np.ones((w_nodes, n_heads), dtype=np.float32)
        beta = np.ones((w_nodes, n_heads), dtype=np.float32)
        out = np.full((w_nodes, n_heads, dim), -42.0, dtype=np.float32)
        self.lib.tree_wy_gdn_run(
            w_nodes, n_heads, dim,
            state0.ctypes.data, zeros.ctypes.data, zeros.ctypes.data, zeros.ctypes.data,
            alpha.ctypes.data, beta.ctypes.data, bad_parent.ctypes.data, out.ctypes.data,
        )
        self.assertTrue(np.all(out == -42.0))


class TreeWyGdnContract(unittest.TestCase):
    def test_files_within_loc_budget_and_hygiene(self) -> None:
        for path in (ORACLE_C, KERNEL_CU, SUB_CU):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 380, f"{path.name} > 380 LoC")
            self.assertEqual(_FORBIDDEN_NAME_RE.findall(text), [], f"forbidden name in {path.name}")

    def test_spec_symbols_and_sync_check(self) -> None:
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "recurrence/tree_wy_gdn")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
            "tree_wy_gdn_cuda_launch",
        )
        self.assertEqual(bench.logical_bytes_moved(SPEC), int(SPEC["bytes_moved_target"]))
        report = bench.run_sync_check(ARENA_ROOT)
        self.assertTrue(report["ok"], f"sync-check errors: {report['errors']}")

    def test_cuda_stub_syntax_check(self) -> None:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("No C++ compiler available for CUDA stub syntax check")
        cuda_stub = (
            "#pragma once\n#include <stdint.h>\n#include <stddef.h>\n"
            "using cudaStream_t = void*; using cudaError_t = int;\n"
            "constexpr cudaError_t cudaSuccess = 0;\n"
            "constexpr cudaError_t cudaErrorInvalidValue = 1;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned x_=1, unsigned y_=1, unsigned z_=1): x(x_), y(y_), z(z_) {} };\n"
            "struct _T { int x, y, z; }; inline _T threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1};\n"
            "#define __global__\n#define __device__\n#define __shared__\n"
            "#define __forceinline__ inline\n#define __launch_bounds__(...)\n#define __restrict__\n"
            "#define __align__(x)\n"
            "inline void __syncthreads() {}\n"
            "inline float __shfl_xor_sync(unsigned, float v, int) { return v; }\n"
            "inline float fmaf(float a, float b, float c) { return a * b + c; }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "inline cudaError_t cudaGetLastError() { return cudaSuccess; }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "cuda_runtime.h").write_text(cuda_stub, encoding="utf-8")
            src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
            syntax_cpp = tp / "tree_wy_syntax.cpp"
            syntax_cpp.write_text(src, encoding="utf-8")
            proc = subprocess.run(
                [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-Wno-unused-parameter", "-fsyntax-only", "-I", str(tp), str(syntax_cpp)],
                capture_output=True,
                text=True,
                env=_env(),
            )
            self.assertEqual(proc.returncode, 0, f"CUDA stub syntax check failed:\n{proc.stderr}")


class TreeWyGdnSm121(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if cuda_harness.find_nvcc() is None:
            raise unittest.SkipTest("GPU-only: no nvcc on this host")
        if not cuda_harness.has_sm121_gpu():
            raise unittest.SkipTest("GPU-only: no SM121 device on this host")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls.tmp.name) / "tree_wy_champion.so"
        built = cuda_harness.compile_shared_so(KERNEL_CU, cls.so, arch="sm_121a", strict_ptx=True)
        assert built["spills_bytes"] == 0, f"spills detected: {built['spills_bytes']}"
        stack_bytes = sum(int(m.group(1)) for m in _STACK_RE.finditer(built["log"]))
        assert stack_bytes == 0, f"stack bytes detected: {stack_bytes}"

        oracle_so = Path(cls.tmp.name) / "tree_wy_oracle.so"
        proc = subprocess.run(
            [_cc(), "-O3", "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(oracle_so)],
            capture_output=True, text=True, env=_env(),
        )
        assert proc.returncode == 0, proc.stderr
        cls.gpu = ctypes.CDLL(str(cls.so))
        cls.cpu = ctypes.CDLL(str(oracle_so))
        cls.cudart = cuda_harness.load_cudart()
        cls.gpu.tree_wy_gdn_cuda_launch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.gpu.tree_wy_gdn_cuda_launch.restype = ctypes.c_int
        cls.cpu.tree_wy_gdn_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.cpu.tree_wy_gdn_run.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_sm121_parity_all_tree_shapes(self) -> None:
        tol = SPEC["tolerances"]
        for idx, (label, parent_idx) in enumerate(_make_tree_shapes()):
            w_nodes = int(parent_idx.shape[0])
            n_heads = 16 if w_nodes == 32 else 4
            dim = 128 if label == "binary_w32" else (48 if label == "binary_w16" else 32)
            with self.subTest(tree=label, W=w_nodes, H=n_heads, D=dim):
                rng = np.random.default_rng(8800 + idx * 41)
                state0 = rng.uniform(-0.1, 0.1, size=(n_heads, dim, dim)).astype(np.float32)
                q = rng.uniform(-0.5, 0.5, size=(w_nodes, n_heads, dim)).astype(np.float32)
                k = rng.uniform(-0.3, 0.3, size=(w_nodes, n_heads, dim)).astype(np.float32)
                v = rng.uniform(-0.5, 0.5, size=(w_nodes, n_heads, dim)).astype(np.float32)
                alpha = rng.uniform(0.75, 0.98, size=(w_nodes, n_heads)).astype(np.float32)
                beta = rng.uniform(0.05, 0.35, size=(w_nodes, n_heads)).astype(np.float32)
                ref = np.zeros((w_nodes, n_heads, dim), dtype=np.float32)
                self.cpu.tree_wy_gdn_run(
                    w_nodes, n_heads, dim,
                    state0.ctypes.data, q.ctypes.data, k.ctypes.data, v.ctypes.data,
                    alpha.ctypes.data, beta.ctypes.data, parent_idx.ctypes.data, ref.ctypes.data,
                )
                bufs = [cuda_harness.DeviceBuf(self.cudart, a.nbytes) for a in (state0, q, k, v, alpha, beta, parent_idx)]
                out_buf = cuda_harness.DeviceBuf(self.cudart, ref.nbytes)
                try:
                    for b, a in zip(bufs, (state0, q, k, v, alpha, beta, parent_idx)):
                        b.copy_from_bytes(a.tobytes())
                    rc = self.gpu.tree_wy_gdn_cuda_launch(
                        w_nodes, n_heads, dim,
                        bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, bufs[3].ptr,
                        bufs[4].ptr, bufs[5].ptr, bufs[6].ptr, out_buf.ptr, None,
                    )
                    self.assertEqual(rc, 0)
                    self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0)
                    got = np.frombuffer(out_buf.copy_to_bytes(ref.nbytes), dtype=np.float32).reshape(ref.shape)
                    max_abs = float(np.max(np.abs(got - ref)))
                    rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
                    self.assertLessEqual(max_abs, tol["max_abs_err"], f"{label}: max_abs={max_abs}")
                    self.assertLessEqual(rel_l2, tol["rel_l2"], f"{label}: rel_l2={rel_l2}")
                finally:
                    out_buf.close()
                    for b in reversed(bufs):
                        b.close()


if __name__ == "__main__":
    unittest.main()
