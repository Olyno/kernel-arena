"""Parity and CUDA contract tests for best-first Markov draft tree builder and KV compaction."""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parents[1]
ALGO_DIR = ARENA_ROOT / "algorithms" / "spec" / "markov_draft_tree"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"

sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402


class MarkovDraftTreeMath(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    _lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "libmdt.so"
        env = os.environ.copy()
        env["CCACHE_DISABLE"] = "1"
        proc = subprocess.run(
            ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", str(CPU_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        cls._lib = ctypes.CDLL(str(so))
        fp = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        cls._lib.topk_logprobs_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, fp, i32p, fp]
        cls._lib.markov_lattice_scores_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, fp, fp, fp]
        cls._lib.markov_draft_tree_build_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, fp, fp, i32p, i32p, i32p, fp,
        ]
        cls._lib.tree_compact_kv_run.argtypes = [ctypes.c_int, ctypes.c_int, i32p, fp, fp]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_topk_logprobs_matches_numpy(self) -> None:
        rng = np.random.default_rng(11)
        n_rows, K, topk = 6, 16, 8
        logits = rng.uniform(-5.0, 5.0, size=(n_rows, K)).astype(np.float32)
        out_ids = np.zeros((n_rows, topk), dtype=np.int32)
        out_lp = np.zeros((n_rows, topk), dtype=np.float32)
        self._lib.topk_logprobs_run(
            n_rows, K, topk,
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_lp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        for r in range(n_rows):
            row = logits[r].astype(np.float64)
            lse = np.max(row) + math.log(float(np.sum(np.exp(row - np.max(row)))))
            order = sorted(range(K), key=lambda j: (-float(logits[r, j]), j))[:topk]
            self.assertEqual(list(out_ids[r]), order)
            want = np.array([row[j] - lse for j in order], dtype=np.float32)
            self.assertLess(float(np.max(np.abs(out_lp[r] - want))), 1e-6)

    def test_markov_lattice_and_best_first_tree(self) -> None:
        rng = np.random.default_rng(23)
        n_steps, K, R, budget = 6, 8, 32, 10
        cand = rng.integers(0, 64, size=(n_steps, K), dtype=np.int32)
        pred_cb = rng.uniform(-0.3, 0.3, size=(64, R)).astype(np.float32)
        succ_cb = rng.uniform(-0.3, 0.3, size=(64, R)).astype(np.float32)
        trans = np.zeros((n_steps - 1, K, K), dtype=np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        self._lib.markov_lattice_scores_run(
            n_steps, K, R, cand.ctypes.data_as(i32p),
            pred_cb.ctypes.data_as(fp), succ_cb.ctypes.data_as(fp), trans.ctypes.data_as(fp),
        )
        for s in range(n_steps - 1):
            want = succ_cb[cand[s]].astype(np.float64) @ pred_cb[cand[s + 1]].astype(np.float64).T
            self.assertLess(float(np.max(np.abs(trans[s] - want))), 1e-6)

        step_lp = rng.uniform(-3.0, -0.05, size=(n_steps, K)).astype(np.float32)
        out_tok = np.zeros((budget,), dtype=np.int32)
        out_par = np.zeros((budget,), dtype=np.int32)
        out_dep = np.zeros((budget,), dtype=np.int32)
        out_sc = np.zeros((budget,), dtype=np.float32)
        self._lib.markov_draft_tree_build_run(
            n_steps, K, budget,
            cand.ctypes.data_as(i32p), step_lp.ctypes.data_as(fp), trans.ctypes.data_as(fp),
            out_tok.ctypes.data_as(i32p), out_par.ctypes.data_as(i32p),
            out_dep.ctypes.data_as(i32p), out_sc.ctypes.data_as(fp),
        )
        self.assertEqual(int(out_par[0]), -1)
        self.assertEqual(int(out_dep[0]), 0)
        for i in range(1, budget):
            self.assertTrue(0 <= int(out_par[i]) < i)
            self.assertEqual(int(out_dep[i]), int(out_dep[out_par[i]]) + 1)

    def test_tree_compact_kv_in_place(self) -> None:
        rng = np.random.default_rng(31)
        kv = rng.uniform(-1.0, 1.0, size=(16, 64)).astype(np.float32)
        orig = kv.copy()
        path = np.array([0, 2, 5, 9, 14], dtype=np.int32)
        self._lib.tree_compact_kv_run(
            len(path), 64,
            path.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            kv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            kv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.assertTrue(np.array_equal(kv[: len(path)], orig[path]))


class MarkovDraftTreeCudaContract(unittest.TestCase):
    def test_cuda_launch_symbols_and_stub_syntax(self) -> None:
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for sym in (
            "topk_logprobs_cuda_launch",
            "markov_lattice_scores_cuda_launch",
            "markov_draft_tree_build_cuda_launch",
            "tree_compact_kv_cuda_launch",
        ):
            self.assertRegex(txt, r'extern\s+"C"\s+void\s+' + sym + r"\s*\(")
        self.assertNotRegex(txt, r"atomicAdd|atomicExch|atomicCAS|atomicMin|atomicMax")
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "spec/markov_draft_tree")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
            "markov_draft_tree_build_cuda_launch",
        )
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")
        stub = (
            "#pragma once\n#include <stdint.h>\n#include <math.h>\n#include <float.h>\n#include <stddef.h>\n"
            "using cudaStream_t = void*; using cudaError_t = int;\n"
            "struct _T { int x,y,z; }; inline _T threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1};\n"
            "#define __global__\n#define __device__\n#define __shared__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...) \n#define __restrict__\n"
            "inline float __shfl_xor_sync(unsigned, float v, unsigned) { return v; }\n"
            "inline void __syncthreads() {}\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "cuda_runtime.h").write_text(stub, encoding="utf-8")
            src = re.sub(r"<<<[^>]+>>>", "", txt)
            (tp / "champion_syntax.cpp").write_text(src, encoding="utf-8")
            env = os.environ.copy()
            env["CCACHE_DISABLE"] = "1"
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tp), str(tp / "champion_syntax.cpp")],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_nvcc_spill_free_sm121a(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available on this host")
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "champion.o"
            proc = subprocess.run(
                [nvcc, "-O3", "-arch=sm_121a", "-Xptxas", "-v", "-c", str(KERNEL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for line in proc.stderr.splitlines():
                if "spill stores" in line:
                    stores = int(re.search(r"(\d+) bytes spill stores", line).group(1))
                    self.assertEqual(stores, 0, f"PTX register spills: {line}")


if __name__ == "__main__":
    unittest.main()
