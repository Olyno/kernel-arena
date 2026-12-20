"""Host parity harness for the fused hyper-connection residual + mix + RMSNorm ABI.

Loads the arena CPU champion as a shared object built with
`-std=c99 -O2 -Wall -Wextra -Werror -shared -fPIC` and checks
`hyper_inject_residual_norm_run` against an independent FP64 NumPy reference
across row/stream/width geometries, gate-sigmoid and (1 + w) flags, uniform and
explicit stream weights, and in-place aliasing of `hidden_out` with `hidden`.
Also pins the sm_121a champion's stub syntax and its exported launch symbol.
"""

from __future__ import annotations

import ctypes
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

import bench  # noqa: E402

ORACLE_C = (
    ARENA_ROOT / "algorithms" / "norms" / "hyper_mixer" / "backends" / "cpu" / "champion.c"
)
KERNEL_CU = (
    ARENA_ROOT / "algorithms" / "norms" / "hyper_mixer" / "backends" / "cuda_sm121" / "champion.cu"
)
KERNEL_CUH = (
    ARENA_ROOT
    / "algorithms"
    / "norms"
    / "hyper_mixer"
    / "backends"
    / "cuda_sm121"
    / "hyper_inject_residual_norm.cuh"
)
NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"

EPS = 1e-6
TOL_ABS = 2e-4
TOL_REL = 2e-4

F32P = ctypes.POINTER(ctypes.c_float)


def _cc() -> str:
    return shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "cc"


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    return env


def _carr(values: np.ndarray) -> ctypes.Array:
    return (ctypes.c_float * values.size).from_buffer_copy(
        np.ascontiguousarray(values, dtype=np.float32)
    )


def _make_inputs(rows: int, hc: int, H: int, mix_null: bool, seed: int):
    rng = np.random.default_rng(seed)
    hidden = rng.standard_normal((rows, hc, H), dtype=np.float32)
    block = rng.standard_normal((rows, H), dtype=np.float32)
    inject = rng.uniform(-4.0, 4.0, (rows, hc)).astype(np.float32)
    mix = None if mix_null else rng.uniform(0.25, 1.0, (rows, hc)).astype(np.float32)
    norm = rng.uniform(-0.5, 0.5, H).astype(np.float32)
    return hidden, block, inject, mix, norm


def _fp64_reference(
    rows: int, hc: int, H: int, unit_offset: int, apply_sigmoid: int,
    hidden: np.ndarray, block: np.ndarray, inject: np.ndarray,
    mix: np.ndarray | None, norm: np.ndarray | None,
):
    h = hidden.astype(np.float64)
    g = inject.astype(np.float64)
    if apply_sigmoid:
        g = 1.0 / (1.0 + np.exp(-g))
    updated = h + g[:, :, None] * block.astype(np.float64)[:, None, :]
    weights = (
        np.full((rows, hc), 1.0 / hc, dtype=np.float64)
        if mix is None
        else mix.astype(np.float64)
    )
    mixed = np.einsum("rsh,rs->rh", updated, weights)
    rinv = 1.0 / np.sqrt(np.mean(mixed * mixed, axis=1) + EPS)
    if norm is None:
        w = np.ones(H, dtype=np.float64)
    else:
        w = 1.0 + norm.astype(np.float64) if unit_offset else norm.astype(np.float64)
    return updated, mixed * rinv[:, None] * w[None, :]


class HyperInjectResidualNormMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cc = _cc()
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "hyper_mixer_cpu.so"
        build = subprocess.run(
            [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env=_build_env(),
        )
        if build.returncode != 0:
            raise AssertionError(f"CPU oracle failed to build:\n{build.stderr}")
        lib = ctypes.CDLL(str(so))
        lib.hyper_inject_residual_norm_run.restype = None
        lib.hyper_inject_residual_norm_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, F32P, F32P, F32P, F32P, F32P, F32P, F32P,
        ]
        lib.hyper_mixer_run.restype = None
        cls.lib = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run_oracle(self, rows, hc, H, unit, sig, inputs, alias):
        hidden, block, inject, mix, norm = inputs
        hidden_c = _carr(hidden)
        block_c = _carr(block)
        inject_c = _carr(inject)
        mix_c = None if mix is None else _carr(mix)
        norm_c = None if norm is None else _carr(norm)
        hidden_out_c = hidden_c if alias else (ctypes.c_float * hidden.size)()
        norm_out_c = (ctypes.c_float * (rows * H))()
        self.lib.hyper_inject_residual_norm_run(
            rows, hc, H, ctypes.c_float(EPS), unit, sig,
            hidden_c, block_c, inject_c, mix_c, norm_c, hidden_out_c, norm_out_c,
        )
        got_hidden = np.ctypeslib.as_array(hidden_out_c).reshape(rows, hc, H).copy()
        got_norm = np.ctypeslib.as_array(norm_out_c).reshape(rows, H).copy()
        return got_hidden, got_norm

    def _assert_close(self, got: np.ndarray, want: np.ndarray, tag: str) -> None:
        diff = np.abs(got.astype(np.float64) - want)
        limit = TOL_ABS + TOL_REL * np.abs(want)
        bad = diff > limit
        if bool(bad.any()):
            self.fail(
                f"{tag}: max_abs={diff.max():.3e} worst={diff[bad].max():.3e} "
                f"over {int(bad.sum())} elements",
            )

    def test_matches_fp64_reference_across_shapes_and_flags(self) -> None:
        case = 0
        for rows in (1, 4, 16):
            for hc in (1, 4):
                for H in (64, 2048):
                    for apply_sigmoid in (0, 1):
                        for unit_offset in (0, 1):
                            for mix_null in (True, False):
                                case += 1
                                tag = (
                                    f"rows={rows} hc={hc} H={H} sig={apply_sigmoid} "
                                    f"unit={unit_offset} mix_null={mix_null}"
                                )
                                with self.subTest(**{"case": tag}):
                                    inputs = _make_inputs(rows, hc, H, mix_null, seed=9000 + case)
                                    hidden, _, _, mix, norm = inputs
                                    want_hidden, want_norm = _fp64_reference(
                                        rows, hc, H, unit_offset, apply_sigmoid,
                                        hidden, inputs[1], inputs[2], mix, norm,
                                    )
                                    got_hidden, got_norm = self._run_oracle(
                                        rows, hc, H, unit_offset, apply_sigmoid, inputs, alias=False,
                                    )
                                    self._assert_close(got_hidden, want_hidden, f"hidden {tag}")
                                    self._assert_close(got_norm, want_norm, f"norm {tag}")
        self.assertEqual(case, 96)

    def test_weightless_norm_matches_reference(self) -> None:
        for rows, hc, H in ((1, 1, 64), (4, 4, 64), (16, 4, 2048)):
            inputs = _make_inputs(rows, hc, H, mix_null=False, seed=71)
            hidden, block, inject, mix, _ = inputs
            want_hidden, want_norm = _fp64_reference(
                rows, hc, H, 1, 1, hidden, block, inject, mix, None,
            )
            got_hidden, got_norm = self._run_oracle(rows, hc, H, 1, 1, (hidden, block, inject, mix, None), alias=False)
            self._assert_close(got_hidden, want_hidden, f"weightless hidden r{rows}h{hc}H{H}")
            self._assert_close(got_norm, want_norm, f"weightless norm r{rows}h{hc}H{H}")

    def test_in_place_aliasing_hidden_out_equals_hidden(self) -> None:
        for rows, hc, H in ((1, 1, 64), (4, 4, 64), (16, 1, 2048), (4, 4, 2048)):
            for apply_sigmoid, unit_offset in ((0, 0), (1, 1)):
                with self.subTest(rows=rows, hc=hc, H=H, sig=apply_sigmoid, unit=unit_offset):
                    inputs = _make_inputs(rows, hc, H, mix_null=True, seed=4242)
                    hidden, block, inject, mix, norm = inputs
                    want_hidden, want_norm = _fp64_reference(
                        rows, hc, H, unit_offset, apply_sigmoid, hidden, block, inject, mix, norm,
                    )
                    got_hidden, got_norm = self._run_oracle(
                        rows, hc, H, unit_offset, apply_sigmoid, inputs, alias=True,
                    )
                    self._assert_close(got_hidden, want_hidden, f"aliased hidden r{rows}h{hc}H{H}")
                    self._assert_close(got_norm, want_norm, f"aliased norm r{rows}h{hc}H{H}")


CUDA_RUNTIME_STUB = """
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <math.h>
typedef int cudaError_t;
typedef struct CUstream_st* cudaStream_t;
enum { cudaSuccess = 0 };
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct uint3 { unsigned x, y, z; };
extern dim3 blockIdx, threadIdx, blockDim, gridDim;
#define __global__
#define __device__
#define __host__
#define __shared__
#define __constant__
#define __restrict__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(n)
inline void __syncthreads() {}
inline void __threadfence() {}
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline float __expf(float x) { return expf(x); }
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { float4 v = {x, y, z, w}; return v; }
template <typename T> inline T __ldg(const T* p) { return *p; }
template <typename T> inline T __shfl_xor_sync(unsigned m, T v, int, unsigned = 32) { (void)m; return v; }
template <typename T> inline T __shfl_down_sync(unsigned m, T v, int, unsigned = 32) { (void)m; return v; }
inline float atomicAdd(float* p, float v) { float o = *p; *p = o + v; return o; }
inline int atomicAdd(int* p, int v) { int o = *p; *p = o + v; return o; }
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = 0; (void)n; return 0; }
inline cudaError_t cudaFree(void* p) { (void)p; return 0; }
"""


def _strip_launch(sources: str) -> str:
    return re.sub(r"<<<[^>]+>>>", "", sources)


class HyperInjectResidualNormCudaContract(unittest.TestCase):
    def test_cuda_champion_exports_both_launch_symbols(self) -> None:
        text = KERNEL_CU.read_text(encoding="utf-8")
        symbols = re.findall(r'extern\s+"C"\s+(?:__host__\s+)?void\s+([A-Za-z_]\w*)\s*\(', text)
        self.assertIn("hyper_mixer_cuda_launch", symbols)
        self.assertIn("hyper_inject_residual_norm_cuda_launch", symbols)

        spec = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in spec if e["algo"] == "norms/hyper_mixer")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
            "hyper_mixer_cuda_launch",
        )

    def test_cuda_champion_stub_syntax(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "cuda_runtime.h").write_text(CUDA_RUNTIME_STUB, encoding="utf-8")
            (tmp_path / "champion_syntax.cpp").write_text(
                _strip_launch(KERNEL_CU.read_text(encoding="utf-8")), encoding="utf-8"
            )
            (tmp_path / "hyper_inject_residual_norm.cuh").write_text(
                _strip_launch(KERNEL_CUH.read_text(encoding="utf-8")), encoding="utf-8"
            )
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp_path),
                 str(tmp_path / "champion_syntax.cpp")],
                capture_output=True, text=True, env=_build_env(),
            )
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_nvcc_ptx_spill_free_sm121a(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available on this host")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            shutil.copy(KERNEL_CUH, tmp_path / KERNEL_CUH.name)
            obj = tmp_path / "champion.o"
            proc = subprocess.run(
                [nvcc, *NVCC_FLAGS.split(), "-c", str(KERNEL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for line in proc.stderr.splitlines():
                if "spill stores" in line:
                    fields = [f for f in line.split() if f.isdigit()]
                    stores = int(fields[0]) if fields else -1
                    self.assertEqual(stores, 0, f"PTX register spills: {line}")


if __name__ == "__main__":
    unittest.main()
