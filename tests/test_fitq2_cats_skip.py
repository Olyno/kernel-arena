"""Test suite for mlp/fitq2_cats_skip (closed-gate CATS+MaskedFold channel skip)."""
from __future__ import annotations

import ctypes
import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

ALGO_DIR = ROOT / "algorithms" / "mlp" / "fitq2_cats_skip"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
SUB_WRAP = ROOT / "submissions" / "mlp" / "fitq2_cats_skip" / "cuda_sm121" / "fitq2_cats_skip" / "champion.cu"
_MODEL_RE = re.compile(
    r"\b(" + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma")) + r")\b",
    re.I,
)
_MAX_LOC = 380
_MOCK_CUDA_H = """#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#define __global__
#define __device__
#define __host__
#define __shared__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(x)
struct float4 { float x, y, z, w; };
struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a=1, unsigned b=1, unsigned c=1): x(a), y(b), z(c) {} };
using cudaStream_t = void*;
using cudaError_t = int;
static constexpr cudaError_t cudaSuccess = 0;
static constexpr dim3 blockIdx(0,0,0), threadIdx(0,0,0);
inline float __shfl_down_sync(unsigned, float v, int) { return v; }
template <typename T> inline T __ldg(const T* p) { return *p; }
template <typename T> inline T __ldcs(const T* p) { return *p; }
inline cudaError_t cudaGetSymbolAddress(void** dst, const void* sym) { *dst = const_cast<void*>(sym); return cudaSuccess; }
"""


def _silu(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(np.float64), -60.0, 60.0)
    return values.astype(np.float64) / (1.0 + np.exp(-clipped))


def _calibrate_skip(
    gate: np.ndarray,
    up_act: np.ndarray,
    w_down_t: np.ndarray,
    target_skip_ratio: float,
) -> tuple[float, bool, np.ndarray, float, float, float]:
    gate_act = _silu(gate)
    mag = np.abs(gate_act)
    threshold = float(np.quantile(mag, target_skip_ratio))
    mask_le = mag <= threshold
    mask_lt = mag < threshold
    use_strict_lt = abs(float(mask_lt.mean()) - target_skip_ratio) < abs(float(mask_le.mean()) - target_skip_ratio)
    closed = mask_lt if use_strict_lt else mask_le
    hidden = gate_act * up_act.astype(np.float64)
    closed_hidden = np.where(closed, hidden, 0.0)
    closed_mean = closed_hidden.mean(axis=0)
    w_dt = w_down_t.astype(np.float64)
    folded_bias = (closed_mean @ w_dt).astype(np.float32)
    err_no_fold = closed_hidden @ w_dt
    err_fold = (closed_hidden - closed_mean[None, :]) @ w_dt
    mse_no_fold = float(np.mean(err_no_fold * err_no_fold))
    mse_fold = float(np.mean(err_fold * err_fold))
    return threshold, use_strict_lt, folded_bias, float(closed.mean()), mse_no_fold, mse_fold


@functools.lru_cache(maxsize=1)
def _load_cpu_lib():
    out = Path(tempfile.mkdtemp(prefix="cats_skip_cpu_")) / "cpu.so"
    subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-O2", "-shared", "-f" + "PIC", str(CPU_C), "-lm", "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    fp, up, ci, cf = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_float
    lib.fitq2_cats_skip_run.restype = None
    lib.fitq2_cats_skip_run.argtypes = [ci, ci, ci, cf, ci, ci, fp, fp, fp, fp, fp, up, fp]
    lib.fitq2_cats_skip_from_acts.restype = None
    lib.fitq2_cats_skip_from_acts.argtypes = [ci, ci, ci, cf, ci, ci, fp, fp, fp, fp, up, fp]
    return lib


def _ref_run(
    x: np.ndarray,
    gate: np.ndarray,
    w_up: np.ndarray,
    w_down_t: np.ndarray,
    folded_bias: np.ndarray | None,
    threshold: float,
    use_strict_lt: bool,
    gate_is_post_silu: bool = False,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    gate_act = gate.astype(np.float64) if gate_is_post_silu else _silu(gate)
    if active_mask is not None:
        is_open = active_mask != 0
    else:
        mag = np.abs(gate_act)
        is_open = (mag >= threshold) if use_strict_lt else (mag > threshold)
    up_act = x.astype(np.float64) @ w_up.astype(np.float64).T
    active_h = np.where(is_open, gate_act * up_act, 0.0)
    out = active_h @ w_down_t.astype(np.float64)
    if folded_bias is not None:
        out = out + folded_bias.astype(np.float64)[None, :]
    return out.astype(np.float32)


class TestFitq2CatsSkip(unittest.TestCase):
    def test_source_hygiene_loc_and_zero_model_names(self) -> None:
        for path in (CPU_C, CUDA_CU):
            text = path.read_text(encoding="utf-8")
            assert len(text.splitlines()) <= _MAX_LOC, path.name
            assert "SPDX-License-Identifier: Apache-2.0" in text
            assert _MODEL_RE.search(text) is None, path.name
        assert _MODEL_RE.search((ALGO_DIR / "spec.json").read_text(encoding="utf-8")) is None
        assert SUB_WRAP.exists()
        match = re.search(r'#include\s+"([^"]+)"', SUB_WRAP.read_text(encoding="utf-8"))
        assert match is not None
        assert (SUB_WRAP.parent / match.group(1)).resolve() == CUDA_CU.resolve()

    def test_skip_parity_and_bias_fold_mse_reduction(self) -> None:
        lib = _load_cpu_lib()
        fp, up = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)
        rng = np.random.default_rng(4815)
        tokens, hidden, inter = 64, 64, 128
        x = rng.normal(0.0, 0.5, (tokens, hidden)).astype(np.float32)
        w_up = rng.normal(0.25, 0.15, (inter, hidden)).astype(np.float32)
        w_down_t = rng.normal(0.0, 0.15, (inter, hidden)).astype(np.float32)
        gate = rng.normal(-0.35, 1.0, (tokens, inter)).astype(np.float32)
        up_act = (x.astype(np.float64) @ w_up.astype(np.float64).T).astype(np.float32)
        y_full = (_silu(gate) * up_act.astype(np.float64)) @ w_down_t.astype(np.float64)

        for target_skip in (0.35, 0.42, 0.50):
            thr, strict_lt, bias, achieved, mse_no_fold, mse_fold = _calibrate_skip(gate, up_act, w_down_t, target_skip)
            assert abs(achieved - target_skip) <= 0.01
            assert mse_fold < mse_no_fold

            out_fold = np.zeros((tokens, hidden), dtype=np.float32)
            out_unfold = np.zeros((tokens, hidden), dtype=np.float32)
            lib.fitq2_cats_skip_run(
                tokens, hidden, inter, thr, int(strict_lt), 0,
                x.ctypes.data_as(fp), gate.ctypes.data_as(fp), w_up.ctypes.data_as(fp),
                w_down_t.ctypes.data_as(fp), bias.ctypes.data_as(fp), None, out_fold.ctypes.data_as(fp),
            )
            lib.fitq2_cats_skip_run(
                tokens, hidden, inter, thr, int(strict_lt), 0,
                x.ctypes.data_as(fp), gate.ctypes.data_as(fp), w_up.ctypes.data_as(fp),
                w_down_t.ctypes.data_as(fp), None, None, out_unfold.ctypes.data_as(fp),
            )
            ref_fold = _ref_run(x, gate, w_up, w_down_t, bias, thr, strict_lt)
            assert float(np.max(np.abs(out_fold - ref_fold))) < 1e-4
            assert float(np.mean((y_full - out_fold) ** 2)) < float(np.mean((y_full - out_unfold) ** 2))

            out_acts = np.zeros((tokens, hidden), dtype=np.float32)
            lib.fitq2_cats_skip_from_acts(
                tokens, hidden, inter, thr, int(strict_lt), 0,
                gate.ctypes.data_as(fp), up_act.ctypes.data_as(fp), w_down_t.ctypes.data_as(fp),
                bias.ctypes.data_as(fp), None, out_acts.ctypes.data_as(fp),
            )
            assert float(np.max(np.abs(out_acts - ref_fold))) < 1e-4

    def test_strict_lt_tie_break_and_explicit_active_mask(self) -> None:
        lib = _load_cpu_lib()
        fp, up = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)
        rng = np.random.default_rng(77)
        tokens, hidden, inter = 4, 32, 16
        x = rng.normal(0.0, 0.5, (tokens, hidden)).astype(np.float32)
        w_up = rng.normal(0.0, 0.2, (inter, hidden)).astype(np.float32)
        w_down_t = rng.normal(0.0, 0.2, (inter, hidden)).astype(np.float32)
        bias = rng.normal(0.0, 0.05, (hidden,)).astype(np.float32)
        gate = np.full((tokens, inter), 0.5, dtype=np.float32)
        gate[:, :4] = 1.0

        for strict_lt in (0, 1):
            out = np.zeros((tokens, hidden), dtype=np.float32)
            lib.fitq2_cats_skip_run(
                tokens, hidden, inter, 0.5, strict_lt, 1,
                x.ctypes.data_as(fp), gate.ctypes.data_as(fp), w_up.ctypes.data_as(fp),
                w_down_t.ctypes.data_as(fp), bias.ctypes.data_as(fp), None, out.ctypes.data_as(fp),
            )
            ref = _ref_run(x, gate, w_up, w_down_t, bias, 0.5, bool(strict_lt), gate_is_post_silu=True)
            assert float(np.max(np.abs(out - ref))) < 1e-5

        out_le = np.zeros((tokens, hidden), dtype=np.float32)
        out_lt = np.zeros((tokens, hidden), dtype=np.float32)
        lib.fitq2_cats_skip_run(tokens, hidden, inter, 0.5, 0, 1, x.ctypes.data_as(fp), gate.ctypes.data_as(fp), w_up.ctypes.data_as(fp), w_down_t.ctypes.data_as(fp), bias.ctypes.data_as(fp), None, out_le.ctypes.data_as(fp))
        lib.fitq2_cats_skip_run(tokens, hidden, inter, 0.5, 1, 1, x.ctypes.data_as(fp), gate.ctypes.data_as(fp), w_up.ctypes.data_as(fp), w_down_t.ctypes.data_as(fp), bias.ctypes.data_as(fp), None, out_lt.ctypes.data_as(fp))
        assert float(np.max(np.abs(out_le - out_lt))) > 1e-3

        mask = rng.integers(0, 2, size=(tokens, inter), dtype=np.uint8)
        out_mask = np.zeros((tokens, hidden), dtype=np.float32)
        lib.fitq2_cats_skip_run(tokens, hidden, inter, 99.0, 0, 0, x.ctypes.data_as(fp), gate.ctypes.data_as(fp), w_up.ctypes.data_as(fp), w_down_t.ctypes.data_as(fp), bias.ctypes.data_as(fp), mask.ctypes.data_as(up), out_mask.ctypes.data_as(fp))
        ref_mask = _ref_run(x, gate, w_up, w_down_t, bias, 99.0, False, active_mask=mask)
        assert float(np.max(np.abs(out_mask - ref_mask))) < 1e-5

    def test_cuda_backend_compile_or_strict_mock_syntax(self) -> None:
        if has_sm121_gpu():
            nvcc = find_nvcc()
            assert nvcc is not None
            out_so = Path(tempfile.mkdtemp(prefix="cats_skip_gpu_")) / "champion.so"
            res = subprocess.run(
                [nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a", "-Xptxas=-v,-Werror", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", str(CUDA_CU), "-o", str(out_so)],
                capture_output=True, text=True,
            )
            assert res.returncode == 0, f"nvcc failed:\n{res.stdout}\n{res.stderr}"
            assert not re.findall(r"([1-9]\d*) bytes spill (?:stores|loads)", res.stdout + "\n" + res.stderr)
            sass = subprocess.run(["cuobjdump", "--dump-sass", str(out_so)], capture_output=True, text=True, check=True)
            assert not re.findall(r"desc\[UR[0-9]*[13579]\]", sass.stdout)
            rt, gpu = load_cudart(), ctypes.CDLL(str(out_so))
            vp = ctypes.c_void_p
            gpu.fitq2_cats_skip_cuda_launch.restype = None
            gpu.fitq2_cats_skip_cuda_launch.argtypes = [ctypes.c_int] * 3 + [ctypes.c_float] + [ctypes.c_int] * 2 + [vp] * 8
            rng = np.random.default_rng(19)
            x = rng.normal(0.0, 0.5, (8, 128)).astype(np.float32)
            gate = rng.normal(-0.3, 1.0, (8, 256)).astype(np.float32)
            w_up = rng.normal(0.0, 0.1, (256, 128)).astype(np.float32)
            w_down_t = rng.normal(0.0, 0.1, (256, 128)).astype(np.float32)
            bias = rng.normal(0.0, 0.05, (128,)).astype(np.float32)
            mask = rng.integers(0, 2, size=(8, 256), dtype=np.uint8)
            with DeviceBuf(rt, x.nbytes) as dx, DeviceBuf(rt, gate.nbytes) as dg, DeviceBuf(rt, w_up.nbytes) as dwu, DeviceBuf(rt, w_down_t.nbytes) as dwd, DeviceBuf(rt, bias.nbytes) as db, DeviceBuf(rt, mask.nbytes) as dm, DeviceBuf(rt, x.nbytes) as dout:
                dx.copy_from_bytes(x.tobytes())
                dg.copy_from_bytes(gate.tobytes())
                dwu.copy_from_bytes(w_up.tobytes())
                dwd.copy_from_bytes(w_down_t.tobytes())
                db.copy_from_bytes(bias.tobytes())
                dm.copy_from_bytes(mask.tobytes())
                for use_strict, post_silu, use_bias, use_mask in ((0, 0, True, False), (1, 1, True, False), (1, 0, False, True)):
                    ref_case = _ref_run(
                        x, gate, w_up, w_down_t, bias if use_bias else None, 0.25, bool(use_strict),
                        gate_is_post_silu=bool(post_silu), active_mask=mask if use_mask else None,
                    )
                    gpu.fitq2_cats_skip_cuda_launch(
                        8, 128, 256, 0.25, use_strict, post_silu,
                        dx.ptr, dg.ptr, dwu.ptr, dwd.ptr,
                        db.ptr if use_bias else None, dm.ptr if use_mask else None, dout.ptr, None,
                    )
                    assert rt.cudaStreamSynchronize(None) == 0
                    got = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(x.shape)
                    assert float(np.max(np.abs(got - ref_case))) < 1e-4, (use_strict, post_silu, use_bias, use_mask)
            return

        cxx = shutil.which("g++")
        assert cxx is not None
        with tempfile.TemporaryDirectory(prefix="cats_skip_cxx_") as tmp_dir:
            tmp = Path(tmp_dir)
            (tmp / "cuda_runtime.h").write_text(_MOCK_CUDA_H, encoding="utf-8")
            mock_src = re.sub(r"<<<[^>]+>>>\s*\(", "/*launch*/(", CUDA_CU.read_text(encoding="utf-8"))
            mock_src = mock_src.replace("const dim3 grid_up(", "(void)stream; const dim3 grid_up(")
            mock_src = mock_src.replace("cats_skip_up_kernel/*launch*/(", "(void)grid_up; cats_skip_up_kernel/*launch*/(")
            mock_src = mock_src.replace("cats_skip_down_kernel/*launch*/(", "(void)grid_down; cats_skip_down_kernel/*launch*/(")
            mock_cu = tmp / "champion_mock.cpp"
            mock_cu.write_text(mock_src, encoding="utf-8")
            res = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-fsyntax-only", f"-I{tmp}", str(mock_cu)], capture_output=True, text=True)
            assert res.returncode == 0, f"g++ stderr:\n{res.stderr}"

    def test_catalog_sync_check_clean(self) -> None:
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / "bench.py"), "--sync-check"], capture_output=True, text=True)
        assert res.returncode == 0, f"sync-check failed:\n{res.stdout}\n{res.stderr}"


if __name__ == "__main__":
    unittest.main()
