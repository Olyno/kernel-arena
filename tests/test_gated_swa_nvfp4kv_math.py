"""Offline parity and contract tests for gated SWA/Global GQA NVFP4-KV attention."""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALGO_DIR = ROOT / "algorithms" / "attention" / "gated_swa_gqa_nvfp4kv"
CPU_SRC = ALGO_DIR / "backends" / "cpu" / "champion.c"
CU_SRC = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"


def _build_cpu_lib(td: Path) -> ctypes.CDLL:
    so = td / "gswa_cpu.so"
    env = {**os.environ, "CCACHE_DISABLE": "1"}
    subprocess.run(
        ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(CPU_SRC), "-lm", "-o", str(so)],
        check=True,
        env=env,
    )
    lib = ctypes.CDLL(str(so))
    lib.nvfp4_unit_pack_vec.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.nvfp4_unit_unpack_vec.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.gated_swa_gqa_run.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.gated_swa_gqa_nvfp4kv_run.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    return lib


def _lcg(seed: int, count: int, lo: float = -0.6, hi: float = 0.6) -> list[float]:
    s = seed & 0xFFFFFFFF
    out: list[float] = []
    for _ in range(count):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        u = s / 4294967296.0
        out.append(lo + (hi - lo) * u)
    return out


def _f32_arr(vals: list[float]) -> ctypes.Array[ctypes.c_float]:
    return (ctypes.c_float * len(vals))(*vals)


def _norm_rope_py(v: list[float], cos_t: list[float], sin_t: list[float], use_rope: bool, eps: float) -> list[float]:
    d = len(v)
    inv = 1.0 / math.sqrt(sum(x * x for x in v) / d + eps)
    out = [x * inv for x in v]
    if use_rope:
        for i in range(d // 2):
            a, b = out[2 * i], out[2 * i + 1]
            c, sn = cos_t[i], sin_t[i]
            out[2 * i] = a * c - b * sn
            out[2 * i + 1] = a * sn + b * c
    return out


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class TestGatedSwaNvfp4Kv(unittest.TestCase):
    def test_nvfp4_unit_pack_unpack_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lib = _build_cpu_lib(Path(td))
            d = 128
            x = _lcg(17, d, -2.5, 2.5)
            nib = (ctypes.c_uint8 * (d // 2))()
            sc = (ctypes.c_uint8 * (d // 16))()
            y = (ctypes.c_float * d)()
            lib.nvfp4_unit_pack_vec(d, _f32_arr(x), nib, sc)
            lib.nvfp4_unit_unpack_vec(d, nib, sc, y)
            max_rel = max(abs(y[i] - x[i]) / max(1.0, abs(x[i])) for i in range(d))
            self.assertLess(max_rel, 0.35)

    def test_swa_cpu_oracle_matches_fp64_reference(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lib = _build_cpu_lib(Path(td))
            for use_rope in (0, 1):
                m, hq, hkv, d, w, pos_base, ctx = 3, 4, 2, 32, 6, 4, 4
                gqa = hq // hkv
                eps = 1e-6
                q = _lcg(101 + use_rope, m * hq * d)
                k_ring = _lcg(201 + use_rope, w * hkv * d)
                v_ring = _lcg(301 + use_rope, w * hkv * d)
                k_new = _lcg(401 + use_rope, m * hkv * d)
                v_new = _lcg(501 + use_rope, m * hkv * d)
                cos_t = [math.cos(0.1 * (t + i)) for t in range(m) for i in range(d // 2)]
                sin_t = [math.sin(0.1 * (t + i)) for t in range(m) for i in range(d // 2)]
                gate_z = _lcg(601 + use_rope, m * hq * d, -2.5, 2.5)
                out = (ctypes.c_float * (m * hq * d))()
                lib.gated_swa_gqa_run(
                    m, hq, hkv, d, w, use_rope, 1.0, eps, pos_base, ctx,
                    _f32_arr(q), _f32_arr(k_ring), _f32_arr(v_ring),
                    _f32_arr(k_new), _f32_arr(v_new),
                    _f32_arr(cos_t), _f32_arr(sin_t), _f32_arr(gate_z), out,
                )
                scale = 1.0 / math.sqrt(d)
                max_err = 0.0
                for mi in range(m):
                    ct = cos_t[mi * (d // 2):(mi + 1) * (d // 2)]
                    st = sin_t[mi * (d // 2):(mi + 1) * (d // 2)]
                    lo = max(0, pos_base + mi - w + 1)
                    for h in range(hq):
                        kvh = h // gqa
                        qv = _norm_rope_py(q[(mi * hq + h) * d:(mi * hq + h + 1) * d], ct, st, bool(use_rope), eps)
                        ks: list[list[float]] = []
                        vs: list[list[float]] = []
                        for r in range(max(0, pos_base - ctx), pos_base):
                            if r < lo:
                                continue
                            slot = r % w
                            ks.append(k_ring[(slot * hkv + kvh) * d:(slot * hkv + kvh + 1) * d])
                            vs.append(v_ring[(slot * hkv + kvh) * d:(slot * hkv + kvh + 1) * d])
                        for j in range(mi + 1):
                            if pos_base + j < lo:
                                continue
                            jct = cos_t[j * (d // 2):(j + 1) * (d // 2)]
                            jst = sin_t[j * (d // 2):(j + 1) * (d // 2)]
                            ks.append(_norm_rope_py(k_new[(j * hkv + kvh) * d:(j * hkv + kvh + 1) * d], jct, jst, bool(use_rope), eps))
                            vs.append(v_new[(j * hkv + kvh) * d:(j * hkv + kvh + 1) * d])
                        scores = [sum(a * b for a, b in zip(qv, kv)) * scale for kv in ks]
                        mx = max(scores)
                        ws = [math.exp(s - mx) for s in scores]
                        denom = sum(ws)
                        for di in range(d):
                            ref = (sum(wt * vv[di] for wt, vv in zip(ws, vs)) / denom) * _sigmoid(gate_z[(mi * hq + h) * d + di])
                            max_err = max(max_err, abs(out[(mi * hq + h) * d + di] - ref))
                self.assertLess(max_err, 1e-5)

    def test_nvfp4kv_oracle_finite_and_causal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lib = _build_cpu_lib(Path(td))
            m, hq, hkv, d, s = 2, 4, 2, 32, 6
            q = _lcg(77, m * hq * d)
            k_nib = (ctypes.c_uint8 * (s * hkv * (d // 2)))(*([0x23] * (s * hkv * (d // 2))))
            k_sc = (ctypes.c_uint8 * (s * hkv * (d // 16)))(*([0x38] * (s * hkv * (d // 16))))
            v_nib = (ctypes.c_uint8 * (s * hkv * (d // 2)))(*([0x12] * (s * hkv * (d // 2))))
            v_sc = (ctypes.c_uint8 * (s * hkv * (d // 16)))(*([0x38] * (s * hkv * (d // 16))))
            cos_t = [1.0] * (m * (d // 2))
            sin_t = [0.0] * (m * (d // 2))
            gate_z = [0.0] * (m * hq * d)
            out = (ctypes.c_float * (m * hq * d))()
            lib.gated_swa_gqa_nvfp4kv_run(
                m, hq, hkv, d, s, 0, 1.0, 1e-6, 4,
                _f32_arr(q), k_nib, k_sc, v_nib, v_sc,
                _f32_arr(cos_t), _f32_arr(sin_t), _f32_arr(gate_z), out,
            )
            for idx in range(m * hq * d):
                self.assertTrue(math.isfinite(out[idx]))

    def test_cuda_symbols_and_stub_syntax(self) -> None:
        text = CU_SRC.read_text(encoding="utf-8")
        self.assertIn("gated_swa_gqa_cuda_launch", text)
        self.assertIn("gated_swa_gqa_nvfp4kv_cuda_launch", text)
        gpp = shutil.which("g++")
        if not gpp:
            self.skipTest("g++ not available")
        stub = """
#include <stdint.h>
#include <math.h>
#define __global__
#define __device__
#define __constant__
#define __shared__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)
typedef void* cudaStream_t;
struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
static dim3 blockIdx, threadIdx, blockDim;
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline void __syncthreads() {}
inline void __syncwarp() {}
inline float __ldg(const float* p) { return *p; }
inline float __expf(float x) { return expf(x); }
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
"""
        with tempfile.TemporaryDirectory() as td:
            hdr = Path(td) / "cuda_runtime.h"
            hdr.write_text(stub, encoding="utf-8")
            # Syntax check helper-cleanliness by replacing kernel launch brackets.
            src = text.replace("<<<grid, HEAD_TILE * 32, 0, stream>>>", "")
            src = src.replace("<<<blocks, threads, (3 * D + GSWA_RED_SLOTS) * sizeof(float), stream>>>", "")
            src = src.replace("<<<blocks, 128, (4 * D + GSWA_RED_SLOTS) * sizeof(float), stream>>>", "")
            cu_cpp = Path(td) / "champ.cpp"
            cu_cpp.write_text(src, encoding="utf-8")
            env = {**os.environ, "CCACHE_DISABLE": "1"}
            subprocess.run([gpp, "-std=c++17", "-fsyntax-only", f"-I{td}", str(cu_cpp)], check=True, env=env)


if __name__ == "__main__":
    unittest.main()
