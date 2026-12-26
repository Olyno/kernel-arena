"""Parity, hygiene, graph-capture, and SM121a benchmark suite for grouped_moe_m32_union."""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._cuda_harness import DeviceBuf, compile_shared_so, has_sm121_gpu, load_cudart

ROOT = Path(__file__).resolve().parents[1]
SUB_DIR = ROOT / "submissions" / "moe" / "grouped_moe_fp4" / "cuda_sm121" / "grouped_moe_m32_union"
CHALLENGER = SUB_DIR / "challenger.cu"
_FILES = [SUB_DIR / n for n in ("grouped_moe_m32_union.h", "grouped_moe_m32_nvfp4.cuh", "grouped_moe_m32_route.cuh", "challenger.cu")]
_MAX_LOC = 380
_MODEL_RE = re.compile(r"\b(" + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma")) + r")\b", re.I)
_HOST_RE = re.compile(r"\b(" + "m" + "si|" + "gx" + "10|" + r"SP-\d+)\b")
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def _e4m3_table() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        e, m = (b >> 3) & 0xF, b & 0x7
        v = float(m) * (2.0 ** -9) if e == 0 else (float("nan") if (e == 15 and m == 7) else (1.0 + m * 0.125) * (2.0 ** (e - 7)))
        lut[b] = -v if (b & 0x80) else v
    return lut


_E4M3 = _e4m3_table()
_SAFE_E4M3 = np.array([(e << 3) | m for e in range(2, 7) for m in range(8)], dtype=np.uint8)


def _decode_nvfp4(w: np.ndarray, sc_e4m3: np.ndarray, s2: np.ndarray | None, cols: int) -> np.ndarray:
    nib = np.stack([_E2M1[w & 0xF], _E2M1[(w >> 4) & 0xF]], axis=-1).reshape(w.shape[0], w.shape[1], cols)
    out = nib.astype(np.float64) * np.repeat(_E4M3[sc_e4m3], 16, axis=2).astype(np.float64)
    return out * s2.astype(np.float64)[:, None, None] if s2 is not None else out


def _make_case(
    seed: int, tokens: int, hidden: int, inter: int, n_experts: int, top_k: int,
    *, with_cats: bool = False, vera_rank: int = 0, with_s2: bool = True, dup_routes: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    ids = np.empty((tokens, top_k), dtype=np.int32)
    for t in range(tokens):
        if dup_routes and top_k >= 2:
            pick = rng.integers(0, n_experts, size=top_k, dtype=np.int32)
            pick[1] = pick[0]
            ids[t] = pick
        else:
            ids[t] = rng.choice(n_experts, size=top_k, replace=(top_k > n_experts)).astype(np.int32)
    u = lambda lo, hi, sh: rng.uniform(lo, hi, sh).astype(np.float32)
    b = lambda sh: rng.integers(0, 256, sh, dtype=np.uint8)
    s = lambda sh: _SAFE_E4M3[rng.integers(0, len(_SAFE_E4M3), sh)]
    return {
        "shape": (tokens, hidden, inter, n_experts, top_k, vera_rank),
        "x": u(-0.5, 0.5, (tokens, hidden)), "ids": ids, "w": u(0.05, 0.5, (tokens, top_k)),
        "gw": b((n_experts, inter, hidden // 2)), "gs": s((n_experts, inter, hidden // 16)), "gs2": u(0.25, 1.5, (n_experts,)) if with_s2 else None,
        "uw": b((n_experts, inter, hidden // 2)), "us": s((n_experts, inter, hidden // 16)), "us2": u(0.25, 1.5, (n_experts,)) if with_s2 else None,
        "dw": b((n_experts, hidden, inter // 2)), "ds": s((n_experts, hidden, inter // 16)), "ds2": u(0.25, 1.5, (n_experts,)) if with_s2 else None,
        "cats": u(-0.2, 0.2, (hidden,)) if with_cats else None,
        "vu": u(-0.15, 0.15, (hidden, vera_rank)) if vera_rank > 0 else None,
        "vv": u(-0.15, 0.15, (vera_rank, hidden)) if vera_rank > 0 else None,
        "vd": u(-0.3, 0.3, (n_experts, vera_rank)) if vera_rank > 0 else None,
    }


def _ref_moe(c: dict) -> np.ndarray:
    tokens, hidden, inter, _e, top_k, vera_rank = c["shape"]
    x = c["x"].astype(np.float64)
    gw = _decode_nvfp4(c["gw"], c["gs"], c["gs2"], hidden)
    uw = _decode_nvfp4(c["uw"], c["us"], c["us2"], hidden)
    dw = _decode_nvfp4(c["dw"], c["ds"], c["ds2"], inter)
    out = np.zeros((tokens, hidden), dtype=np.float64)
    for t in range(tokens):
        for slot in range(top_k):
            ex, wt = int(c["ids"][t, slot]), float(c["w"][t, slot])
            g, u = gw[ex] @ x[t], uw[ex] @ x[t]
            out[t] += wt * (dw[ex] @ ((g / (1.0 + np.exp(-g))) * u))
    if vera_rank > 0:
        proj, vd = x @ c["vv"].astype(np.float64).T, c["vd"].astype(np.float64)
        gated = sum(c["w"][:, s:s + 1].astype(np.float64) * (proj * vd[c["ids"][:, s]]) for s in range(top_k))
        out += gated @ c["vu"].astype(np.float64).T
    if c["cats"] is not None:
        out += c["cats"].astype(np.float64)[None, :]
    return out


def _unique_expert_bytes(hidden: int, inter: int, n_active: int) -> int:
    return n_active * (2 * inter * (hidden // 2 + hidden // 16) + hidden * (inter // 2 + inter // 16) + 12)


_MOCK_CUDA = """#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#define __global__
#define __device__
#define __host__
#define __shared__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)
typedef int cudaError_t;
typedef void* cudaStream_t;
static constexpr cudaError_t cudaSuccess = 0;
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct __half2 { uint32_t v; };
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline float2 __half22float2(__half2) { return {0.f, 0.f}; }
static inline float __int_as_float(int v) { float f; __builtin_memcpy(&f, &v, 4); return f; }
template <typename T> static inline T __ldg(const T* p) { return *p; }
static inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
static inline float atomicAdd(float* p, float v) { *p += v; return *p; }
static inline int atomicAdd(int* p, int v) { int o = *p; *p += v; return o; }
static inline void __syncthreads() {}
static inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return 0; }
static inline cudaError_t cudaGetLastError() { return 0; }
struct { unsigned x = 0, y = 0, z = 0; } blockIdx, threadIdx;
"""
_PTR_KEYS = ("x", "ids", "w", "gw", "gs", "gs2", "uw", "us", "us2", "dw", "ds", "ds2", "cats", "vu", "vv", "vd")


def _bind_lib(so_path: Path) -> ctypes.CDLL:
    lib, vp = ctypes.CDLL(str(so_path)), ctypes.c_void_p
    lib.grouped_moe_m32_union_ws_bytes.argtypes = [ctypes.c_int] * 5
    lib.grouped_moe_m32_union_ws_bytes.restype = ctypes.c_size_t
    lib.grouped_moe_m32_union_run_cuda.argtypes = [ctypes.c_int] * 5 + [vp] * 16 + [ctypes.c_int, vp, vp, ctypes.c_size_t, vp]
    lib.grouped_moe_m32_union_run_cuda.restype = ctypes.c_int
    return lib


def _upload_case(rt: ctypes.CDLL, c: dict) -> tuple[list[int], list[DeviceBuf]]:
    ptrs: list[int] = []
    bufs: list[DeviceBuf] = []
    for key in _PTR_KEYS:
        arr = c[key]
        if arr is None:
            ptrs.append(0)
            continue
        a = np.ascontiguousarray(arr)
        b = DeviceBuf(rt, a.nbytes)
        bufs.append(b)
        assert int(rt.cudaMemcpy(b.ptr, ctypes.c_void_p(a.ctypes.data), a.nbytes, 1)) == 0
        ptrs.append(int(b.ptr.value or 0))
    return ptrs, bufs


def _run_gpu_case(lib: ctypes.CDLL, rt: ctypes.CDLL, c: dict, stream: int = 0) -> np.ndarray:
    tokens, hidden, inter, n_experts, top_k, vera_rank = c["shape"]
    ptrs, bufs = _upload_case(rt, c)
    try:
        out_arr = np.zeros((tokens, hidden), dtype=np.float32)
        out_b = DeviceBuf(rt, out_arr.nbytes)
        ws_need = int(lib.grouped_moe_m32_union_ws_bytes(tokens, inter, n_experts, top_k, vera_rank))
        ws_b = DeviceBuf(rt, ws_need)
        bufs.extend((out_b, ws_b))
        rc = int(lib.grouped_moe_m32_union_run_cuda(tokens, hidden, inter, n_experts, top_k, *ptrs, vera_rank, int(out_b.ptr.value or 0), int(ws_b.ptr.value or 0), ws_need, stream))
        assert rc == 0, f"launch failed rc={rc}"
        assert int(rt.cudaStreamSynchronize(ctypes.c_void_p(stream))) == 0
        assert int(rt.cudaMemcpy(ctypes.c_void_p(out_arr.ctypes.data), out_b.ptr, out_arr.nbytes, 2)) == 0
        return out_arr
    finally:
        for b in reversed(bufs):
            b.close()


class TestGroupedMoeM32Union(unittest.TestCase):
    def test_source_hygiene_and_loc(self) -> None:
        for path in _FILES:
            self.assertTrue(path.is_file(), f"missing {path}")
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), _MAX_LOC, f"{path.name} exceeds {_MAX_LOC} LoC")
            self.assertIsNone(_MODEL_RE.search(text), f"model name leak in {path.name}")
            self.assertIsNone(_HOST_RE.search(text), f"internal id/host leak in {path.name}")
        self.assertLessEqual(len(Path(__file__).read_text(encoding="utf-8").splitlines()), _MAX_LOC)

    def test_mock_cpp_syntax(self) -> None:
        gpp = shutil.which("g++")
        if gpp is None:
            self.skipTest("g++ not installed")
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "cuda_fp16.h").write_text(_MOCK_CUDA, encoding="utf-8")
            (tdir / "cuda_runtime.h").write_text("#pragma once\n", encoding="utf-8")
            src = tdir / "mock.cpp"
            src.write_text(re.sub(r"<<<[^>]+>>>", "", CHALLENGER.read_text(encoding="utf-8")), encoding="utf-8")
            env = dict(os.environ, CCACHE_DISABLE="1")
            res = subprocess.run([gpp, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", f"-I{tdir}", f"-I{SUB_DIR}", str(src)], capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_cpu_oracle_e4m3_and_math_sanity(self) -> None:
        ref = _ref_moe(_make_case(7, 4, 128, 128, 8, 2, with_cats=True, vera_rank=8, dup_routes=True))
        self.assertEqual(ref.shape, (4, 128))
        self.assertTrue(np.all(np.isfinite(ref)))

    def test_sm121_strict_ptx_parity_graph_and_bench(self) -> None:
        if not has_sm121_gpu():
            self.skipTest("SM121a GPU/nvcc not available locally")
        rt = load_cudart()
        with tempfile.TemporaryDirectory() as td:
            so_path = Path(td) / "gmoe_m32.so"
            info = compile_shared_so(CHALLENGER, so_path, arch="sm_121a", strict_ptx=True, extra_flags=("-std=c++17", "-Xptxas=-warn-spills"))
            self.assertEqual(info["spills_bytes"], 0, info["log"])
            cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
            if Path(cuobjdump).is_file():
                sass = subprocess.run([cuobjdump, "--dump-sass", str(so_path)], capture_output=True, text=True, check=True)
                odd_ur = len(re.findall(r"desc\[UR(?:[13579]|[1-5][13579])\]", sass.stdout))
                print(f"SASS odd_ur={odd_ur} max_regs={info['max_regs']} spills={info['spills_bytes']}")
                self.assertEqual(odd_ur, 0, f"found {odd_ur} odd UR descriptors")
            lib = _bind_lib(so_path)
            self.assertEqual(int(lib.grouped_moe_m32_union_ws_bytes(0, 512, 32, 6, 0)), 0)
            self.assertEqual(int(lib.grouped_moe_m32_union_run_cuda(0, 128, 128, 4, 2, *([0] * 21))), -1)
            self.assertEqual(int(lib.grouped_moe_m32_union_run_cuda(33, 128, 128, 4, 2, *([0] * 21))), -1)

            matrix = [
                ("m1_base", 1, 128, 128, 8, 2, False, 0, True, False),
                ("m8_cats", 8, 256, 128, 12, 4, True, 0, True, False),
                ("m16_vera", 16, 256, 128, 16, 4, False, 16, True, False),
                ("m32_both_dup", 32, 256, 128, 16, 4, True, 16, True, True),
                ("m32_null_s2", 32, 128, 128, 8, 2, True, 8, False, False),
                ("m32_edge_2048_512_k8", 32, 2048, 512, 32, 8, True, 16, True, False),
                ("m1_edge_5120_512", 1, 5120, 512, 24, 4, True, 16, True, False),
                ("m32_edge_5120_512", 32, 5120, 512, 24, 4, True, 16, True, False),
            ]
            for name, m, h, i, e, k, cats, vr, s2, dup in matrix:
                c = _make_case(101 + m + h, m, h, i, e, k, with_cats=cats, vera_rank=vr, with_s2=s2, dup_routes=dup)
                got = _run_gpu_case(lib, rt, c)
                ref = _ref_moe(c)
                max_abs = float(np.max(np.abs(got.astype(np.float64) - ref)))
                rel_l2 = float(np.linalg.norm(got.astype(np.float64) - ref) / max(np.linalg.norm(ref), 1e-30))
                print(f"PARITY {name}: max_abs={max_abs:.3e} rel_l2={rel_l2:.3e} union={len(np.unique(c['ids']))}")
                self.assertLessEqual(rel_l2, 2e-3, f"{name}: rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}")

            stream, graph = ctypes.c_void_p(0), ctypes.c_void_p(0)
            assert int(rt.cudaStreamCreate(ctypes.byref(stream))) == 0
            ptrs, bufs = _upload_case(rt, _make_case(777, 16, 256, 128, 12, 4, with_cats=True, vera_rank=8))
            try:
                out_b = DeviceBuf(rt, 16 * 256 * 4)
                ws_need = int(lib.grouped_moe_m32_union_ws_bytes(16, 128, 12, 4, 8))
                ws_b = DeviceBuf(rt, ws_need + 16)
                bufs.extend((out_b, ws_b))
                ws_p, out_p = int(ws_b.ptr.value or 0), int(out_b.ptr.value or 0)
                self.assertEqual(int(lib.grouped_moe_m32_union_run_cuda(16, 256, 128, 12, 4, *ptrs, 8, out_p, 0, ws_need, stream)), -2)
                self.assertEqual(int(lib.grouped_moe_m32_union_run_cuda(16, 256, 128, 12, 4, *ptrs, 8, out_p, ws_p, ws_need - 1, stream)), -2)
                self.assertEqual(int(lib.grouped_moe_m32_union_run_cuda(16, 256, 128, 12, 4, *ptrs, 8, out_p, ws_p + 16, ws_need, stream)), -2)
                assert int(rt.cudaStreamBeginCapture(stream, 0)) == 0
                rc_cg = int(lib.grouped_moe_m32_union_run_cuda(16, 256, 128, 12, 4, *ptrs, 8, out_p, ws_p, ws_need, stream))
                assert int(rt.cudaStreamEndCapture(stream, ctypes.byref(graph))) == 0
                self.assertEqual(rc_cg, 0)
                self.assertTrue(bool(graph.value))
            finally:
                if graph.value:
                    rt.cudaGraphDestroy(graph)
                for b in reversed(bufs):
                    b.close()
                rt.cudaStreamDestroy(stream)

            if os.environ.get("ARENA_MOE_M32_BENCH") == "1":
                self._bench_sm121(lib, rt)

    def _bench_sm121(self, lib: ctypes.CDLL, rt: ctypes.CDLL) -> None:
        vp = ctypes.c_void_p
        for name, args in (("cudaEventCreate", [ctypes.POINTER(vp)]), ("cudaEventRecord", [vp, vp]), ("cudaEventSynchronize", [vp]), ("cudaEventElapsedTime", [ctypes.POINTER(ctypes.c_float), vp, vp]), ("cudaEventDestroy", [vp])):
            fn = getattr(rt, name); fn.argtypes, fn.restype = args, ctypes.c_int
        ev0, ev1 = vp(0), vp(0)
        rt.cudaEventCreate(ctypes.byref(ev0))
        rt.cudaEventCreate(ctypes.byref(ev1))
        for m, h, i, e, k in ((1, 4096, 512, 32, 6), (32, 4096, 512, 32, 6), (1, 5120, 512, 24, 4), (32, 5120, 512, 24, 4)):
            c = _make_case(900 + m + h, m, h, i, e, k, with_cats=True, vera_rank=16)
            n_act = int(len(np.unique(c["ids"])))
            ptrs, bufs = _upload_case(rt, c)
            out_b = DeviceBuf(rt, m * h * 4)
            ws_need = int(lib.grouped_moe_m32_union_ws_bytes(m, i, e, k, 16))
            ws_b = DeviceBuf(rt, ws_need)
            bufs.extend((out_b, ws_b))
            for _ in range(5):
                assert int(lib.grouped_moe_m32_union_run_cuda(m, h, i, e, k, *ptrs, 16, int(out_b.ptr.value or 0), int(ws_b.ptr.value or 0), ws_need, 0)) == 0
            rt.cudaStreamSynchronize(None)
            iters = 30
            rt.cudaEventRecord(ev0, None)
            for _ in range(iters):
                assert int(lib.grouped_moe_m32_union_run_cuda(m, h, i, e, k, *ptrs, 16, int(out_b.ptr.value or 0), int(ws_b.ptr.value or 0), ws_need, 0)) == 0
            rt.cudaEventRecord(ev1, None)
            rt.cudaEventSynchronize(ev1)
            ms = ctypes.c_float(0.0)
            rt.cudaEventElapsedTime(ctypes.byref(ms), ev0, ev1)
            us = (ms.value * 1000.0) / iters
            print(f"BENCH M={m} H={h} I={i} E={e} K={k} union={n_act}: {us:.2f} us  {(_unique_expert_bytes(h, i, n_act) / 1e9) / (us / 1e6):.2f} GB/s")
            for b in reversed(bufs):
                b.close()
        rt.cudaEventDestroy(ev0)
        rt.cudaEventDestroy(ev1)


if __name__ == "__main__":
    unittest.main()
