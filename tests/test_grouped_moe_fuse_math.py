"""Host parity harness for the fused MoE entrypoints in `moe/grouped_moe_fp4`.

Compiles the arena CPU C99 oracle (`-std=c99 -O2 -Wall -Wextra -Werror -shared -fPIC`)
and checks `swiglu_nvfp4_quant_run` and `moe_weighted_finalize_run` byte-exactly against
an independent FP64 NumPy reference (all-zero rows, negative extremes, zeroed groups,
`shared_out == NULL`, `shared_gate == NULL`, `top_k in {1, 4, 8}`), plus the sm_121a
stub-syntax / `extern "C"` launch-symbol contracts for both fused launchers.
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

ALGO_DIR = ARENA_ROOT / "algorithms" / "moe" / "grouped_moe_fp4"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
HELPER_CUH = ALGO_DIR / "backends" / "cuda_sm121" / "fused_swiglu_finalize.cuh"

F8_MAX = 448.0
E2M1_MID = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _gcc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


class _Lcg:
    def __init__(self, seed: int) -> None:
        self._s = seed & ((1 << 64) - 1)

    def next_u64(self) -> int:
        self._s = (self._s * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return self._s

    def uniform(self, lo: float, hi: float) -> float:
        u = float(self.next_u64() >> 40) / 16777216.0
        return lo + (hi - lo) * u

    def floats(self, n: int, lo: float, hi: float) -> np.ndarray:
        return np.array([self.uniform(lo, hi) for _ in range(n)], dtype=np.float32)


def _f8_decode_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.float64)
    for code in range(256):
        e, m = code >> 3, code & 7
        table[code] = m * 2.0 ** -9 if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return table


_F8_VAL = _f8_decode_table()


def _ref_e4m3_encode(v: np.ndarray) -> np.ndarray:
    out = np.zeros(v.shape, dtype=np.uint8)
    out[v >= 464.0] = 0x7E
    pos = (v > 0.0) & (v < 464.0)
    vp = v[pos]
    if vp.size == 0:
        return out
    _, x2 = np.frexp(vp)
    E = x2.astype(np.int64) - 1
    codes = np.zeros(vp.shape, dtype=np.int64)
    norm = E >= -6
    if np.any(norm):
        qn = np.ldexp(vp[norm], 3 - E[norm])
        mi = np.floor(qn)
        fr = qn - mi
        mi = (mi + ((fr > 0.5) | ((fr == 0.5) & (mi % 2 == 1))).astype(np.int64)).astype(np.int64)
        carry = mi == 16
        En = E[norm] + carry.astype(np.int64)
        mi = np.where(carry, 8, mi).astype(np.int64)
        eb = En + 7
        cn = (eb << 3) | (mi - 8)
        cn = np.where(eb > 15, 0x7E, cn)
        codes[norm] = cn
    if np.any(~norm):
        qs = vp[~norm] * 512.0
        mis = np.floor(qs)
        frs = qs - mis
        mis = (mis + ((frs > 0.5) | ((frs == 0.5) & (mis % 2 == 1))).astype(np.int64)).astype(np.int64)
        codes[~norm] = np.where(mis >= 8, 0x08, mis).astype(np.int64)
    out[pos] = codes.astype(np.uint8)
    return out


def _ref_swiglu_nvfp4(gate: np.ndarray, up: np.ndarray, group: int = 16):
    pairs, inter = gate.shape
    g = gate.astype(np.float64)
    u = up.astype(np.float64)
    with np.errstate(over="ignore"):
        h64 = g / (1.0 + np.exp(-g)) * u
    h = h64.astype(np.float32).astype(np.float64)
    amax_row = np.max(np.abs(h), axis=1)
    scale2 = (amax_row / (6.0 * F8_MAX)).astype(np.float32)
    s2 = scale2.astype(np.float64)

    groups = inter // group
    hg = h.reshape(pairs, groups, group)
    amax_g = np.max(np.abs(hg), axis=2)
    s_des = np.divide(amax_g / 6.0, np.where(s2 == 0.0, 1.0, s2)[:, None])
    code8 = _ref_e4m3_encode(s_des)
    se = _F8_VAL[code8] * s2[:, None]
    q = np.divide(np.abs(hg), np.where(se == 0.0, 1.0, se)[:, :, None])

    mag = np.zeros(q.shape, dtype=np.uint8)
    for t in E2M1_MID:
        mag = mag + (q >= t).astype(np.uint8)
    live = (se > 0.0)[:, :, None]
    nib = np.where(live, mag | np.where(np.signbit(hg), 8, 0).astype(np.uint8), 0).astype(np.uint8)
    packed = (nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).astype(np.uint8)
    return packed.reshape(pairs, inter // 2), code8, scale2


def _ref_finalize(eo, w, sh, sg, tokens, hidden, top_k):
    acc = np.zeros((tokens, hidden), dtype=np.float64)
    eod = eo.astype(np.float64).reshape(tokens, top_k, hidden)
    wd = w.astype(np.float64).reshape(tokens, top_k)
    for k in range(top_k):
        acc = acc + wd[:, k][:, None] * eod[:, k, :]
    if sh is not None:
        gain = np.ones(tokens, dtype=np.float64) if sg is None else sg.astype(np.float64)
        acc = acc + gain[:, None] * sh.astype(np.float64)
    return acc.astype(np.float32)


_FP32P = ctypes.POINTER(ctypes.c_float)
_UINT8P = ctypes.POINTER(ctypes.c_uint8)


class GroupedMoeFuseMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "champion_fused.so"
        build = subprocess.run(
            [_gcc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True,
        )
        assert build.returncode == 0, f"oracle build failed:\n{build.stderr}"
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.swiglu_nvfp4_quant_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, _FP32P, _FP32P, _UINT8P, _UINT8P, _FP32P,
        ]
        cls.lib.moe_weighted_finalize_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, _FP32P, _FP32P, _FP32P, _FP32P, _FP32P,
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @staticmethod
    def _f32(arr: np.ndarray):
        return arr.ctypes.data_as(_FP32P)

    @staticmethod
    def _u8(arr: np.ndarray):
        return arr.ctypes.data_as(_UINT8P)

    def _run_swiglu(self, gate: np.ndarray, up: np.ndarray) -> None:
        pairs, inter = gate.shape
        packed = np.full((pairs, inter // 2), 0xCD, dtype=np.uint8)
        scales = np.full((pairs, inter // 16), 0xCD, dtype=np.uint8)
        scale2 = np.full(pairs, np.nan, dtype=np.float32)
        self.lib.swiglu_nvfp4_quant_run(
            pairs, inter, 16, self._f32(gate), self._f32(up),
            self._u8(packed), self._u8(scales), self._f32(scale2),
        )
        pk_ref, sc_ref, s2_ref = _ref_swiglu_nvfp4(gate, up, 16)
        self.assertTrue(np.array_equal(packed, pk_ref), "E2M1 payload mismatch")
        self.assertTrue(np.array_equal(scales, sc_ref), "F8_E4M3 scale mismatch")
        self.assertTrue(np.array_equal(scale2, s2_ref), "scale2 mismatch")

    def test_swiglu_nvfp4_matches_fp64_reference(self) -> None:
        rng = _Lcg(0x1234ABCDEF012345)
        for pairs, inter in ((1, 16), (3, 64), (5, 48), (2, 1024), (4, 16)):
            gate = rng.floats(pairs * inter, -4.0, 4.0).reshape(pairs, inter)
            up = rng.floats(pairs * inter, -4.0, 4.0).reshape(pairs, inter)
            gate[0, :] = 0.0
            up[0, :] = 0.0
            gate[1 % pairs, :] = -65504.0
            up[1 % pairs, :] = 3.0e38
            gate[2 % pairs, 8:16] = 0.0
            up[2 % pairs, 8:16] = 0.0
            if pairs >= 3 and inter > 16:
                gate[2, :8] = -1e30
                up[2, :8] = -1e30
            with self.subTest(pairs=pairs, inter=inter):
                self._run_swiglu(gate, up)

    def test_swiglu_negative_zero_sign_bit(self) -> None:
        gate = np.array([-65504.0, 2.0, -0.5, 1.0] * 4, dtype=np.float32).reshape(1, 16)
        up = np.full(16, 65504.0, dtype=np.float32)
        gate[0, 1::2] = -3.0
        self._run_swiglu(gate, up)
        packed = np.full((1, 8), 0xCD, dtype=np.uint8)
        scales = np.full((1, 1), 0xCD, dtype=np.uint8)
        scale2 = np.full(1, np.nan, dtype=np.float32)
        self.lib.swiglu_nvfp4_quant_run(1, 16, 16, self._f32(gate), self._f32(up),
                                        self._u8(packed), self._u8(scales), self._f32(scale2))
        self.assertTrue(np.any(packed & 0x08), "negative-value nibbles must carry the sign bit")

    def test_swiglu_rejects_bad_geometry(self) -> None:
        packed = np.full((1, 8), 0xCD, dtype=np.uint8)
        scales = np.full((1, 8), 0xCD, dtype=np.uint8)
        scale2 = np.full(1, np.nan, dtype=np.float32)
        gate = np.zeros(24, dtype=np.float32)
        up = np.ones(24, dtype=np.float32)
        self.lib.swiglu_nvfp4_quant_run(1, 24, 16, self._f32(gate), self._f32(up),
                                        self._u8(packed), self._u8(scales), self._f32(scale2))
        self.assertTrue(np.all(packed == 0xCD) and np.all(scales == 0xCD))
        self.assertTrue(np.isnan(scale2[0]))

    def test_moe_weighted_finalize_matches_fp64_reference(self) -> None:
        rng = _Lcg(0xFEEDFACECAFEBEEF)
        cases = (
            (3, 64, 1, "both"),
            (2, 36, 4, "gate_null"),
            (5, 32, 8, "out_null"),
            (4, 64, 4, "both"),
            (2, 16, 1, "out_null"),
            (3, 48, 8, "gate_null"),
        )
        for tokens, hidden, top_k, mode in cases:
            n_eo = tokens * top_k
            eo = rng.floats(n_eo * hidden, -8.0, 8.0).reshape(n_eo, hidden)
            w = rng.floats(n_eo, 0.0, 1.5).reshape(tokens, top_k)
            sh = None if mode == "out_null" else rng.floats(tokens * hidden, -8.0, 8.0).reshape(tokens, hidden)
            sg = None if mode == "gate_null" else rng.floats(tokens, 0.0, 1.25)
            if mode == "both":
                eo[0, :] = -65504.0
                sg = sg.copy()
                sg[0] = 0.0
            eo = np.ascontiguousarray(eo)
            out = np.full((tokens, hidden), np.nan, dtype=np.float32)
            self.lib.moe_weighted_finalize_run(
                tokens, hidden, top_k, self._f32(eo), self._f32(w),
                self._f32(sh) if sh is not None else None,
                self._f32(sg) if sg is not None else None,
                self._f32(out),
            )
            ref = _ref_finalize(eo, w, sh, sg, tokens, hidden, top_k)
            with self.subTest(tokens=tokens, hidden=hidden, top_k=top_k, mode=mode):
                self.assertTrue(np.array_equal(out, ref))

    def test_finalize_handles_all_zero_inputs(self) -> None:
        tokens, hidden, top_k = 2, 8, 4
        eo = np.zeros((tokens * top_k, hidden), dtype=np.float32)
        w = np.zeros((tokens, top_k), dtype=np.float32)
        sh = np.zeros((tokens, hidden), dtype=np.float32)
        out = np.full((tokens, hidden), np.nan, dtype=np.float32)
        self.lib.moe_weighted_finalize_run(
            tokens, hidden, top_k, self._f32(eo), self._f32(w), self._f32(sh), None, self._f32(out))
        self.assertTrue(np.array_equal(out, np.zeros_like(out)))

    def test_cuda_stub_syntax_compiles(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        stub_runtime = (
            "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <math.h>\n"
            "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct uint3 { unsigned x, y, z; };\n"
            "extern uint3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\n"
            "struct float2 { float x, y; };\nstruct float4 { float x, y, z, w; };\n"
            "struct uint2 { unsigned x, y; };\nstruct uint4 { unsigned x, y, z, w; };\n"
            "inline float2 make_float2(float a, float b) { return float2{a, b}; }\n"
            "inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }\n"
            "inline uint2 make_uint2(unsigned a, unsigned b) { return uint2{a, b}; }\n"
            "inline void __syncthreads() {}\n"
            "enum { cudaSuccess = 0 };\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "inline float __expf(float x) { return expf(x); }\n"
            "inline unsigned __shfl_xor_sync(unsigned, unsigned v, unsigned) { return v; }\n"
            "template <typename T> inline cudaError_t cudaGetSymbolAddress(void** dst, const T& s) "
            "{ *dst = const_cast<void*>(static_cast<const void*>(&s)); return 0; }\n"
        )
        src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cuda_runtime.h").write_text(stub_runtime, encoding="utf-8")
            (Path(tmp) / "cuda_fp16.h").write_text("#pragma once\n", encoding="utf-8")
            env = os.environ.copy()
            env["CCACHE_DISABLE"] = "1"
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp), str(KERNEL_CU)],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_cuda_fused_launch_symbols(self) -> None:
        cu_txt = KERNEL_CU.read_text(encoding="utf-8")
        helper_txt = HELPER_CUH.read_text(encoding="utf-8")
        joined = cu_txt + "\n" + helper_txt
        for sym in ("swiglu_nvfp4_quant_cuda_launch", "moe_weighted_finalize_cuda_launch"):
            self.assertRegex(
                joined,
                r'extern\s+"C"\s+void\s+' + sym + r"\s*\(",
                f"missing extern \"C\" launcher: {sym}",
            )
        self.assertNotRegex(helper_txt, r"atomicAdd|atomicExch|atomicCAS|atomicMin|atomicMax")

    def test_original_launch_symbol_unchanged(self) -> None:
        spec = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in spec if e["algo"] == "moe/grouped_moe_fp4")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "grouped_moe_fp4_cuda_launch")

    def test_nvcc_spill_free_sm121a(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available on this host")
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "champion.o"
            proc = subprocess.run(
                [nvcc, "-O3", "-arch=sm_121a", "-Xptxas", "-v",
                 "-c", str(KERNEL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for line in proc.stderr.splitlines():
                if "spill stores" in line:
                    stores = int(re.search(r"(\d+) bytes spill stores", line).group(1))
                    self.assertEqual(stores, 0, f"PTX register spills: {line}")


if __name__ == "__main__":
    unittest.main()
