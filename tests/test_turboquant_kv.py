"""Test suite for attention/turboquant_kv (2.5-3.5-bit Hadamard-rotated KV + QJL correction)."""
from __future__ import annotations

import ctypes
import functools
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

ALGO_DIR = ROOT / "algorithms" / "attention" / "turboquant_kv"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CPU_HDR = ALGO_DIR / "backends" / "cpu" / "turboquant_kv_cpu_helpers.h"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
CUDA_CU = CUDA_DIR / "champion.cu"
CUDA_HDR = CUDA_DIR / "turboquant_kv_helpers.cuh"
CUDA_PACK = CUDA_DIR / "turboquant_kv_pack.cuh"
SUB_WRAP = ROOT / "submissions" / "attention" / "turboquant_kv" / "cuda_sm121" / "turboquant_kv" / "champion.cu"
_MODEL_RE = re.compile(
    r"\b(" + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma")) + r")\b",
    re.I,
)
_MAX_LOC = 380
_CB = {
    1: np.array([-0.79788456, 0.79788456], dtype=np.float32),
    2: np.array([-1.51041761, -0.45278003, 0.45278003, 1.51041761], dtype=np.float32),
    3: np.array([-2.15194570, -1.34390928, -0.75600528, -0.24509418, 0.24509418, 0.75600528, 1.34390928, 2.15194570], dtype=np.float32),
    4: np.array([
        -2.73258958, -2.06901723, -1.61804639, -1.25623120, -0.94234046, -0.65675912, -0.38804830, -0.12839503,
        0.12839503, 0.38804830, 0.65675912, 0.94234046, 1.25623120, 1.61804639, 2.06901723, 2.73258958,
    ], dtype=np.float32),
}
_MOCK_CUDA_H = """#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#define __global__
#define __device__
#define __host__
#define __shared__
#define __constant__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(x)
struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a=1, unsigned b=1, unsigned c=1): x(a), y(b), z(c) {} };
using cudaStream_t = void*;
static constexpr dim3 blockIdx(0,0,0), threadIdx(0,0,0);
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline void __syncwarp() {}
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
template <typename T> inline T __ldg(const T* p) { return *p; }
"""


def mode_bits(mode: int) -> tuple[int, int, int, int]:
    return (2, 1, 3, 2) if mode == 0 else ((3, 2, 4, 3) if mode == 2 else (2, 2, 3, 3))


def packed_bytes(head_dim: int, b_lo: int, b_hi: int) -> int:
    return ((head_dim // 2) * b_lo) // 8 + ((head_dim // 2) * b_hi) // 8


def rademacher_signs(seed: int, stream_id: int, head_dim: int) -> np.ndarray:
    idx = np.arange(head_dim, dtype=np.uint32)
    with np.errstate(over="ignore"):
        h = np.uint32(seed) ^ np.uint32((stream_id * 0x9E3779B9) & 0xFFFFFFFF) ^ (idx * np.uint32(0x85EBCA6B))
        h = (h ^ (h >> np.uint32(16))) * np.uint32(0x7FEB352D)
        h = (h ^ (h >> np.uint32(15))) * np.uint32(0x846CA68B)
        h = h ^ (h >> np.uint32(16))
    return np.where((h & np.uint32(1)) == 0, 1.0, -1.0).astype(np.float32)


def _fwht_blocks(vec: np.ndarray, block_len: int) -> np.ndarray:
    out = vec.astype(np.float32).reshape(-1, block_len).copy()
    stride = 1
    while stride < block_len:
        cur = out.reshape(-1, block_len // (2 * stride), 2, stride)
        a, b = cur[:, :, 0, :].copy(), cur[:, :, 1, :].copy()
        cur[:, :, 0, :], cur[:, :, 1, :] = a + b, a - b
        out = cur.reshape(-1, block_len)
        stride *= 2
    return (out / math.sqrt(float(block_len))).reshape(vec.shape).astype(np.float32)


def rht_forward(vec: np.ndarray, seed: int, stream_id: int) -> np.ndarray:
    head_dim = vec.shape[-1]
    signs = rademacher_signs(seed, stream_id, head_dim)
    return _fwht_blocks(vec.astype(np.float32) * signs, 128 if head_dim >= 128 else head_dim)


def rht_inverse(vec: np.ndarray, seed: int, stream_id: int) -> np.ndarray:
    head_dim = vec.shape[-1]
    signs = rademacher_signs(seed, stream_id, head_dim)
    return (_fwht_blocks(vec, 128 if head_dim >= 128 else head_dim) * signs).astype(np.float32)


def read_packed_bits(buf: np.ndarray, count: int, bits: int) -> np.ndarray:
    out = np.empty(count, dtype=np.int32)
    mask = (1 << bits) - 1
    for i in range(count):
        bit_pos = i * bits
        byte_idx, bit_off = bit_pos >> 3, bit_pos & 7
        raw = int(buf[byte_idx]) | ((int(buf[byte_idx + 1]) << 8) if bit_off + bits > 8 else 0)
        out[i] = (raw >> bit_off) & mask
    return out


def fp32_attention_ref(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    num_q, q_heads, head_dim = q.shape
    gqa, scale = q_heads // k.shape[1], 1.0 / math.sqrt(float(head_dim))
    out = np.zeros_like(q, dtype=np.float32)
    for m in range(num_q):
        for qh in range(q_heads):
            kvh = qh // gqa
            logits = (k[:, kvh, :] @ q[m, qh, :]) * scale
            probs = np.exp(logits - logits.max())
            out[m, qh, :] = (probs / probs.sum()) @ v[:, kvh, :]
    return out


def rel_l2_err(actual: np.ndarray, expected: np.ndarray) -> float:
    denom = float(np.linalg.norm(expected))
    return float(np.linalg.norm(actual - expected) / (denom if denom > 0.0 else 1.0))


def cosine_sim(actual: np.ndarray, expected: np.ndarray) -> float:
    na, ne = float(np.linalg.norm(actual)), float(np.linalg.norm(expected))
    return 0.0 if (na == 0.0 or ne == 0.0) else float(np.dot(actual.ravel(), expected.ravel()) / (na * ne))


@functools.lru_cache(maxsize=1)
def load_cpu_lib():
    out = Path(tempfile.mkdtemp(prefix="tqkv_cpu_")) / "cpu.so"
    subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-O2", "-shared", "-f" + "PIC", str(CPU_C), "-lm", "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    fp, up, ci, cu = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_uint32
    lib.turboquant_kv_pack_run.restype = None
    lib.turboquant_kv_pack_run.argtypes = [ci, ci, ci, ci, cu, fp, fp, up, up, fp, up, fp]
    lib.turboquant_kv_attention_run.restype = None
    lib.turboquant_kv_attention_run.argtypes = [ci, ci, ci, ci, ci, ci, cu, fp, up, up, fp, up, fp, fp]
    return lib


def pack_kv_cpu(lib, k_raw: np.ndarray, v_raw: np.ndarray, mode: int, seed: int):
    num_kv, kv_heads, head_dim = k_raw.shape
    k_lo, k_hi, v_lo, v_hi = mode_bits(mode)
    k_mse = np.zeros(num_kv * kv_heads * packed_bytes(head_dim, k_lo, k_hi), dtype=np.uint8)
    k_qjl = np.zeros(num_kv * kv_heads * (head_dim // 8), dtype=np.uint8)
    k_params = np.zeros(num_kv * kv_heads * 2, dtype=np.float32)
    v_code = np.zeros(num_kv * kv_heads * packed_bytes(head_dim, v_lo, v_hi), dtype=np.uint8)
    v_norms = np.zeros(num_kv * kv_heads, dtype=np.float32)
    fp, up = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)
    lib.turboquant_kv_pack_run(
        num_kv, kv_heads, head_dim, mode, seed,
        k_raw.ctypes.data_as(fp), v_raw.ctypes.data_as(fp),
        k_mse.ctypes.data_as(up), k_qjl.ctypes.data_as(up), k_params.ctypes.data_as(fp),
        v_code.ctypes.data_as(up), v_norms.ctypes.data_as(fp),
    )
    return k_mse, k_qjl, k_params, v_code, v_norms


def estimate_dot_from_packed(q: np.ndarray, k_mse: np.ndarray, k_qjl: np.ndarray, k_params: np.ndarray, mode: int, seed: int) -> float:
    head_dim = q.shape[0]
    half, (k_lo, k_hi, _, _) = head_dim // 2, mode_bits(mode)
    k_lo_bytes, inv_sqrt_d = (half * k_lo) // 8, 1.0 / math.sqrt(float(head_dim))
    q_rot = rht_forward(q, seed, 0)
    q_qjl = rht_forward(q_rot, seed, 1)
    k_hat = np.concatenate([_CB[k_lo][read_packed_bits(k_mse[:k_lo_bytes], half, k_lo)], _CB[k_hi][read_packed_bits(k_mse[k_lo_bytes:], half, k_hi)]])
    qjl_signs = np.where(read_packed_bits(k_qjl, head_dim, 1) != 0, 1.0, -1.0).astype(np.float32)
    return float(k_params[0]) * (float(np.dot(q_rot, k_hat)) * inv_sqrt_d + math.sqrt(math.pi / 2.0) * inv_sqrt_d * float(k_params[1]) * float(np.dot(q_qjl, qjl_signs)))


class TestSourceHygiene(unittest.TestCase):
    def test_loc_spdx_and_no_model_names(self):
        for path in (CUDA_CU, CUDA_HDR, CUDA_PACK, CPU_C, CPU_HDR):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), _MAX_LOC, path.name)
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        self.assertIsNone(_MODEL_RE.search((ALGO_DIR / "spec.json").read_text(encoding="utf-8")))
        self.assertTrue(SUB_WRAP.exists())

    def test_cuda_mock_cpp17_strict_syntax(self):
        cxx = shutil.which("g++")
        if cxx is None:
            self.skipTest("g++ not available")
        with tempfile.TemporaryDirectory(prefix="tqkv_cxx_") as tmp_dir:
            tmp = Path(tmp_dir)
            (tmp / "cuda_runtime.h").write_text(_MOCK_CUDA_H, encoding="utf-8")
            (tmp / "turboquant_kv_helpers.cuh").write_text(CUDA_HDR.read_text(encoding="utf-8"), encoding="utf-8")
            (tmp / "turboquant_kv_pack.cuh").write_text(CUDA_PACK.read_text(encoding="utf-8"), encoding="utf-8")
            mock_src = re.sub(r"<<<[^>]+>>>\s*\(", "/*launch*/(", CUDA_CU.read_text(encoding="utf-8"))
            mock_src = re.sub(r"(turboquant_kv_(?:pack|attention)_kernel<\d+>/\*launch\*/\()", r"(void)grid; (void)stream; \1", mock_src)
            mock_cu = tmp / "champion_mock.cpp"
            mock_cu.write_text(mock_src, encoding="utf-8")
            res = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-fsyntax-only", f"-I{tmp}", str(mock_cu)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"g++ stderr:\n{res.stderr}")


class TestCpuOracle(unittest.TestCase):
    def test_rht_orthogonality_and_inverse(self):
        rng = np.random.default_rng(11)
        for head_dim in (32, 64, 128, 256):
            q, k = rng.standard_normal(head_dim).astype(np.float32), rng.standard_normal(head_dim).astype(np.float32)
            qr, kr = rht_forward(q, 20250419, 0), rht_forward(k, 20250419, 0)
            self.assertLess(abs(float(np.dot(qr, kr)) - float(np.dot(q, k))), 1e-4)
            self.assertLess(float(np.max(np.abs(rht_inverse(qr, 20250419, 0) - q))), 1e-5)

    def test_unbiased_inner_product_and_monotonic_rmse(self):
        lib, rng, head_dim = load_cpu_lib(), np.random.default_rng(2025), 128
        rmses = []
        for mode, bpw in ((0, 2.5), (1, 3.0), (2, 3.5)):
            errs = []
            for idx in range(512):
                seed = 10000 + idx * 7
                q, k = rng.standard_normal(head_dim).astype(np.float32), rng.standard_normal(head_dim).astype(np.float32)
                if idx % 4 == 0:
                    k[idx % head_dim] *= 10.0
                q /= np.linalg.norm(q)
                k /= np.linalg.norm(k)
                km, kq, kp, _, _ = pack_kv_cpu(lib, k.reshape(1, 1, head_dim), k.reshape(1, 1, head_dim), mode, seed)
                errs.append(estimate_dot_from_packed(q, km, kq, kp, mode, seed) - float(np.dot(q, k)))
            bias, rmse = float(np.mean(errs)), float(np.sqrt(np.mean(np.square(errs))))
            rmses.append(rmse)
            self.assertLess(abs(bias), 0.008, msg=f"bpw={bpw} bias={bias}")
            self.assertLess(rmse, 0.05, msg=f"bpw={bpw} rmse={rmse}")
        self.assertTrue(rmses[0] > rmses[1] > rmses[2])

    def test_attention_accuracy_across_budgets_and_dims(self):
        lib, rng, seed = load_cpu_lib(), np.random.default_rng(99), 20250419
        fp, up = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)
        q = rng.standard_normal((2, 8, 128)).astype(np.float32)
        k = rng.standard_normal((64, 2, 128)).astype(np.float32)
        v = rng.standard_normal((64, 2, 128)).astype(np.float32)
        k[:, :, 3] *= 4.0
        ref, rel_errs = fp32_attention_ref(q, k, v), []
        for mode, bpw in ((0, 2.5), (1, 3.0), (2, 3.5)):
            k_lo, k_hi, v_lo, v_hi = mode_bits(mode)
            self.assertEqual(packed_bytes(128, k_lo, k_hi) + 16, int(128 * bpw / 8))
            self.assertEqual(packed_bytes(128, v_lo, v_hi), int(128 * bpw / 8))
            km, kq, kp, vc, vn = pack_kv_cpu(lib, k, v, mode, seed)
            out = np.zeros_like(q)
            lib.turboquant_kv_attention_run(2, 64, 8, 2, 128, mode, seed, q.ctypes.data_as(fp), km.ctypes.data_as(up), kq.ctypes.data_as(up), kp.ctypes.data_as(fp), vc.ctypes.data_as(up), vn.ctypes.data_as(fp), out.ctypes.data_as(fp))
            rel_err, cos = rel_l2_err(out, ref), cosine_sim(out, ref)
            rel_errs.append(rel_err)
            self.assertGreater(cos, 0.90, msg=f"bpw={bpw} cos={cos}")
            self.assertLess(rel_err, 0.45, msg=f"bpw={bpw} rel_l2={rel_err}")
        self.assertTrue(rel_errs[0] > rel_errs[1] > rel_errs[2])
        for head_dim in (32, 64, 128, 256):
            qd = rng.standard_normal((1, 4, head_dim)).astype(np.float32)
            kd = rng.standard_normal((16, 2, head_dim)).astype(np.float32)
            vd = rng.standard_normal((16, 2, head_dim)).astype(np.float32)
            km, kq, kp, vc, vn = pack_kv_cpu(lib, kd, vd, 1, seed)
            out = np.zeros_like(qd)
            lib.turboquant_kv_attention_run(1, 16, 4, 2, head_dim, 1, seed, qd.ctypes.data_as(fp), km.ctypes.data_as(up), kq.ctypes.data_as(up), kp.ctypes.data_as(fp), vc.ctypes.data_as(up), vn.ctypes.data_as(fp), out.ctypes.data_as(fp))
            self.assertGreater(cosine_sim(out, fp32_attention_ref(qd, kd, vd)), 0.90, msg=head_dim)


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestGpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nvcc = find_nvcc()
        assert nvcc is not None
        out_so = Path(tempfile.mkdtemp(prefix="tqkv_gpu_")) / "champion.so"
        res = subprocess.run([nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a", "-Xptxas=-v,-Werror", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", str(CUDA_CU), "-o", str(out_so)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{res.stdout}\n{res.stderr}")
        log = res.stdout + "\n" + res.stderr
        spills = re.findall(r"([1-9]\d*) bytes spill (?:stores|loads)", log)
        assert not spills, f"PTX spills detected: {spills}\n{log}"
        sass = subprocess.run(["cuobjdump", "--dump-sass", str(out_so)], capture_output=True, text=True, check=True)
        bad_ur = re.findall(r"desc\[UR[0-9]*[13579]\]", sass.stdout)
        assert not bad_ur, f"Odd UR descriptor hazard detected: {bad_ur[:8]}"
        cls.rt, cls.lib = load_cudart(), ctypes.CDLL(str(out_so))
        vp = ctypes.c_void_p
        cls.lib.turboquant_kv_pack_cuda_launch.restype = None
        cls.lib.turboquant_kv_pack_cuda_launch.argtypes = [ctypes.c_int] * 4 + [ctypes.c_uint32] + [vp] * 8
        cls.lib.turboquant_kv_attention_cuda_launch.restype = None
        cls.lib.turboquant_kv_attention_cuda_launch.argtypes = [ctypes.c_int] * 6 + [ctypes.c_uint32] + [vp] * 8

    def test_gpu_matches_cpu_all_modes_and_dims(self):
        rt, cpu, rng, seed = self.rt, load_cpu_lib(), np.random.default_rng(77), 20250419
        fp, up = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)
        for head_dim in (32, 64, 128, 256):
            for mode in (0, 1, 2):
                q = rng.standard_normal((2, 8, head_dim)).astype(np.float32)
                k = rng.standard_normal((32, 2, head_dim)).astype(np.float32)
                v = rng.standard_normal((32, 2, head_dim)).astype(np.float32)
                km, kq, kp, vc, vn = pack_kv_cpu(cpu, k, v, mode, seed)
                ref = np.zeros_like(q)
                cpu.turboquant_kv_attention_run(2, 32, 8, 2, head_dim, mode, seed, q.ctypes.data_as(fp), km.ctypes.data_as(up), kq.ctypes.data_as(up), kp.ctypes.data_as(fp), vc.ctypes.data_as(up), vn.ctypes.data_as(fp), ref.ctypes.data_as(fp))
                with DeviceBuf(rt, q.nbytes) as dq, DeviceBuf(rt, k.nbytes) as dk, DeviceBuf(rt, v.nbytes) as dv, DeviceBuf(rt, km.nbytes) as dkm, DeviceBuf(rt, kq.nbytes) as dkq, DeviceBuf(rt, kp.nbytes) as dkp, DeviceBuf(rt, vc.nbytes) as dvc, DeviceBuf(rt, vn.nbytes) as dvn, DeviceBuf(rt, q.nbytes) as dout:
                    dq.copy_from_bytes(q.tobytes())
                    dk.copy_from_bytes(k.tobytes())
                    dv.copy_from_bytes(v.tobytes())
                    self.lib.turboquant_kv_pack_cuda_launch(32, 2, head_dim, mode, seed, dk.ptr, dv.ptr, dkm.ptr, dkq.ptr, dkp.ptr, dvc.ptr, dvn.ptr, None)
                    self.lib.turboquant_kv_attention_cuda_launch(2, 32, 8, 2, head_dim, mode, seed, dq.ptr, dkm.ptr, dkq.ptr, dkp.ptr, dvc.ptr, dvn.ptr, dout.ptr, None)
                    self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                    got = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(q.shape)
                    self.assertLess(float(np.max(np.abs(got - ref))), 1e-4, msg=(head_dim, mode))
                    self.assertLess(rel_l2_err(got, ref), 1e-4, msg=(head_dim, mode))


if __name__ == "__main__":
    unittest.main(verbosity=2)
