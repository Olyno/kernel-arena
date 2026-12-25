"""Test suite and pure-Python reference codec for gemm/bf16_rans_gemm (B16R v2)."""

from __future__ import annotations

import ctypes
import functools
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

ALGO_DIR = ROOT / "algorithms" / "gemm" / "bf16_rans_gemm"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
CUDA_CU = CUDA_DIR / "champion.cu"

BR_MAGIC = 0x52363142
BR_VERSION = 2
RANS_M = 4096
RANS_L = 65536
LUT_OFF = 32
ESC_SYM = 15
_MODEL_RE = re.compile(r"\b(glimmer|muse|qwen|deepseek|mistral|dflash|llama)\b", re.I)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    bits = arr.astype(np.float32).view(np.uint32)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)


def bf16_u16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def normalize_pair_freqs_12bit(pairs: np.ndarray) -> np.ndarray:
    counts = np.bincount(pairs.reshape(-1), minlength=256).astype(np.int64)
    freqs = np.zeros(256, dtype=np.uint32)
    nz = np.nonzero(counts)[0]
    total = int(counts.sum())
    scaled = np.maximum(np.floor(counts[nz] * RANS_M / total).astype(np.int64), 1)
    diff = RANS_M - int(scaled.sum())
    frac = counts[nz] * RANS_M / total - np.floor(counts[nz] * RANS_M / total)
    if diff > 0:
        for idx in np.argsort(-frac)[:diff]:
            scaled[idx] += 1
    elif diff < 0:
        rem = -diff
        for idx in np.argsort(-scaled):
            take = min(rem, int(scaled[idx]) - 1)
            scaled[idx] -= take
            rem -= take
            if rem == 0:
                break
    freqs[nz] = scaled.astype(np.uint32)
    assert int(freqs.sum()) == RANS_M
    return freqs


def encode_b16r_py(bf16_w: np.ndarray) -> tuple[bytes, int]:
    """Encode [N, K] uint16 BF16 weights into B16R v2 blob; returns (blob, base_exp)."""
    N, K = bf16_w.shape
    assert K % 2 == 0
    exps = ((bf16_w >> 7) & 0xFF).astype(np.uint8)
    sm = (((bf16_w >> 8) & 0x80) | (bf16_w & 0x7F)).astype(np.uint8)

    hist = np.bincount(exps.reshape(-1), minlength=256)
    best_base, best_cov = 1, -1
    for base in range(1, 242):
        cov = int(hist[base : base + 14].sum())
        if cov > best_cov:
            best_base, best_cov = base, cov

    sym4 = np.full_like(exps, ESC_SYM)
    sym4[exps == 0] = 0
    in_win = (exps >= best_base) & (exps <= best_base + 13)
    sym4[in_win] = (1 + (exps[in_win].astype(np.int32) - best_base)).astype(np.uint8)
    pairs = (sym4[:, 0::2] | (sym4[:, 1::2] << 4)).astype(np.uint8)

    freqs = normalize_pair_freqs_12bit(pairs)
    cum = np.zeros(257, dtype=np.uint32)
    cum[1:] = np.cumsum(freqs, dtype=np.uint32)

    lut = np.zeros(RANS_M, dtype=np.uint32)
    for sym in range(256):
        f = int(freqs[sym])
        for slot in range(int(cum[sym]), int(cum[sym + 1])):
            lut[slot] = sym | ((f - 1) << 8) | ((slot - int(cum[sym])) << 20)

    states = []
    word_offs = [0]
    esc_offs = [0]
    rans_words: list[int] = []
    esc_bytes = bytearray()

    for row in range(N):
        for p in range(K // 2):
            if sym4[row, p * 2] == ESC_SYM:
                esc_bytes.append(int(exps[row, p * 2]))
            if sym4[row, p * 2 + 1] == ESC_SYM:
                esc_bytes.append(int(exps[row, p * 2 + 1]))
        esc_offs.append(len(esc_bytes))

        state = RANS_L
        rev: list[int] = []
        for p in range(K // 2 - 1, -1, -1):
            sym = int(pairs[row, p])
            f = int(freqs[sym])
            x_max = ((RANS_L >> 12) << 16) * f
            while state >= x_max:
                rev.append(state & 0xFFFF)
                state >>= 16
            state = ((state // f) << 12) + (state % f) + int(cum[sym])
        states.append(state)
        rans_words.extend(reversed(rev))
        word_offs.append(len(rans_words))

    meta = (
        struct.pack(f"<{N}I", *states)
        + struct.pack(f"<{N + 1}I", *word_offs)
        + struct.pack(f"<{N + 1}I", *esc_offs)
    )
    sm_bytes = sm.tobytes()
    rans_bytes = struct.pack(f"<{len(rans_words)}H", *rans_words) if rans_words else b""
    sm_off = LUT_OFF + RANS_M * 4 + len(meta)
    rans_off = (sm_off + len(sm_bytes) + 1) & ~1
    rans_pad = b"\x00" * (rans_off - (sm_off + len(sm_bytes)))
    esc_off = rans_off + len(rans_bytes)
    hdr = struct.pack("<8I", BR_MAGIC, BR_VERSION, N, K, best_base, sm_off, rans_off, esc_off)
    return hdr + lut.tobytes() + meta + sm_bytes + rans_pad + rans_bytes + bytes(esc_bytes), best_base


def make_bf16_case(M: int, N: int, K: int, seed: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5, 0.5, (M, K)).astype(np.float32)
    # Normal-ish weights produce a realistic exponent distribution (~10-11 bpw)
    w_f32 = (rng.standard_normal((N, K)) * 0.02).astype(np.float32)
    # Inject a few exact zeros and extreme exponents to exercise exp=0 and escape=15 paths
    w_f32[0, 0] = 0.0
    w_f32[1, 3] = np.float32(1e-12)
    w_f32[2, 5] = np.float32(1e8)
    w_bf16 = f32_to_bf16_u16(w_f32)
    return x, w_bf16


def ref_gemm_bf16(x: np.ndarray, w_bf16: np.ndarray) -> np.ndarray:
    x_bf16 = bf16_u16_to_f32(f32_to_bf16_u16(x))
    return (x_bf16 @ bf16_u16_to_f32(w_bf16).T).astype(np.float32)


@functools.lru_cache(maxsize=1)
def load_cpu_lib():
    tmp = Path(tempfile.mkdtemp(prefix="b16r_cpu_"))
    out = tmp / "cpu.so"
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-std=c99", "-O2", "-shared", "-fPIC", str(CPU_C), "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    u8p, u16p, f32p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float)
    lib.bf16_rans_decode_bf16_cpu.restype = ctypes.c_int
    lib.bf16_rans_decode_bf16_cpu.argtypes = [ctypes.c_int, ctypes.c_int, u8p, u16p]
    lib.bf16_rans_gemm_run.restype = None
    lib.bf16_rans_gemm_run.argtypes = [ctypes.c_int] * 3 + [f32p, u8p, f32p]
    return lib


class TestSourceHygiene(unittest.TestCase):
    def test_loc_spdx_and_no_model_names(self):
        for path in (CUDA_CU, CUDA_DIR / "bf16_rans_helpers.cuh"):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 400, path.name)
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        self.assertIsNone(_MODEL_RE.search((ALGO_DIR / "spec.json").read_text(encoding="utf-8")))


class TestCpuB16rCodecAndGemm(unittest.TestCase):
    def test_bit_exact_round_trip_and_bpw(self):
        lib = load_cpu_lib()
        for N, K, seed in ((128, 128, 1), (256, 512, 2)):
            _, w_bf16 = make_bf16_case(1, N, K, seed)
            blob, _ = encode_b16r_py(w_bf16)
            dec = np.zeros_like(w_bf16)
            rc = lib.bf16_rans_decode_bf16_cpu(
                N, K,
                (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob),
                dec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
            self.assertEqual(rc, 0)
            self.assertTrue(np.array_equal(dec, w_bf16), f"BF16 mismatch for {(N, K)}")
            if N >= 256:
                bpw = (len(blob) - (LUT_OFF + RANS_M * 4)) * 8.0 / (N * K)
                self.assertLess(bpw, 12.0, f"expected B16R v2 compression <12 bpw, got {bpw:.2f}")

    def test_cpu_gemm_small_m(self):
        lib = load_cpu_lib()
        for M, N, K, seed in ((1, 128, 128, 10), (8, 128, 128, 11), (16, 128, 256, 12), (17, 128, 256, 13), (32, 128, 128, 14)):
            x, w_bf16 = make_bf16_case(M, N, K, seed)
            blob, _ = encode_b16r_py(w_bf16)
            out = np.zeros((M, N), dtype=np.float32)
            lib.bf16_rans_gemm_run(
                M, N, K,
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            ref = ref_gemm_bf16(x, w_bf16)
            self.assertTrue(np.allclose(out, ref, atol=1e-3, rtol=1e-3), msg=(M, N, K))


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestGpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nvcc = find_nvcc()
        assert nvcc is not None
        out_so = Path(tempfile.mkdtemp(prefix="b16r_gpu_")) / "champion.so"
        cmd = [
            nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
            "-Xptxas=-v,-Werror", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared",
            str(CUDA_CU), "-o", str(out_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{res.stdout}\n{res.stderr}")
        log = res.stdout + "\n" + res.stderr
        spills = re.findall(r"([1-9]\d*) bytes spill (?:stores|loads)", log)
        assert not spills, f"PTX spills detected: {spills}\n{log}"
        sass = subprocess.run(["cuobjdump", "--dump-sass", str(out_so)], capture_output=True, text=True, check=True)
        bad_ur = re.findall(r"desc\[UR[0-9]*[13579]\]", sass.stdout)
        assert not bad_ur, f"Odd UR descriptor hazard detected: {bad_ur[:8]}"

        cls.rt = load_cudart()
        cls.lib = ctypes.CDLL(str(out_so))
        vp = ctypes.c_void_p
        cls.lib.bf16_rans_decode_bf16_cuda_launch.restype = ctypes.c_int
        cls.lib.bf16_rans_decode_bf16_cuda_launch.argtypes = [ctypes.c_int, ctypes.c_int, vp, vp, vp]
        cls.lib.bf16_rans_gemm_cuda_launch.restype = None
        cls.lib.bf16_rans_gemm_cuda_launch.argtypes = [ctypes.c_int] * 3 + [vp] * 4

    def test_gpu_bit_exact_decode_and_mma_gemm(self):
        rt = self.rt
        for M, N, K, seed in ((1, 128, 128, 21), (8, 128, 256, 22), (16, 256, 256, 23), (17, 128, 256, 24), (32, 256, 256, 25)):
            x, w_bf16 = make_bf16_case(M, N, K, seed)
            blob, _ = encode_b16r_py(w_bf16)
            with (
                DeviceBuf(rt, x.nbytes) as dx,
                DeviceBuf(rt, len(blob)) as db,
                DeviceBuf(rt, w_bf16.nbytes) as dw_out,
                DeviceBuf(rt, M * N * 4) as dout,
            ):
                dx.copy_from_bytes(x.tobytes())
                db.copy_from_bytes(blob)
                rc = self.lib.bf16_rans_decode_bf16_cuda_launch(N, K, db.ptr, dw_out.ptr, None)
                self.assertEqual(rc, 0)
                self.lib.bf16_rans_gemm_cuda_launch(M, N, K, dx.ptr, db.ptr, dout.ptr, None)
                self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                dec = np.frombuffer(dw_out.copy_to_bytes(), dtype=np.uint16).reshape(N, K)
                self.assertTrue(np.array_equal(dec, w_bf16), f"GPU BF16 decode mismatch {(M, N, K)}")
                got = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(M, N)
                ref = ref_gemm_bf16(x, w_bf16)
                self.assertTrue(np.allclose(got, ref, atol=2e-3, rtol=2e-3), msg=(M, N, K))


if __name__ == "__main__":
    unittest.main(verbosity=2)
