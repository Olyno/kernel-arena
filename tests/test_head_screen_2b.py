"""Test and benchmark suite for sampling/head_screen_2b (split-bitplane LM head screener)."""

from __future__ import annotations

import ctypes
import functools
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

ALGO_DIR = ROOT / "algorithms" / "sampling" / "head_screen_2b"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
CUDA_CU = CUDA_DIR / "champion.cu"
CUDA_FILES = (
    CUDA_CU,
    CUDA_DIR / "head_screen_helpers.cuh",
    CUDA_DIR / "head_screen_baseline.cuh",
    CUDA_DIR / "head_screen_kernels.cuh",
    CUDA_DIR / "head_screen_stages.cuh",
    CUDA_DIR / "head_screen_v2_select.cuh",
    CUDA_DIR / "head_screen_v2_m1.cuh",
    CUDA_DIR / "head_screen_v2.cuh",
    CUDA_DIR / "head_screen_v2_launch.cuh",
)
CHALLENGER_DIR = ROOT / "submissions" / "sampling" / "head_screen_2b" / "cuda_sm121" / "lloyd_max_2b"
CHALLENGER_CU = CHALLENGER_DIR / "challenger.cu"
CHALLENGER_JSON = CHALLENGER_DIR / "submission.json"
CHALLENGER_FILES = (
    CHALLENGER_CU,
    CHALLENGER_DIR / "challenger_ops.cuh",
    CHALLENGER_DIR / "challenger_select.cuh",
    CHALLENGER_DIR / "challenger_launch.cuh",
)
# Token fragments avoid repeating banned names verbatim in source.
FORBIDDEN_FRAGMENTS = (
    "qw" + "en",
    "deep" + "seek",
    "lla" + "ma",
    "mis" + "tral",
    "glim" + "mer",
    "gem" + "ma",
    "pl" + "asm",
    "are" + "na_",
    "sp-" + "0",
    "gx" + "10",
)
HARDCODED_VOCAB_SIZES = ("128256", "151936", "152064", "202048", "248320", "248000")

E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_LUT = np.concatenate([E2M1_POS, -E2M1_POS]).astype(np.float32)


def e4m3_to_f32_arr(codes: np.ndarray) -> np.ndarray:
    c = codes.astype(np.uint32)
    exp = (c >> 3) & 0x0F
    man = c & 0x07
    sgn = np.where((c & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    sub = sgn * (man.astype(np.float32) / 512.0)
    norm = sgn * np.ldexp(1.0 + man.astype(np.float32) / 8.0, exp.astype(np.int32) - 7)
    out = np.where(exp == 0, sub, norm).astype(np.float32)
    out = np.where((exp == 15) & (man == 7), 0.0, out).astype(np.float32)
    return out


def quantize_nvfp4_and_bitplanes(
    weights: np.ndarray,
    scale2: float = 0.01,
    c0_int: int = 3,
    c1_int: int = 10,
) -> dict[str, np.ndarray]:
    """Encode float weights [V, K] into NVFP4 E2M1+E4M3 and 2-bit split bitplanes."""
    V, K = weights.shape
    assert K % 16 == 0 and K % 8 == 0
    w_g = weights.reshape(V, K // 16, 16)
    amax = np.max(np.abs(w_g), axis=2)
    target_sc = np.maximum(amax / (6.0 * scale2), 1.0 / 512.0)
    # Map positive target_sc to nearest E4M3 code in [1..126] (no NaN, positive)
    e4_vals = e4m3_to_f32_arr(np.arange(1, 127, dtype=np.uint8))
    idx = np.searchsorted(e4_vals, target_sc, side="left")
    idx = np.clip(idx, 0, len(e4_vals) - 1)
    w_scales = (idx + 1).astype(np.uint8)
    sc_eff = (e4_vals[idx] * scale2).astype(np.float32)

    w_norm_g = w_g / sc_eff[:, :, None]
    diffs = np.abs(w_norm_g[:, :, :, None] - E2M1_LUT[None, None, None, :])
    nib = np.argmin(diffs, axis=3).astype(np.uint8)
    nib_flat = nib.reshape(V, K)
    w_packed = (nib_flat[:, 0::2] | (nib_flat[:, 1::2] << 4)).astype(np.uint8)
    w_deq = (E2M1_LUT[nib_flat].reshape(V, K // 16, 16) * sc_eff[:, :, None]).reshape(V, K)

    # 2-bit split-bitplane Lloyd-Max representation on dequantized NVFP4 weights
    abs_w = np.abs(w_deq)
    tau = 0.98 * np.sqrt(np.mean(w_deq * w_deq, axis=1, keepdims=True) + 1e-12)
    is_neg = (w_deq < 0.0).astype(np.uint8)
    is_big = (abs_w >= tau).astype(np.uint8)

    plane_sign = np.packbits(is_neg, axis=1, bitorder="little")
    plane_mag = np.packbits(is_big, axis=1, bitorder="little")

    q_2b = np.where(is_big == 1, float(c1_int), float(c0_int)) * np.where(is_neg == 1, -1.0, 1.0)
    num = np.sum(w_deq * q_2b, axis=1)
    den = np.sum(q_2b * q_2b, axis=1) + 1e-12
    row_scale = (num / den).astype(np.float32)
    w_hat_2b = row_scale[:, None] * q_2b
    s1_mul = 0.5 * float(c0_int + c1_int)
    w_hat_1b = (row_scale * s1_mul)[:, None] * np.where(is_neg == 1, -1.0, 1.0)

    row_norm = np.linalg.norm(w_deq, axis=1).astype(np.float32)
    row_err_2b = (np.linalg.norm(w_deq - w_hat_2b, axis=1) * 1.001 + 1e-5).astype(np.float32)
    row_err_1b = (np.linalg.norm(w_deq - w_hat_1b, axis=1) * 1.001 + 1e-5).astype(np.float32)

    return {
        "w_deq": w_deq.astype(np.float32),
        "w_packed": np.ascontiguousarray(w_packed),
        "w_scales": np.ascontiguousarray(w_scales),
        "plane_sign": np.ascontiguousarray(plane_sign),
        "plane_mag": np.ascontiguousarray(plane_mag),
        "row_scale": np.ascontiguousarray(row_scale),
        "row_norm": np.ascontiguousarray(row_norm),
        "row_err_2b": np.ascontiguousarray(row_err_2b),
        "row_err_1b": np.ascontiguousarray(row_err_1b),
    }


def make_synthetic_x(
    rng: np.random.Generator,
    w_deq: np.ndarray,
    M: int,
    dist: str,
) -> np.ndarray:
    V, K = w_deq.shape
    x = rng.normal(0.0, 1.0 / np.sqrt(K), (M, K)).astype(np.float32)
    if dist == "flat":
        return x
    if dist == "skewed":
        # Realistic skewed LLM logits: add a moderate aligned component along random vocab rows.
        for r in range(M):
            hot = rng.integers(0, V, size=8)
            dir_v = w_deq[hot[0]] / (np.linalg.norm(w_deq[hot[0]]) + 1e-8)
            x[r] = 0.72 * x[r] + 0.35 * dir_v
            for rank_i, h in enumerate(hot[1:4]):
                dv = w_deq[h] / (np.linalg.norm(w_deq[h]) + 1e-8)
                x[r] += (0.14 / (rank_i + 1)) * dv
        return x.astype(np.float32)
    if dist == "peaked":
        # Super-peaked distribution where winner dominates Cauchy-Schwarz residual bound.
        for r in range(M):
            hot = int(rng.integers(0, V))
            x[r] = (w_deq[hot] / (np.linalg.norm(w_deq[hot]) + 1e-8)).astype(np.float32)
        return x
    raise ValueError(f"unknown dist: {dist}")


@functools.lru_cache(maxsize=1)
def load_cpu_lib() -> ctypes.CDLL:
    tmp = Path(tempfile.mkdtemp(prefix="head_screen_cpu_"))
    out = tmp / "cpu.so"
    cc = os.environ.get("CC", "cc")
    subprocess.run(
        [cc, "-std=c99", "-O2", "-shared", "-fPIC", str(CPU_C), "-lm", "-o", str(out)],
        check=True,
    )
    lib = ctypes.CDLL(str(out))
    fp = ctypes.POINTER(ctypes.c_float)
    up = ctypes.POINTER(ctypes.c_uint8)
    ip = ctypes.POINTER(ctypes.c_int32)
    lib.head_screen_2b_run.restype = None
    lib.head_screen_2b_run.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, ctypes.c_int,
        fp, up, up, up, up, fp, fp, fp, fp, ip, fp,
    ]
    return lib


class TestSourceHygiene(unittest.TestCase):
    def test_loc_and_safety_rules(self):
        for path in (*CUDA_FILES, *CHALLENGER_FILES, CPU_C):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 380, path.name)
            self.assertNotIn("cp.async.cg.L2::cache_hint", text, path.name)
            lowered = text.lower()
            for token in FORBIDDEN_FRAGMENTS:
                self.assertNotIn(token, lowered, f"forbidden token in {path.name}")
            for vocab in HARDCODED_VOCAB_SIZES:
                self.assertNotIn(vocab, text, f"hardcoded vocab size {vocab} in {path.name}")

    def test_challenger_contract_and_metadata(self):
        self.assertTrue(CHALLENGER_JSON.is_file(), "missing submission.json")
        meta = json.loads(CHALLENGER_JSON.read_text(encoding="utf-8"))
        self.assertEqual(meta["algo"], "sampling/head_screen_2b")
        self.assertEqual(meta["backend"], "cuda_sm121")
        self.assertEqual(meta["entry_point"], "challenger.cu")
        self.assertEqual(meta["symbol"], "head_screen_2b_cuda_launch")
        self.assertEqual(meta["language"], "cuda")
        self.assertIn("-Xptxas=-v,-Werror", meta["compile_flags"])
        meta_lower = json.dumps(meta).lower()
        for token in FORBIDDEN_FRAGMENTS:
            self.assertNotIn(token, meta_lower, "forbidden token in submission.json")

        combined_src = "\n".join(path.read_text(encoding="utf-8") for path in CHALLENGER_FILES)
        self.assertIn("__launch_bounds__", combined_src)
        self.assertIn("evict_first_policy", combined_src)
        self.assertIn("head_screen_2b_cuda_launch", combined_src)
        self.assertIn("head_screen_2b_challenger_launch_ex", combined_src)
        self.assertIn("head_screen_2b_challenger_workspace_bytes", combined_src)
        self.assertIn("(wn + e2) * ex", combined_src)
        self.assertIn("(wn + e1) * ex", combined_src)
        self.assertIn("if constexpr (USE_MAG)", combined_src)
        self.assertIn("c0_int < 0 || c1_int > 127 || c1_int < c0_int", combined_src)
        self.assertIn("hs_bp_screen_tc_k", combined_src)
        self.assertIn("hs_bp_screen_m1_k", combined_src)
        self.assertIn("hs_bp_screen_dp4a_k", combined_src)
        self.assertNotIn("malloc(", combined_src)
        self.assertNotIn("new ", combined_src)
        self.assertIsNone(re.search(r"\bmsi\b", combined_src, re.IGNORECASE))


class TestCpuOracle(unittest.TestCase):
    def test_cpu_modes_and_certified_exactness(self):
        lib = load_cpu_lib()
        rng = np.random.default_rng(7)
        V, K, M, k_res, s1k = 256, 128, 3, 16, 64
        w = rng.normal(0.0, 0.05, (V, K)).astype(np.float32)
        enc = quantize_nvfp4_and_bitplanes(w)
        fp = ctypes.POINTER(ctypes.c_float)
        up = ctypes.POINTER(ctypes.c_uint8)
        ip = ctypes.POINTER(ctypes.c_int32)

        for dist in ("flat", "skewed", "peaked"):
            x = make_synthetic_x(rng, enc["w_deq"], M, dist)
            ref_ids = np.zeros((M, k_res), dtype=np.int32)
            ref_vals = np.zeros((M, k_res), dtype=np.float32)
            lib.head_screen_2b_run(
                M, V, K, k_res, 0, s1k, ctypes.c_float(0.01), 3, 10,
                x.ctypes.data_as(fp),
                enc["w_packed"].ctypes.data_as(up),
                enc["w_scales"].ctypes.data_as(up),
                enc["plane_sign"].ctypes.data_as(up),
                enc["plane_mag"].ctypes.data_as(up),
                enc["row_scale"].ctypes.data_as(fp),
                enc["row_norm"].ctypes.data_as(fp),
                enc["row_err_2b"].ctypes.data_as(fp),
                enc["row_err_1b"].ctypes.data_as(fp),
                ref_ids.ctypes.data_as(ip),
                ref_vals.ctypes.data_as(fp),
            )
            for cert_mode in (3, 4, 5):
                got_ids = np.zeros((M, k_res), dtype=np.int32)
                got_vals = np.zeros((M, k_res), dtype=np.float32)
                lib.head_screen_2b_run(
                    M, V, K, k_res, cert_mode, s1k, ctypes.c_float(0.01), 3, 10,
                    x.ctypes.data_as(fp),
                    enc["w_packed"].ctypes.data_as(up),
                    enc["w_scales"].ctypes.data_as(up),
                    enc["plane_sign"].ctypes.data_as(up),
                    enc["plane_mag"].ctypes.data_as(up),
                    enc["row_scale"].ctypes.data_as(fp),
                    enc["row_norm"].ctypes.data_as(fp),
                    enc["row_err_2b"].ctypes.data_as(fp),
                    enc["row_err_1b"].ctypes.data_as(fp),
                    got_ids.ctypes.data_as(ip),
                    got_vals.ctypes.data_as(fp),
                )
                if cert_mode == 5:
                    self.assertTrue(np.array_equal(got_ids[:, 0], ref_ids[:, 0]), f"mode=5 dist={dist}")
                    self.assertTrue(np.allclose(got_vals[:, 0], ref_vals[:, 0], atol=1e-5))
                else:
                    self.assertTrue(np.array_equal(got_ids, ref_ids), f"mode={cert_mode} dist={dist}")
                    self.assertTrue(np.allclose(got_vals, ref_vals, atol=1e-5))

    def test_cpu_top256_recall_skewed_flat_peaked(self):
        lib = load_cpu_lib()
        rng = np.random.default_rng(2026)
        V, K, M, k_res, s1k = 512, 128, 2, 256, 384
        w = rng.normal(0.0, 0.05, (V, K)).astype(np.float32)
        enc = quantize_nvfp4_and_bitplanes(w, scale2=0.01, c0_int=3, c1_int=10)
        fp = ctypes.POINTER(ctypes.c_float)
        up = ctypes.POINTER(ctypes.c_uint8)
        ip = ctypes.POINTER(ctypes.c_int32)

        for dist in ("flat", "skewed", "peaked"):
            x = make_synthetic_x(rng, enc["w_deq"], M, dist)
            # Independent NumPy ground-truth oracle from dequantized NVFP4 weights.
            np_logits = x @ enc["w_deq"].T
            np_top256 = np.argsort(-np_logits, axis=1, kind="stable")[:, :k_res].astype(np.int32)

            ref_ids = np.zeros((M, k_res), dtype=np.int32)
            ref_vals = np.zeros((M, k_res), dtype=np.float32)
            lib.head_screen_2b_run(
                M, V, K, k_res, 0, s1k, ctypes.c_float(0.01), 3, 10,
                x.ctypes.data_as(fp),
                enc["w_packed"].ctypes.data_as(up),
                enc["w_scales"].ctypes.data_as(up),
                enc["plane_sign"].ctypes.data_as(up),
                enc["plane_mag"].ctypes.data_as(up),
                enc["row_scale"].ctypes.data_as(fp),
                enc["row_norm"].ctypes.data_as(fp),
                enc["row_err_2b"].ctypes.data_as(fp),
                enc["row_err_1b"].ctypes.data_as(fp),
                ref_ids.ctypes.data_as(ip),
                ref_vals.ctypes.data_as(fp),
            )
            self.assertTrue(np.array_equal(ref_ids[:, 0], np_top256[:, 0]), f"numpy top-1 mismatch dist={dist}")
            for row in range(M):
                recall_ref = len(set(ref_ids[row].tolist()) & set(np_top256[row].tolist())) / float(k_res)
                self.assertEqual(recall_ref, 1.0, f"numpy top-256 recall={recall_ref} dist={dist}")

            for cert_mode in (3, 4):
                got_ids = np.zeros((M, k_res), dtype=np.int32)
                got_vals = np.zeros((M, k_res), dtype=np.float32)
                lib.head_screen_2b_run(
                    M, V, K, k_res, cert_mode, s1k, ctypes.c_float(0.01), 3, 10,
                    x.ctypes.data_as(fp),
                    enc["w_packed"].ctypes.data_as(up),
                    enc["w_scales"].ctypes.data_as(up),
                    enc["plane_sign"].ctypes.data_as(up),
                    enc["plane_mag"].ctypes.data_as(up),
                    enc["row_scale"].ctypes.data_as(fp),
                    enc["row_norm"].ctypes.data_as(fp),
                    enc["row_err_2b"].ctypes.data_as(fp),
                    enc["row_err_1b"].ctypes.data_as(fp),
                    got_ids.ctypes.data_as(ip),
                    got_vals.ctypes.data_as(fp),
                )
                self.assertTrue(np.array_equal(got_ids[:, 0], ref_ids[:, 0]), f"top-1 mode={cert_mode} dist={dist}")
                for row in range(M):
                    recall = len(set(got_ids[row].tolist()) & set(ref_ids[row].tolist())) / float(k_res)
                    self.assertEqual(recall, 1.0, f"top-256 recall={recall} mode={cert_mode} dist={dist}")
                self.assertTrue(np.array_equal(got_ids, ref_ids), f"order mismatch mode={cert_mode} dist={dist}")
                self.assertTrue(np.allclose(got_vals, ref_vals, atol=1e-5))

            got_ids_t1 = np.zeros((M, k_res), dtype=np.int32)
            got_vals_t1 = np.zeros((M, k_res), dtype=np.float32)
            lib.head_screen_2b_run(
                M, V, K, k_res, 5, s1k, ctypes.c_float(0.01), 3, 10,
                x.ctypes.data_as(fp),
                enc["w_packed"].ctypes.data_as(up),
                enc["w_scales"].ctypes.data_as(up),
                enc["plane_sign"].ctypes.data_as(up),
                enc["plane_mag"].ctypes.data_as(up),
                enc["row_scale"].ctypes.data_as(fp),
                enc["row_norm"].ctypes.data_as(fp),
                enc["row_err_2b"].ctypes.data_as(fp),
                enc["row_err_1b"].ctypes.data_as(fp),
                got_ids_t1.ctypes.data_as(ip),
                got_vals_t1.ctypes.data_as(fp),
            )
            self.assertTrue(np.array_equal(got_ids_t1[:, 0], ref_ids[:, 0]), f"mode=5 top-1 dist={dist}")
            self.assertTrue(np.allclose(got_vals_t1[:, 0], ref_vals[:, 0], atol=1e-5))

            # Non-certified screen mode 1 sanity: preserves winner on peaked/skewed distributions.
            got_ids_s1 = np.zeros((M, k_res), dtype=np.int32)
            got_vals_s1 = np.zeros((M, k_res), dtype=np.float32)
            lib.head_screen_2b_run(
                M, V, K, k_res, 1, s1k, ctypes.c_float(0.01), 3, 10,
                x.ctypes.data_as(fp),
                enc["w_packed"].ctypes.data_as(up),
                enc["w_scales"].ctypes.data_as(up),
                enc["plane_sign"].ctypes.data_as(up),
                enc["plane_mag"].ctypes.data_as(up),
                enc["row_scale"].ctypes.data_as(fp),
                enc["row_norm"].ctypes.data_as(fp),
                enc["row_err_2b"].ctypes.data_as(fp),
                enc["row_err_1b"].ctypes.data_as(fp),
                got_ids_s1.ctypes.data_as(ip),
                got_vals_s1.ctypes.data_as(fp),
            )
            if dist in ("skewed", "peaked"):
                self.assertTrue(np.array_equal(got_ids_s1[:, 0], ref_ids[:, 0]), f"mode=1 top-1 dist={dist}")
            self.assertTrue(np.all(np.diff(got_vals_s1, axis=1) <= 1e-6))

    def test_cpu_cauchy_schwarz_sound_bound(self):
        rng = np.random.default_rng(909)
        V, K = 64, 128
        w = rng.normal(0.0, 0.05, (V, K)).astype(np.float32)
        for c0_int, c1_int in ((0, 10), (3, 10)):
            enc = quantize_nvfp4_and_bitplanes(w, scale2=0.01, c0_int=c0_int, c1_int=c1_int)
            w_deq = enc["w_deq"]
            is_neg = np.unpackbits(enc["plane_sign"], axis=1, bitorder="little")[:, :K]
            is_big = np.unpackbits(enc["plane_mag"], axis=1, bitorder="little")[:, :K]
            q_2b = np.where(is_big == 1, float(c1_int), float(c0_int)) * np.where(is_neg == 1, -1.0, 1.0)
            w_hat_2b = enc["row_scale"][:, None] * q_2b
            s1_mul = 0.5 * float(c0_int + c1_int)
            w_hat_1b = (enc["row_scale"] * s1_mul)[:, None] * np.where(is_neg == 1, -1.0, 1.0)

            x = rng.normal(0.0, 1.0 / np.sqrt(K), K).astype(np.float32)
            s_x = float(np.max(np.abs(x)) / 127.0)
            qx = np.clip(np.rint(x / s_x), -127, 127).astype(np.float32)
            x_hat = qx * s_x
            x_norm = float(np.linalg.norm(x))
            err_x = float(np.linalg.norm(x - x_hat)) * (1.0 + 1e-4) + 1e-6

            max_wn = float(np.max(enc["row_norm"]))
            max_e2 = float(np.max(enc["row_err_2b"]))
            max_e1 = float(np.max(enc["row_err_1b"]))
            # Verify sound bound (max_w_norm + max_err) * err_x covers approximation error.
            exact = w_deq @ x
            approx_2b = w_hat_2b @ x_hat
            approx_1b = w_hat_1b @ x_hat
            bound_2b = max_e2 * x_norm + (max_wn + max_e2) * err_x
            bound_1b = max_e1 * x_norm + (max_wn + max_e1) * err_x
            self.assertTrue(np.all(np.abs(exact - approx_2b) <= bound_2b))
            self.assertTrue(np.all(np.abs(exact - approx_1b) <= bound_1b))


def build_cuda_so(entry_cu: Path = CUDA_CU) -> tuple[Path, str]:
    nvcc = find_nvcc()
    assert nvcc is not None
    out_so = Path(tempfile.mkdtemp(prefix="head_screen_gpu_")) / "kernel.so"
    cmd = [
        nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
        "-Xptxas=-v,-Werror", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared",
        str(entry_cu), "-o", str(out_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    log = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        raise RuntimeError(f"nvcc failed:\n{log}")
    spills = re.findall(r"([1-9]\d*) bytes spill (?:stores|loads)", log)
    assert not spills, f"PTX spills detected: {spills}\n{log}"
    stacks = re.findall(r"([1-9]\d*) bytes stack frame", log)
    assert not stacks, f"PTX stack frames detected: {stacks}\n{log}"
    sass = subprocess.run(["cuobjdump", "--dump-sass", str(out_so)], capture_output=True, text=True, check=True)
    bad_ur = re.findall(r"desc\[UR[0-9]*[13579]\]", sass.stdout)
    assert not bad_ur, f"Odd UR descriptor hazard detected: {bad_ur[:8]}"
    return out_so, log


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestGpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out_so, log = build_cuda_so()
        cls.ptxas_log = log
        cls.rt = load_cudart()
        cls.lib = ctypes.CDLL(str(out_so))
        vp = ctypes.c_void_p
        cls.lib.head_screen_2b_workspace_bytes.restype = ctypes.c_size_t
        cls.lib.head_screen_2b_workspace_bytes.argtypes = [ctypes.c_int] * 5
        cls.lib.head_screen_2b_cuda_launch_ex.restype = None
        cls.lib.head_screen_2b_cuda_launch_ex.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int,
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.c_size_t, vp,
        ]
        cls.lib.head_screen_2b_pack_kslab.restype = None
        cls.lib.head_screen_2b_pack_kslab.argtypes = [ctypes.c_int, ctypes.c_int, vp, vp, vp, vp, vp]
        cls.lib.head_screen_2b_v2_workspace_bytes.restype = ctypes.c_size_t
        cls.lib.head_screen_2b_v2_workspace_bytes.argtypes = [ctypes.c_int] * 5
        cls.lib.head_screen_2b_cuda_launch_v2.restype = None
        cls.lib.head_screen_2b_cuda_launch_v2.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.c_size_t, vp,
        ]

    def test_gpu_exactness_and_modes_m1_to_64(self):
        cpu = load_cpu_lib()
        rt = self.rt
        rng = np.random.default_rng(123)
        fp = ctypes.POINTER(ctypes.c_float)
        up = ctypes.POINTER(ctypes.c_uint8)
        ip = ctypes.POINTER(ctypes.c_int32)

        for M, V, K, k_res, s1k in (
            (1, 512, 128, 16, 64),
            (4, 512, 256, 16, 64),
            (8, 512, 256, 16, 64),
            (16, 512, 256, 16, 64),
            (32, 512, 256, 16, 64),
            (64, 512, 256, 16, 64),
        ):
            w = rng.normal(0.0, 0.05, (V, K)).astype(np.float32)
            enc = quantize_nvfp4_and_bitplanes(w)
            ws_bytes = self.lib.head_screen_2b_workspace_bytes(M, V, K, k_res, s1k)
            with (
                DeviceBuf(rt, enc["w_packed"].nbytes) as dwp,
                DeviceBuf(rt, enc["w_scales"].nbytes) as dws_arr,
                DeviceBuf(rt, enc["plane_sign"].nbytes) as dps,
                DeviceBuf(rt, enc["plane_mag"].nbytes) as dpm,
                DeviceBuf(rt, enc["row_scale"].nbytes) as drs,
                DeviceBuf(rt, enc["row_norm"].nbytes) as drn,
                DeviceBuf(rt, enc["row_err_2b"].nbytes) as de2,
                DeviceBuf(rt, enc["row_err_1b"].nbytes) as de1,
                DeviceBuf(rt, ws_bytes) as dws,
                DeviceBuf(rt, 4) as dfb,
            ):
                dwp.copy_from_bytes(enc["w_packed"].tobytes())
                dws_arr.copy_from_bytes(enc["w_scales"].tobytes())
                dps.copy_from_bytes(enc["plane_sign"].tobytes())
                dpm.copy_from_bytes(enc["plane_mag"].tobytes())
                drs.copy_from_bytes(enc["row_scale"].tobytes())
                drn.copy_from_bytes(enc["row_norm"].tobytes())
                de2.copy_from_bytes(enc["row_err_2b"].tobytes())
                de1.copy_from_bytes(enc["row_err_1b"].tobytes())

                for dist in ("flat", "skewed", "peaked"):
                    x = make_synthetic_x(rng, enc["w_deq"], M, dist)
                    ref_ids = np.zeros((M, k_res), dtype=np.int32)
                    ref_vals = np.zeros((M, k_res), dtype=np.float32)
                    cpu.head_screen_2b_run(
                        M, V, K, k_res, 0, s1k, ctypes.c_float(0.01), 3, 10,
                        x.ctypes.data_as(fp),
                        enc["w_packed"].ctypes.data_as(up),
                        enc["w_scales"].ctypes.data_as(up),
                        enc["plane_sign"].ctypes.data_as(up),
                        enc["plane_mag"].ctypes.data_as(up),
                        enc["row_scale"].ctypes.data_as(fp),
                        enc["row_norm"].ctypes.data_as(fp),
                        enc["row_err_2b"].ctypes.data_as(fp),
                        enc["row_err_1b"].ctypes.data_as(fp),
                        ref_ids.ctypes.data_as(ip),
                        ref_vals.ctypes.data_as(fp),
                    )
                    with (
                        DeviceBuf(rt, x.nbytes) as dx,
                        DeviceBuf(rt, M * k_res * 4) as doid,
                        DeviceBuf(rt, M * k_res * 4) as doval,
                    ):
                        dx.copy_from_bytes(x.tobytes())
                        for mode in (0, 3, 4, 5):
                            self.lib.head_screen_2b_cuda_launch_ex(
                                M, V, K, k_res, mode, s1k, ctypes.c_float(0.01), 3, 10,
                                dx.ptr, dwp.ptr, dws_arr.ptr, dps.ptr, dpm.ptr,
                                drs.ptr, drn.ptr, de2.ptr, de1.ptr,
                                doid.ptr, doval.ptr, dfb.ptr, dws.ptr, ws_bytes, None,
                            )
                            self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                            got_ids = np.frombuffer(doid.copy_to_bytes(), dtype=np.int32).reshape(M, k_res)
                            got_vals = np.frombuffer(doval.copy_to_bytes(), dtype=np.float32).reshape(M, k_res)
                            if mode in (3, 4):
                                self.assertTrue(
                                    np.array_equal(got_ids, ref_ids),
                                    f"cert mismatch M={M} K={K} dist={dist} mode={mode}",
                                )
                                self.assertTrue(np.allclose(got_vals, ref_vals, atol=1e-4, rtol=1e-4))
                            elif mode == 5:
                                self.assertTrue(
                                    np.array_equal(got_ids[:, 0], ref_ids[:, 0]),
                                    f"cert top-1 mismatch M={M} K={K} dist={dist}",
                                )
                                self.assertTrue(np.allclose(got_vals[:, 0], ref_vals[:, 0], atol=1e-4, rtol=1e-4))
                            else:
                                # mode=0 uses BF16 Tensor Core for M>=8 -> verify top-1 exact & high top-k overlap
                                top1_ok = np.mean(got_ids[:, 0] == ref_ids[:, 0])
                                self.assertGreaterEqual(top1_ok, 1.0, f"mode=0 top1 mismatch M={M} dist={dist}")

    def test_gpu_v2_kslab_fused_topk_and_cert_top1(self):
        cpu = load_cpu_lib()
        rt = self.rt
        rng = np.random.default_rng(456)
        fp = ctypes.POINTER(ctypes.c_float)
        up = ctypes.POINTER(ctypes.c_uint8)
        ip = ctypes.POINTER(ctypes.c_int32)

        for M, V, K, k_cand, top_k in (
            (1, 512, 256, 64, 16),
            (16, 512, 256, 64, 16),
            (32, 512, 256, 64, 16),
            (64, 512, 256, 128, 32),
        ):
            w = rng.normal(0.0, 0.05, (V, K)).astype(np.float32)
            enc = quantize_nvfp4_and_bitplanes(w)
            ws_bytes = self.lib.head_screen_2b_v2_workspace_bytes(M, V, K, k_cand, top_k)
            with (
                DeviceBuf(rt, enc["w_packed"].nbytes) as dwp,
                DeviceBuf(rt, enc["w_scales"].nbytes) as dws_arr,
                DeviceBuf(rt, enc["plane_sign"].nbytes) as dps,
                DeviceBuf(rt, enc["plane_mag"].nbytes) as dpm,
                DeviceBuf(rt, enc["plane_sign"].nbytes) as dts,
                DeviceBuf(rt, enc["plane_mag"].nbytes) as dtm,
                DeviceBuf(rt, enc["row_scale"].nbytes) as drs,
                DeviceBuf(rt, enc["row_norm"].nbytes) as drn,
                DeviceBuf(rt, enc["row_err_2b"].nbytes) as de2,
                DeviceBuf(rt, ws_bytes) as dws,
                DeviceBuf(rt, 4) as dfb,
            ):
                dwp.copy_from_bytes(enc["w_packed"].tobytes())
                dws_arr.copy_from_bytes(enc["w_scales"].tobytes())
                dps.copy_from_bytes(enc["plane_sign"].tobytes())
                dpm.copy_from_bytes(enc["plane_mag"].tobytes())
                drs.copy_from_bytes(enc["row_scale"].tobytes())
                drn.copy_from_bytes(enc["row_norm"].tobytes())
                de2.copy_from_bytes(enc["row_err_2b"].tobytes())
                self.lib.head_screen_2b_pack_kslab(V, K, dps.ptr, dpm.ptr, dts.ptr, dtm.ptr, None)
                self.assertEqual(rt.cudaStreamSynchronize(None), 0)

                for dist in ("flat", "skewed", "peaked"):
                    x = make_synthetic_x(rng, enc["w_deq"], M, dist)
                    ref_ids = np.zeros((M, top_k), dtype=np.int32)
                    ref_vals = np.zeros((M, top_k), dtype=np.float32)
                    cpu.head_screen_2b_run(
                        M, V, K, top_k, 0, k_cand, ctypes.c_float(0.01), 3, 10,
                        x.ctypes.data_as(fp),
                        enc["w_packed"].ctypes.data_as(up),
                        enc["w_scales"].ctypes.data_as(up),
                        enc["plane_sign"].ctypes.data_as(up),
                        enc["plane_mag"].ctypes.data_as(up),
                        enc["row_scale"].ctypes.data_as(fp),
                        enc["row_norm"].ctypes.data_as(fp),
                        enc["row_err_2b"].ctypes.data_as(fp),
                        enc["row_err_1b"].ctypes.data_as(fp),
                        ref_ids.ctypes.data_as(ip),
                        ref_vals.ctypes.data_as(fp),
                    )
                    with (
                        DeviceBuf(rt, x.nbytes) as dx,
                        DeviceBuf(rt, M * top_k * 4) as doid,
                        DeviceBuf(rt, M * top_k * 4) as doval,
                    ):
                        dx.copy_from_bytes(x.tobytes())
                        # Test mode=5 certified exact top-1 (100.00% exact top-1).
                        self.lib.head_screen_2b_cuda_launch_v2(
                            M, V, K, k_cand, top_k, 5, 1, ctypes.c_float(0.01), 3, 10,
                            dx.ptr, dwp.ptr, dws_arr.ptr, dts.ptr, dtm.ptr,
                            drs.ptr, drn.ptr, de2.ptr,
                            doid.ptr, doval.ptr, dfb.ptr, dws.ptr, ws_bytes, None,
                        )
                        self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                        got_ids = np.frombuffer(doid.copy_to_bytes(), dtype=np.int32).reshape(M, top_k)
                        got_vals = np.frombuffer(doval.copy_to_bytes(), dtype=np.float32).reshape(M, top_k)
                        self.assertTrue(
                            np.array_equal(got_ids[:, 0], ref_ids[:, 0]),
                            f"v2 mode=5 top-1 mismatch M={M} dist={dist}",
                        )
                        self.assertTrue(np.allclose(got_vals[:, 0], ref_vals[:, 0], atol=1e-4, rtol=1e-4))
                        fb = int(np.frombuffer(dfb.copy_to_bytes(), dtype=np.int32)[0])
                        if dist == "peaked":
                            self.assertEqual(fb, 0, f"expected 0 fallbacks on peaked M={M}, got {fb}")

                        # Test mode=1 fused K-slab top-k_cand -> rescore -> top_k.
                        self.lib.head_screen_2b_cuda_launch_v2(
                            M, V, K, k_cand, top_k, 1, 1, ctypes.c_float(0.01), 3, 10,
                            dx.ptr, dwp.ptr, dws_arr.ptr, dts.ptr, dtm.ptr,
                            drs.ptr, drn.ptr, de2.ptr,
                            doid.ptr, doval.ptr, dfb.ptr, dws.ptr, ws_bytes, None,
                        )
                        self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                        got_ids = np.frombuffer(doid.copy_to_bytes(), dtype=np.int32).reshape(M, top_k)
                        got_vals = np.frombuffer(doval.copy_to_bytes(), dtype=np.float32).reshape(M, top_k)
                        if dist in ("skewed", "peaked"):
                            self.assertGreaterEqual(
                                float(np.mean(got_ids[:, 0] == ref_ids[:, 0])), 1.0,
                                f"v2 mode=1 top-1 mismatch M={M} dist={dist}",
                            )
                        self.assertTrue(np.all(np.diff(got_vals, axis=1) <= 1e-6))

    def test_challenger_sm121_build_parity_and_top256(self):
        out_so, _ = build_cuda_so(CHALLENGER_CU)
        rt = self.rt
        chall = ctypes.CDLL(str(out_so))
        vp = ctypes.c_void_p
        chall.head_screen_2b_challenger_workspace_bytes.restype = ctypes.c_size_t
        chall.head_screen_2b_challenger_workspace_bytes.argtypes = [ctypes.c_int] * 5
        chall.head_screen_2b_challenger_launch_ex.restype = ctypes.c_int
        chall.head_screen_2b_challenger_launch_ex.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int,
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.c_size_t, vp,
        ]
        cpu = load_cpu_lib()
        rng = np.random.default_rng(789)
        fp = ctypes.POINTER(ctypes.c_float)
        up = ctypes.POINTER(ctypes.c_uint8)
        ip = ctypes.POINTER(ctypes.c_int32)
        for M, V, K, k_res, s1k, c0_int, c1_int in (
            (1, 512, 256, 256, 384, 3, 10),
            (4, 512, 128, 256, 384, 3, 10),
            (5, 512, 128, 256, 384, 0, 10),
            (16, 512, 256, 256, 384, 0, 10),
        ):
            w = rng.normal(0.0, 0.05, (V, K)).astype(np.float32)
            enc = quantize_nvfp4_and_bitplanes(w, scale2=0.01, c0_int=c0_int, c1_int=c1_int)
            ws_bytes = chall.head_screen_2b_challenger_workspace_bytes(M, V, K, k_res, s1k)
            with (
                DeviceBuf(rt, enc["w_packed"].nbytes) as dwp,
                DeviceBuf(rt, enc["w_scales"].nbytes) as dws_arr,
                DeviceBuf(rt, enc["plane_sign"].nbytes) as dps,
                DeviceBuf(rt, enc["plane_mag"].nbytes) as dpm,
                DeviceBuf(rt, enc["row_scale"].nbytes) as drs,
                DeviceBuf(rt, enc["row_norm"].nbytes) as drn,
                DeviceBuf(rt, enc["row_err_2b"].nbytes) as de2,
                DeviceBuf(rt, enc["row_err_1b"].nbytes) as de1,
                DeviceBuf(rt, ws_bytes) as dws,
                DeviceBuf(rt, 4) as dfb,
            ):
                dwp.copy_from_bytes(enc["w_packed"].tobytes())
                dws_arr.copy_from_bytes(enc["w_scales"].tobytes())
                dps.copy_from_bytes(enc["plane_sign"].tobytes())
                dpm.copy_from_bytes(enc["plane_mag"].tobytes())
                drs.copy_from_bytes(enc["row_scale"].tobytes())
                drn.copy_from_bytes(enc["row_norm"].tobytes())
                de2.copy_from_bytes(enc["row_err_2b"].tobytes())
                de1.copy_from_bytes(enc["row_err_1b"].tobytes())

                # Invalid centroid range must return non-zero error status.
                with (
                    DeviceBuf(rt, M * K * 4) as dx_bad,
                    DeviceBuf(rt, M * k_res * 4) as doid_bad,
                    DeviceBuf(rt, M * k_res * 4) as doval_bad,
                ):
                    for bad_c0, bad_c1 in ((-1, 10), (3, 128), (12, 10)):
                        rc = chall.head_screen_2b_challenger_launch_ex(
                            M, V, K, k_res, 3, s1k, ctypes.c_float(0.01), bad_c0, bad_c1,
                            dx_bad.ptr, dwp.ptr, dws_arr.ptr, dps.ptr, dpm.ptr,
                            drs.ptr, drn.ptr, de2.ptr, de1.ptr,
                            doid_bad.ptr, doval_bad.ptr, dfb.ptr, dws.ptr, ws_bytes, None,
                        )
                        self.assertNotEqual(rc, 0, f"expected error for c0={bad_c0} c1={bad_c1}")

                for dist in ("flat", "skewed", "peaked"):
                    x = make_synthetic_x(rng, enc["w_deq"], M, dist)
                    ref_ids = np.zeros((M, k_res), dtype=np.int32)
                    ref_vals = np.zeros((M, k_res), dtype=np.float32)
                    cpu.head_screen_2b_run(
                        M, V, K, k_res, 0, s1k, ctypes.c_float(0.01), c0_int, c1_int,
                        x.ctypes.data_as(fp),
                        enc["w_packed"].ctypes.data_as(up),
                        enc["w_scales"].ctypes.data_as(up),
                        enc["plane_sign"].ctypes.data_as(up),
                        enc["plane_mag"].ctypes.data_as(up),
                        enc["row_scale"].ctypes.data_as(fp),
                        enc["row_norm"].ctypes.data_as(fp),
                        enc["row_err_2b"].ctypes.data_as(fp),
                        enc["row_err_1b"].ctypes.data_as(fp),
                        ref_ids.ctypes.data_as(ip),
                        ref_vals.ctypes.data_as(fp),
                    )
                    with (
                        DeviceBuf(rt, x.nbytes) as dx,
                        DeviceBuf(rt, M * k_res * 4) as doid,
                        DeviceBuf(rt, M * k_res * 4) as doval,
                    ):
                        dx.copy_from_bytes(x.tobytes())
                        for mode in (0, 1, 2, 3, 4, 5):
                            rc = chall.head_screen_2b_challenger_launch_ex(
                                M, V, K, k_res, mode, s1k, ctypes.c_float(0.01), c0_int, c1_int,
                                dx.ptr, dwp.ptr, dws_arr.ptr, dps.ptr, dpm.ptr,
                                drs.ptr, drn.ptr, de2.ptr, de1.ptr,
                                doid.ptr, doval.ptr, dfb.ptr, dws.ptr, ws_bytes, None,
                            )
                            self.assertEqual(rc, 0)
                            self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                            got_ids = np.frombuffer(doid.copy_to_bytes(), dtype=np.int32).reshape(M, k_res)
                            got_vals = np.frombuffer(doval.copy_to_bytes(), dtype=np.float32).reshape(M, k_res)
                            if mode == 5:
                                self.assertTrue(np.array_equal(got_ids[:, 0], ref_ids[:, 0]))
                                self.assertTrue(np.allclose(got_vals[:, 0], ref_vals[:, 0], atol=1e-4, rtol=1e-4))
                            elif mode in (1, 2):
                                self.assertTrue(np.all(np.diff(got_vals, axis=1) <= 1e-6))
                                if dist == "peaked":
                                    self.assertTrue(np.array_equal(got_ids[:, 0], ref_ids[:, 0]))
                            else:
                                self.assertLessEqual(
                                    float(np.max(np.abs(got_vals - ref_vals))),
                                    1e-5,
                                    f"chall val diff mode={mode} M={M} c0={c0_int} dist={dist}",
                                )
                                self.assertTrue(np.all(np.diff(got_vals, axis=1) <= 1e-6))
                                for row_i in range(M):
                                    got_set = set(got_ids[row_i].tolist())
                                    ref_set = set(ref_ids[row_i].tolist())
                                    self.assertEqual(
                                        len(got_set & ref_set),
                                        k_res,
                                        f"chall top-256 recall <1 mode={mode} M={M} c0={c0_int} dist={dist}",
                                    )
                                    ref_score = {
                                        int(ref_ids[row_i, j]): float(ref_vals[row_i, j])
                                        for j in range(k_res)
                                    }
                                    for j in range(k_res):
                                        if got_ids[row_i, j] != ref_ids[row_i, j]:
                                            delta = abs(ref_score[int(got_ids[row_i, j])] - float(ref_vals[row_i, j]))
                                            self.assertLessEqual(
                                                delta,
                                                1e-6,
                                                f"non-tie id mismatch mode={mode} M={M} r={row_i} c={j} delta={delta}",
                                            )

                        # Null-bound certified modes must fall back for all M rows with fb_count == M.
                        for null_mode in (3, 4, 5):
                            rc = chall.head_screen_2b_challenger_launch_ex(
                                M, V, K, k_res, null_mode, s1k, ctypes.c_float(0.01), c0_int, c1_int,
                                dx.ptr, dwp.ptr, dws_arr.ptr, dps.ptr, dpm.ptr,
                                drs.ptr, None, None, None,
                                doid.ptr, doval.ptr, dfb.ptr, dws.ptr, ws_bytes, None,
                            )
                            self.assertEqual(rc, 0)
                            self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                            fb_cnt = int(np.frombuffer(dfb.copy_to_bytes(), dtype=np.int32)[0])
                            self.assertEqual(fb_cnt, M, f"expected fb_cnt={M} for null bounds mode={null_mode}")
                            got_ids = np.frombuffer(doid.copy_to_bytes(), dtype=np.int32).reshape(M, k_res)
                            got_vals = np.frombuffer(doval.copy_to_bytes(), dtype=np.float32).reshape(M, k_res)
                            self.assertLessEqual(float(np.max(np.abs(got_vals - ref_vals))), 1e-5)
                            for row_i in range(M):
                                self.assertEqual(
                                    len(set(got_ids[row_i].tolist()) & set(ref_ids[row_i].tolist())),
                                    k_res,
                                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
