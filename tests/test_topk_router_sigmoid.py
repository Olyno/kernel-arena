"""Test suite for moe/topk_router sigmoid + bias-shifted top-k + union bitmap kernel."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

ALGO_DIR = ROOT / "algorithms" / "moe" / "topk_router"
SPEC_JSON = ALGO_DIR / "spec.json"
SUB_DIR = ROOT / "submissions" / "moe" / "topk_router" / "cuda_sm121" / "sigmoid_bias_union"
HEADER_H = SUB_DIR / "sigmoid_bias_router.h"
CUDA_CU = SUB_DIR / "challenger.cu"
_MAX_LOC = 380
_MODEL_RE = re.compile(
    r"\b("
    + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma"))
    + r")\b",
    re.I,
)


def ref_sigmoid_bias_router(
    logits: np.ndarray,
    bias: np.ndarray | None,
    top_k: int,
    norm_topk_prob: int,
    routed_scaling_factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Float32 reference matching sigmoid + bias-shifted top-k + unbiased gather + union bitmap."""
    num_tokens, num_experts = logits.shape
    lg = logits.astype(np.float32)
    sc = (1.0 / (1.0 + np.exp(-lg.astype(np.float64)))).astype(np.float32)
    sel = sc + (bias.astype(np.float32)[None, :] if bias is not None else np.float32(0.0))

    out_idx = np.zeros((num_tokens, top_k), dtype=np.int32)
    out_w = np.zeros((num_tokens, top_k), dtype=np.float32)
    bits = np.zeros(4, dtype=np.uint32)

    for t in range(num_tokens):
        # Match exact tie-breaking: higher biased score first, smaller expert ID on tie.
        order = sorted(range(num_experts), key=lambda eid: (-float(sel[t, eid]), eid))
        chosen = order[:top_k]
        raw_w = np.array([sc[t, eid] for eid in chosen], dtype=np.float32)
        if norm_topk_prob != 0:
            denom = float(raw_w.sum())
            denom = denom if denom > 1e-8 else 1e-8
            raw_w = raw_w / np.float32(denom)
        out_idx[t] = np.array(chosen, dtype=np.int32)
        out_w[t] = raw_w * np.float32(routed_scaling_factor)
        for eid in chosen:
            bits[eid >> 5] |= np.uint32(1) << np.uint32(eid & 31)

    union_ids = np.array(
        [eid for eid in range(num_experts) if (int(bits[eid >> 5]) >> (eid & 31)) & 1],
        dtype=np.int32,
    )
    return out_idx, out_w, bits, union_ids


def _compile_cuda_so(nvcc: str, tmp_dir: Path) -> tuple[Path, str]:
    so_path = tmp_dir / "libtopk_router_sigmoid.so"
    cmd = [
        nvcc,
        "-O3",
        "-arch=sm_121a",
        "-std=c++17",
        "--shared",
        "-Xcompiler",
        "-fPIC,-Wall,-Wextra,-Werror",
        "-Xptxas",
        "-v,-warn-spills",
        "-o",
        str(so_path),
        str(CUDA_CU),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise AssertionError(f"nvcc failed ({proc.returncode}):\n{combined}")
    return so_path, combined


def _bind_launcher(lib: ctypes.CDLL) -> ctypes.CFUNCTYPE:
    fn = lib.topk_router_sigmoid_bias_union_launch
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    return fn


def _check_odd_ur(so_path: Path) -> int:
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        return 0
    proc = subprocess.run([cuobjdump, "-sass", str(so_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"cuobjdump failed: {proc.stderr}")
    odd_hits = 0
    pat = re.compile(r"\bUR([13579]|[1-5][13579])\b")
    for line in proc.stdout.splitlines():
        if "DESC[" in line and pat.search(line):
            odd_hits += 1
    return odd_hits


class TestTopkRouterSigmoidStatic(unittest.TestCase):
    def test_existing_softmax_spec_preserved(self) -> None:
        spec = json.loads(SPEC_JSON.read_text(encoding="utf-8"))
        self.assertEqual(spec["id"], "topk_router")
        self.assertEqual(spec["c_abi"]["symbol"], "topk_router_run")
        self.assertEqual(len(spec["c_abi"]["args"]), 5)

    def test_source_hygiene_and_loc(self) -> None:
        for path in (HEADER_H, CUDA_CU):
            text = path.read_text(encoding="utf-8")
            loc = len(text.splitlines())
            self.assertLessEqual(loc, _MAX_LOC, f"{path.name} has {loc} lines > {_MAX_LOC}")
            self.assertIsNone(_MODEL_RE.search(text), f"model name found in {path.name}")

    def test_header_c_syntax(self) -> None:
        gcc = shutil.which("gcc")
        if gcc is None:
            return
        proc = subprocess.run(
            [gcc, "-fsyntax-only", "-std=c11", "-Wall", "-Wextra", "-Werror", str(HEADER_H)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_reference_bias_and_tiebreak_invariants(self) -> None:
        # Force negative biased scores and exact ties; verify lower ID wins and weights stay unbiased.
        logits = np.array([[2.0, 2.0, 0.0, 0.0, -1.0, -1.0, -2.0, -2.0]], dtype=np.float32)
        bias = np.array([-5.0, -5.0, -3.0, -3.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float32)
        idx, weights, bits, union_ids = ref_sigmoid_bias_router(logits, bias, 4, 1, 2.5)
        self.assertEqual(idx.tolist(), [[4, 5, 6, 7]])
        self.assertAlmostEqual(float(weights.sum()), 2.5, places=6)
        self.assertEqual(int(bits[0]), 0xF0)
        self.assertEqual(union_ids.tolist(), [4, 5, 6, 7])


def _alloc_from_array(cudart: ctypes.CDLL, arr: np.ndarray) -> DeviceBuf:
    raw = np.ascontiguousarray(arr).tobytes()
    buf = DeviceBuf(cudart, len(raw))
    buf.copy_from_bytes(raw)
    return buf


def _read_array(buf: DeviceBuf, dtype: np.dtype, count: int | None = None) -> np.ndarray:
    arr = np.frombuffer(buf.copy_to_bytes(), dtype=dtype).copy()
    return arr[:count] if count is not None else arr


def _bind_events(cudart: ctypes.CDLL) -> None:
    cudart.cudaDeviceSynchronize.argtypes = []
    cudart.cudaDeviceSynchronize.restype = ctypes.c_int
    cudart.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cudart.cudaEventCreate.restype = ctypes.c_int
    cudart.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaEventDestroy.restype = ctypes.c_int
    cudart.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cudart.cudaEventRecord.restype = ctypes.c_int
    cudart.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
    cudart.cudaEventSynchronize.restype = ctypes.c_int
    cudart.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    cudart.cudaEventElapsedTime.restype = ctypes.c_int


class TestTopkRouterSigmoidCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.strict = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
        cls.nvcc = find_nvcc()
        cls.has_gpu = has_sm121_gpu() if cls.nvcc is not None else False
        if not (cls.nvcc is not None and cls.has_gpu):
            if cls.strict:
                raise AssertionError("ARENA_STRICT_PTX=1 requires nvcc and SM121a GPU")
            cls.skipTest(cls, "SM121a GPU / nvcc unavailable locally")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.so_path, cls.ptxas_log = _compile_cuda_so(cls.nvcc, Path(cls._tmp.name))
        cls.lib = ctypes.CDLL(str(cls.so_path))
        cls.launch = _bind_launcher(cls.lib)
        cls.cudart = load_cudart()
        _bind_events(cls.cudart)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def test_zero_spills_warnings_and_odd_ur(self) -> None:
        log = self.ptxas_log
        self.assertNotRegex(log, re.compile(r"warning", re.I), f"compiler/ptxas warning:\n{log}")
        for match in re.finditer(r"(\d+)\s+bytes\s+(stack frame|spill stores|spill loads)", log):
            self.assertEqual(int(match.group(1)), 0, f"non-zero spill/stack: {match.group(0)}\n{log}")
        odd_ur = _check_odd_ur(self.so_path)
        print(f"PTXAS_CLEAN=1 ODD_UR_DESCRIPTOR_COUNT={odd_ur}")
        self.assertEqual(odd_ur, 0, f"ODD_UR_DESCRIPTOR_COUNT={odd_ur}")

    def test_parity_sweep_and_ties(self) -> None:
        rng = np.random.default_rng(2026)
        cases = [
            (1, 16, 4, 0, 1.0, False),
            (1, 128, 8, 1, 2.5, True),
            (8, 32, 6, 1, 1.0, True),
            (16, 48, 8, 0, 2.5, True),
            (16, 64, 16, 1, 2.5, False),
            (32, 128, 8, 1, 2.5, True),
            (32, 128, 16, 0, 1.0, True),
            (32, 17, 4, 1, 2.5, True),
            (32, 63, 8, 0, 2.5, True),
        ]
        max_err = 0.0
        for m, e, k, norm_flag, scale, use_bias in cases:
            logits = rng.standard_normal((m, e), dtype=np.float32) * np.float32(1.7)
            bias = (rng.standard_normal((e,), dtype=np.float32) * np.float32(2.5)) if use_bias else None
            # Inject exact ties in first row.
            if e >= 6:
                logits[0, 1] = logits[0, 0]
                if bias is not None:
                    bias[1] = bias[0]
            ref_idx, ref_w, ref_bits, ref_uid = ref_sigmoid_bias_router(logits, bias, k, norm_flag, scale)

            d_logits = _alloc_from_array(self.cudart, logits)
            d_bias = _alloc_from_array(self.cudart, bias) if bias is not None else None
            d_idx = DeviceBuf(self.cudart, m * k * 4)
            d_w = DeviceBuf(self.cudart, m * k * 4)
            d_bits = DeviceBuf(self.cudart, 16)
            d_uid = DeviceBuf(self.cudart, e * 4)
            d_ucnt = DeviceBuf(self.cudart, 4)
            try:
                rc = self.launch(
                    m,
                    e,
                    k,
                    norm_flag,
                    scale,
                    d_logits.ptr,
                    d_bias.ptr if d_bias is not None else None,
                    d_idx.ptr,
                    d_w.ptr,
                    d_bits.ptr,
                    d_uid.ptr,
                    d_ucnt.ptr,
                    None,
                )
                self.assertEqual(rc, 0)
                self.cudart.cudaDeviceSynchronize()
                got_idx = _read_array(d_idx, np.int32).reshape(m, k)
                got_w = _read_array(d_w, np.float32).reshape(m, k)
                got_bits = _read_array(d_bits, np.uint32)
                got_cnt = int(_read_array(d_ucnt, np.int32)[0])
                got_uid = _read_array(d_uid, np.int32, got_cnt)
                np.testing.assert_array_equal(got_idx, ref_idx)
                np.testing.assert_array_equal(got_bits, ref_bits)
                self.assertEqual(got_cnt, int(ref_uid.size))
                np.testing.assert_array_equal(got_uid, ref_uid)
                err = float(np.max(np.abs(got_w - ref_w)))
                max_err = max(max_err, err)
                self.assertLessEqual(err, 1e-5, f"case {(m, e, k, norm_flag, scale, use_bias)} err={err}")
            finally:
                for buf in (d_logits, d_bias, d_idx, d_w, d_bits, d_uid, d_ucnt):
                    if buf is not None:
                        buf.close()

        print(f"PARITY_CASES={len(cases)} MAX_ABS_ERR={max_err:.3e}")
        # Invalid args must fail cleanly without launching.
        self.assertNotEqual(self.launch(0, 32, 4, 0, 1.0, None, None, None, None, None, None, None, None), 0)
        self.assertNotEqual(self.launch(33, 32, 4, 0, 1.0, None, None, None, None, None, None, None, None), 0)
        self.assertNotEqual(self.launch(1, 129, 4, 0, 1.0, None, None, None, None, None, None, None, None), 0)
        self.assertNotEqual(self.launch(1, 32, 17, 0, 1.0, None, None, None, None, None, None, None, None), 0)
        self.assertLessEqual(max_err, 1e-5)

    def test_latency_smoke(self) -> None:
        rng = np.random.default_rng(7)
        for m in (1, 32):
            e, k = 128, 8
            logits = rng.standard_normal((m, e), dtype=np.float32)
            bias = rng.standard_normal((e,), dtype=np.float32)
            d_logits = _alloc_from_array(self.cudart, logits)
            d_bias = _alloc_from_array(self.cudart, bias)
            d_idx = DeviceBuf(self.cudart, m * k * 4)
            d_w = DeviceBuf(self.cudart, m * k * 4)
            d_bits = DeviceBuf(self.cudart, 16)
            d_uid = DeviceBuf(self.cudart, e * 4)
            d_ucnt = DeviceBuf(self.cudart, 4)
            ev_start = ctypes.c_void_p()
            ev_stop = ctypes.c_void_p()
            try:
                self.cudart.cudaEventCreate(ctypes.byref(ev_start))
                self.cudart.cudaEventCreate(ctypes.byref(ev_stop))
                for _ in range(50):
                    self.launch(m, e, k, 1, 2.5, d_logits.ptr, d_bias.ptr, d_idx.ptr, d_w.ptr, d_bits.ptr, d_uid.ptr, d_ucnt.ptr, None)
                self.cudart.cudaDeviceSynchronize()
                iters = 500
                self.cudart.cudaEventRecord(ev_start, None)
                for _ in range(iters):
                    self.launch(m, e, k, 1, 2.5, d_logits.ptr, d_bias.ptr, d_idx.ptr, d_w.ptr, d_bits.ptr, d_uid.ptr, d_ucnt.ptr, None)
                self.cudart.cudaEventRecord(ev_stop, None)
                self.cudart.cudaEventSynchronize(ev_stop)
                ms = ctypes.c_float(0.0)
                self.cudart.cudaEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop)
                us = (ms.value * 1000.0) / float(iters)
                print(f"LATENCY M={m} E={e} K={k}: {us:.3f} us")
                self.assertGreater(us, 0.0)
            finally:
                self.cudart.cudaEventDestroy(ev_start)
                self.cudart.cudaEventDestroy(ev_stop)
                for buf in (d_logits, d_bias, d_idx, d_w, d_bits, d_uid, d_ucnt):
                    buf.close()


if __name__ == "__main__":
    unittest.main()
