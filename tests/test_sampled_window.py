"""Test suite for spec/sampled_window (calibrated T>0 cutoff, SHARPEN=0.85, per-width 2..8 verify)."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

SUB_DIR = ROOT / "submissions" / "spec" / "sampled_window" / "cuda_sm121" / "sampled_window_verify"
HEADER_H = SUB_DIR / "sampled_window_verify.h"
OPS_CUH = SUB_DIR / "sampled_window_ops.cuh"
CUDA_CU = SUB_DIR / "challenger.cu"
_MAX_LOC = 380
_AHEAD = 0.8
_SHARPEN = 0.85
_PRIOR_W = 6.0
_PRIOR_EXP = 1.4
_NUM_BINS = 10
_MODEL_RE = re.compile(
    r"\b("
    + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma"))
    + r")\b",
    re.I,
)
_DEFAULT_REL = (1.00, 1.00, 1.04, 1.08, 1.12, 1.16, 1.20, 1.24, 1.28)


def _softmax(logits: np.ndarray, temp: float) -> np.ndarray:
    x = logits.astype(np.float64)
    if temp > 0.0:
        x = x / temp
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def ref_sharpen_nucleus(logits: np.ndarray, temp: float, top_p: float) -> np.ndarray:
    probs = _softmax(logits, temp * _SHARPEN if temp > 0.0 else 1.0)
    order = np.argsort(-probs, kind="stable")
    out = np.zeros_like(probs, dtype=np.float64)
    cum = 0.0
    p_lim = top_p if 0.0 < top_p < 1.0 else 1.0
    for r, idx in enumerate(order):
        if r > 0 and cum >= p_lim:
            break
        out[idx] = probs[idx]
        cum += probs[idx]
    s = float(np.sum(out))
    return (out / s if s > 0.0 else out).astype(np.float32)


def ref_sampled_window_cut(
    draft_logits: np.ndarray,
    temp: float,
    top_p: float,
    hits: np.ndarray,
    seen: np.ndarray,
    cost_table: np.ndarray,
) -> tuple[int, np.ndarray]:
    steps, topk = draft_logits.shape
    out = np.zeros((steps, topk), dtype=np.float32)
    surv = 1.0
    exp_acc = 1.0
    keep_len = 0
    for s in range(steps):
        p1 = _softmax(draft_logits[s], 1.0)
        conf = float(np.max(p1))
        b = min(max(int(min(max(conf, 0.0), 0.999999) * _NUM_BINS), 0), _NUM_BINS - 1)
        hit = (float(hits[b]) + _PRIOR_W * (max(conf, 0.0) ** _PRIOR_EXP)) / (float(seen[b]) + _PRIOR_W)
        ps = surv
        pe = exp_acc
        best_rate = 0.0
        for m in range(s, steps):
            ps *= hit if m == s else _AHEAD
            pe += ps
            best_rate = max(best_rate, pe / max(float(cost_table[m + 1]), 1e-6))
        if best_rate <= exp_acc / max(float(cost_table[s]), 1e-6):
            break
        surv *= hit
        exp_acc += surv
        keep_len = s + 1
        out[s] = ref_sharpen_nucleus(draft_logits[s], temp, top_p)
    return keep_len, out


def _distribution_chi2_z(peek: bool, trials: int) -> tuple[float, int]:
    """Verify causal SampledWindow + SHARPEN=0.85 preserves exact target distribution."""
    rng = np.random.default_rng(1)
    vocab = 12
    noise = np.random.default_rng(7)
    target_logits = np.array(
        [(9.0 if k % 2 == 0 else 1.2) * noise.random(vocab) for k in range(vocab)],
        dtype=np.float64,
    )
    draft_logits = target_logits + 0.8 * (noise.random((vocab, vocab)) - 0.5)
    temp, top_p = 0.7, 0.95

    def target_dist(prev: int) -> np.ndarray:
        p = _softmax(target_logits[prev], temp)
        kept, cum = np.zeros_like(p), 0.0
        for r, idx in enumerate(np.argsort(-p)):
            if r > 0 and cum >= top_p: break
            kept[idx] = p[idx]
            cum += p[idx]
        return kept / np.sum(kept)

    t_dists = [target_dist(k) for k in range(vocab)]
    hits, seen = np.zeros(_NUM_BINS), np.zeros(_NUM_BINS)
    costs = np.array([0.007 + 0.001 * i for i in range(9)], dtype=np.float64)
    counts: dict[tuple[int, int], int] = {}
    lengths: set[int] = set()
    for _ in range(trials):
        out = [3]
        while len(out) < 3:
            prev, props, confs, surv, exp_acc = out[-1], [], [], 1.0, 1.0
            for s in range(7):
                row_l = draft_logits[prev] if s == 0 else draft_logits[props[-1][0]]
                conf = float(np.max(_softmax(row_l, 1.0)))
                b = min(max(int(min(max(conf, 0.0), 0.999999) * _NUM_BINS), 0), _NUM_BINS - 1)
                hit = (hits[b] + _PRIOR_W * (conf ** _PRIOR_EXP)) / (seen[b] + _PRIOR_W)
                ps, pe, best_r = surv, exp_acc, 0.0
                for m in range(s, 7):
                    ps *= hit if m == s else _AHEAD
                    pe += ps
                    best_r = max(best_r, pe / costs[m + 1])
                if best_r <= exp_acc / costs[s]: break
                q = ref_sharpen_nucleus(row_l, temp, top_p).astype(np.float64)
                q /= float(np.sum(q))
                tok = int(rng.choice(vocab, p=q))
                if peek and tok % 2 == 1: break
                surv *= hit
                exp_acc += surv
                props.append((tok, q))
                confs.append(b)
            lengths.add(len(props))
            good, emitted = 0, -1
            for tok, q in props:
                p = t_dists[prev]
                if rng.random() < (min(1.0, p[tok] / q[tok]) if q[tok] > 0.0 else 0.0):
                    good, prev = good + 1, tok
                else:
                    res = np.maximum(p - q, 0.0)
                    emitted = int(rng.choice(vocab, p=res / float(np.sum(res)) if np.sum(res) > 0.0 else p))
                    break
            if emitted < 0: emitted = int(rng.choice(vocab, p=t_dists[prev]))
            for k in range(min(good + 1, len(confs))):
                seen[confs[k]] += 1.0
                if k < good: hits[confs[k]] += 1.0
            out.extend([tok for tok, _ in props[:good]] + [emitted])
        counts[(out[1], out[2])] = counts.get((out[1], out[2]), 0) + 1

    chi = dof = other_obs = other_exp = 0.0
    for a in range(vocab):
        pa = t_dists[3][a]
        for b in range(vocab):
            exp_c = trials * pa * t_dists[a][b]
            if exp_c <= 0.0: continue
            obs_c = float(counts.get((a, b), 0))
            if exp_c >= 10.0:
                chi += (obs_c - exp_c) ** 2 / exp_c
                dof += 1
            else:
                other_obs += obs_c
                other_exp += exp_c
    if other_exp > 0.0: chi += (other_obs - other_exp) ** 2 / other_exp
    return (chi - dof) / math.sqrt(max(2.0 * dof, 1.0)), len(lengths)


def _alloc_from_array(cudart: ctypes.CDLL, arr: np.ndarray) -> DeviceBuf:
    raw = np.ascontiguousarray(arr).tobytes()
    buf = DeviceBuf(cudart, len(raw))
    buf.copy_from_bytes(raw)
    return buf


def _read_array(buf: DeviceBuf, dtype: np.dtype) -> np.ndarray:
    return np.frombuffer(buf.copy_to_bytes(), dtype=dtype).copy()


def _bind_events(cudart: ctypes.CDLL) -> None:
    for name, args in (
        ("cudaDeviceSynchronize", []),
        ("cudaEventCreate", [ctypes.POINTER(ctypes.c_void_p)]),
        ("cudaEventDestroy", [ctypes.c_void_p]),
        ("cudaEventRecord", [ctypes.c_void_p, ctypes.c_void_p]),
        ("cudaEventSynchronize", [ctypes.c_void_p]),
        ("cudaEventElapsedTime", [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]),
    ):
        fn = getattr(cudart, name)
        fn.argtypes, fn.restype = args, ctypes.c_int


def _compile_so(nvcc: str, out_dir: Path) -> tuple[Path, str]:
    so = out_dir / "libsampled_window_verify.so"
    cmd = [nvcc, "-O3", "-arch=sm_121a", "-std=c++17", "--shared",
           "-Xcompiler", "-fPIC,-Wall,-Wextra,-Werror", "-Xptxas", "-v,-warn-spills", "-o", str(so), str(CUDA_CU)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0: raise AssertionError(f"nvcc failed:\n{log}")
    return so, log


def _check_odd_ur(so: Path) -> int:
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        return 0
    proc = subprocess.run([cuobjdump, "-sass", str(so)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(proc.stderr)
    pat = re.compile(r"\bUR([13579]|[1-5][13579])\b")
    return sum(1 for ln in proc.stdout.splitlines() if "DESC[" in ln and pat.search(ln))


class TestSampledWindowStatic(unittest.TestCase):
    def test_loc_hygiene_and_c_header(self) -> None:
        for path in (HEADER_H, OPS_CUH, CUDA_CU):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), _MAX_LOC, f"{path.name} > {_MAX_LOC} LoC")
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        gcc = shutil.which("gcc")
        if gcc is not None:
            proc = subprocess.run(
                [gcc, "-fsyntax-only", "-std=c11", "-Wall", "-Wextra", "-Werror", str(HEADER_H)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_causal_losslessness_and_peek_detection(self) -> None:
        z_causal, n_len = _distribution_chi2_z(peek=False, trials=60_000)
        z_peek, _ = _distribution_chi2_z(peek=True, trials=25_000)
        print(f"LOSS_CHECK causal_z={z_causal:.2f} lengths={n_len} peek_z={z_peek:.2f}")
        self.assertGreaterEqual(n_len, 2)
        self.assertLess(abs(z_causal), 4.0)
        self.assertGreater(z_peek, 8.0)


class TestSampledWindowCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.strict = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
        cls.nvcc = find_nvcc()
        if not (cls.nvcc is not None and has_sm121_gpu()):
            if cls.strict:
                raise AssertionError("ARENA_STRICT_PTX=1 requires nvcc and SM121a GPU")
            cls.skipTest(cls, "SM121a GPU / nvcc unavailable locally")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.so, cls.ptxas_log = _compile_so(cls.nvcc, Path(cls._tmp.name))
        cls.lib = ctypes.CDLL(str(cls.so))
        cls.cudart = load_cudart()
        _bind_events(cls.cudart)

        cls.cut_fn = cls.lib.sw_sampled_window_cut_launch
        cls.cut_fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float] + [ctypes.c_void_p] * 7
        cls.cut_fn.restype = ctypes.c_int
        cls.spec_fn = cls.lib.sw_verify_matvec_specialized_launch
        cls.spec_fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 4
        cls.spec_fn.restype = ctypes.c_int
        cls.gen_fn = cls.lib.sw_verify_matvec_generic_launch
        cls.gen_fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
        cls.gen_fn.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def test_zero_spills_warnings_and_odd_ur(self) -> None:
        self.assertNotRegex(self.ptxas_log, re.compile(r"warning", re.I), self.ptxas_log)
        for m in re.finditer(r"(\d+)\s+bytes\s+(stack frame|spill stores|spill loads)", self.ptxas_log):
            self.assertEqual(int(m.group(1)), 0, m.group(0))
        odd = _check_odd_ur(self.so)
        print(f"PTXAS_CLEAN=1 ODD_UR_DESCRIPTOR_COUNT={odd}")
        self.assertEqual(odd, 0)

    def test_gpu_cutoff_and_sharpen_parity(self) -> None:
        rng = np.random.default_rng(123)
        logits = rng.standard_normal((7, 16), dtype=np.float32) * np.float32(1.8)
        hits = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
        seen = np.array([10, 10, 10, 10, 10, 10, 10, 10, 10, 10], dtype=np.float32)
        costs = np.array(_DEFAULT_REL, dtype=np.float32)
        ref_k, ref_p = ref_sampled_window_cut(logits, 0.7, 0.95, hits, seen, costs)

        d_lg = _alloc_from_array(self.cudart, logits)
        d_h = _alloc_from_array(self.cudart, hits)
        d_s = _alloc_from_array(self.cudart, seen)
        d_c = _alloc_from_array(self.cudart, costs)
        d_k = DeviceBuf(self.cudart, 4)
        d_p = DeviceBuf(self.cudart, logits.nbytes)
        try:
            rc = self.cut_fn(7, 16, 0.7, 0.95, d_lg.ptr, d_h.ptr, d_s.ptr, d_c.ptr, d_k.ptr, d_p.ptr, None)
            self.assertEqual(rc, 0)
            self.cudart.cudaDeviceSynchronize()
            got_k = int(_read_array(d_k, np.int32)[0])
            got_p = _read_array(d_p, np.float32).reshape(7, 16)
            err = float(np.max(np.abs(got_p - ref_p)))
            print(f"CUTOFF_PARITY keep_len={got_k}/{ref_k} max_abs_err={err:.3e}")
            self.assertEqual(got_k, ref_k)
            self.assertLessEqual(err, 1e-5)
        finally:
            for b in (d_lg, d_h, d_s, d_c, d_k, d_p):
                b.close()

    def test_verify_width_2_to_8_parity_and_bench(self) -> None:
        rng = np.random.default_rng(99)
        max_err = 0.0
        for rows, cols in ((255, 2048), (257, 8192), (256, 8192), (1024, 2048)):
            is_bench = rows in (256, 1024)
            w_mat = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.1)
            d_w = _alloc_from_array(self.cudart, w_mat)
            ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
            self.cudart.cudaEventCreate(ctypes.byref(ev0))
            self.cudart.cudaEventCreate(ctypes.byref(ev1))
            try:
                for width in (range(2, 9) if is_bench else (2, 5, 8)):
                    x_mat = rng.standard_normal((width, cols), dtype=np.float32) * np.float32(0.2)
                    ref = x_mat @ w_mat.T
                    d_x = _alloc_from_array(self.cudart, x_mat)
                    d_out = DeviceBuf(self.cudart, width * rows * 4)
                    try:
                        for split in (1, 2, 4):
                            self.assertEqual(self.spec_fn(width, split, rows, cols, d_x.ptr, d_w.ptr, d_out.ptr, None), 0)
                            self.cudart.cudaDeviceSynchronize()
                            got = _read_array(d_out, np.float32).reshape(width, rows)
                            err = float(np.max(np.abs(got - ref)))
                            max_err = max(max_err, err)
                            self.assertLessEqual(err, 1e-4, f"rows={rows} cols={cols} w={width} s={split} err={err}")
                        if not is_bench: continue
                        def _time(fn, is_spec: bool) -> float:
                            for _ in range(15):
                                if is_spec:
                                    fn(width, 0, rows, cols, d_x.ptr, d_w.ptr, d_out.ptr, None)
                                else:
                                    fn(width, rows, cols, d_x.ptr, d_w.ptr, d_out.ptr, None)
                            self.cudart.cudaDeviceSynchronize()
                            iters = 80
                            self.cudart.cudaEventRecord(ev0, None)
                            for _ in range(iters):
                                if is_spec:
                                    fn(width, 0, rows, cols, d_x.ptr, d_w.ptr, d_out.ptr, None)
                                else:
                                    fn(width, rows, cols, d_x.ptr, d_w.ptr, d_out.ptr, None)
                            self.cudart.cudaEventRecord(ev1, None)
                            self.cudart.cudaEventSynchronize(ev1)
                            ms = ctypes.c_float(0.0)
                            self.cudart.cudaEventElapsedTime(ctypes.byref(ms), ev0, ev1)
                            return (ms.value * 1000.0) / float(iters)

                        t_spec = _time(self.spec_fn, True)
                        t_gen = _time(self.gen_fn, False)
                        print(f"BENCH {rows}x{cols} W={width}: spec={t_spec:.2f}us gen={t_gen:.2f}us speedup={t_gen/t_spec:.2f}x")
                    finally:
                        d_x.close()
                        d_out.close()
            finally:
                self.cudart.cudaEventDestroy(ev0)
                self.cudart.cudaEventDestroy(ev1)
                d_w.close()
        print(f"VERIFY_MAX_ABS_ERR={max_err:.3e}")


if __name__ == "__main__":
    unittest.main()
