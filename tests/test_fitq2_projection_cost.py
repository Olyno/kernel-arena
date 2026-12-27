"""SM121a projection-cost parity, hygiene, and rotating-buffer benchmark for FITQ 2.0 (fq3)."""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
SUB_DIR = (
    ARENA_ROOT
    / "submissions"
    / "gemm"
    / "fitq_trellis_gemm"
    / "cuda_sm121"
    / "fitq2_m32_bw"
)
HDR_PATH = SUB_DIR / "fitq2_m32_bw.h"
SW_CUH_PATH = SUB_DIR / "fitq2_m32_swiglu.cuh"
TC_CUH_PATH = SUB_DIR / "fitq2_m32_tc.cuh"
CU_PATH = SUB_DIR / "challenger.cu"

_UNIT_FQ3 = 0.14904826879501343
_ROOF_GBS = 273.0
_FORBIDDEN_RE = re.compile(
    r"\b("
    + "|".join(
        (
            "gem" + "ma",
            "qw" + "en",
            "deep" + "seek",
            "mis" + "tral",
            "lla" + "ma",
            "glim" + "mer",
            "clau" + "de",
            "dfl" + "ash",
            "m" + "si",
            "gx" + "10",
            r"ARENA_" + r"[A-Z0-9_]+01",
            r"SP-" + r"[0-9]+",
        )
    )
    + r")\b",
    re.IGNORECASE,
)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm((got - ref).ravel()) / (float(np.linalg.norm(ref.ravel())) + 1e-12))


def _load_libcudart() -> ctypes.CDLL:
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("libcudart not found")
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.cudaMemset.restype = ctypes.c_int
    lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.cudaMemcpy.restype = ctypes.c_int
    lib.cudaDeviceSynchronize.argtypes = []
    lib.cudaDeviceSynchronize.restype = ctypes.c_int
    return lib


def _dalloc(rt: ctypes.CDLL, nbytes: int) -> ctypes.c_void_p:
    p = ctypes.c_void_p()
    assert rt.cudaMalloc(ctypes.byref(p), nbytes) == 0, f"cudaMalloc({nbytes}) failed"
    return p


def _to_dev(rt: ctypes.CDLL, arr: np.ndarray) -> ctypes.c_void_p:
    p = _dalloc(rt, arr.nbytes)
    assert rt.cudaMemcpy(p, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, 1) == 0
    return p


def _from_dev(rt: ctypes.CDLL, p: ctypes.c_void_p, shape: tuple[int, ...], dtype) -> np.ndarray:
    out = np.empty(shape, dtype=dtype)
    assert rt.cudaMemcpy(out.ctypes.data_as(ctypes.c_void_p), p, out.nbytes, 2) == 0
    return out


def _check_hygiene() -> None:
    for path in (HDR_PATH, SW_CUH_PATH, TC_CUH_PATH, CU_PATH, Path(__file__).resolve()):
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 385, f"{path.name} exceeds 385 LoC: {len(text.splitlines())}"
        assert _FORBIDDEN_RE.search(text) is None, f"forbidden token in {path.name}"


def _bind_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.fitq2_m32_select_proj_cfg.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.fitq2_m32_select_proj_cfg.restype = ctypes.c_int
    lib.fitq2_m32_tc_baseline_launch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fitq2_m32_tc_opt_launch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fitq2_m32_tc_accum_opt_launch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fitq2_m32_tc_proj_opt_launch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fitq2_m32_bench_rotating_us.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
    ]
    return lib


def _verify_selector(lib: ctypes.CDLL) -> None:
    cases = (
        (16, 6656, 19968, (1, 4, 2)),
        (32, 6656, 19968, (2, 4, 12)),
        (32, 7168, 18432, (2, 4, 12)),
        (32, 4096, 6656, (2, 4, 3)),
        (32, 6656, 4096, (2, 4, 6)),
        (32, 256, 6656, (2, 4, 12)),
        (256, 4096, 6656, (4, 8, 1)),
        (256, 6656, 4096, (4, 4, 1)),
        (256, 6656, 19968, (4, 4, 1)),
    )
    print("=== SELECTOR CHECKS (sm_count=48) ===")
    for m, n, k, exp in cases:
        raw = lib.fitq2_m32_select_proj_cfg(m, n, k, 48)
        got = ((raw >> 16) & 0xFF, (raw >> 8) & 0xFF, raw & 0xFF)
        print(f"  M={m:3d} N={n:5d} K={k:5d} -> {got} (exp {exp})")
        assert got == exp, f"selector mismatch for {(m, n, k)}: {got} != {exp}"


def _verify_parity(rt: ctypes.CDLL, lib: ctypes.CDLL) -> None:
    rng = np.random.default_rng(7703)
    print("\n=== PARITY CHECKS (M=1/16/32/48/64/128/256, ragged N=208, residual red.add accum) ===")
    shapes = (
        (1, 208, 384, 1),
        (16, 256, 1024, 4),
        (32, 256, 1024, 4),
        (32, 512, 19968, 4),
        (48, 208, 384, 1),
        (64, 512, 1024, 1),
        (128, 512, 1024, 1),
        (256, 512, 512, 1),
    )
    for m, n, k, sk_b in shapes:
        w_len = (k // 16) * (n // 16) * 24
        w = rng.integers(0, 0x7FFFFFFF, size=(w_len,), dtype=np.uint32)
        sr = rng.uniform(0.02, 0.25, size=(n,)).astype(np.float32)
        xh = rng.uniform(-0.5, 0.5, size=(m, k)).astype(np.float16)
        sx = xh.astype(np.float32).sum(axis=1)
        bias = rng.uniform(-0.2, 0.2, size=(m, n)).astype(np.float32)
        dw, dsr, dxh, dsx = _to_dev(rt, w), _to_dev(rt, sr), _to_dev(rt, xh), _to_dev(rt, sx)
        dp = _dalloc(rt, 12 * m * n * 4)
        ob = _dalloc(rt, m * n * 4)
        oo = _dalloc(rt, m * n * 4)
        oa = _to_dev(rt, bias)
        assert lib.fitq2_m32_tc_baseline_launch(m, n, k, _UNIT_FQ3, sk_b, dw, dsr, dxh, dsx, dp, ob, None) == 0
        assert lib.fitq2_m32_tc_proj_opt_launch(m, n, k, _UNIT_FQ3, 0, dw, dsr, dxh, dsx, dp, oo, None) == 0
        assert lib.fitq2_m32_tc_proj_opt_launch(m, n, k, _UNIT_FQ3, 1, dw, dsr, dxh, dsx, dp, oa, None) == 0
        rt.cudaDeviceSynchronize()
        rb = _from_dev(rt, ob, (m, n), np.float32)
        ro = _from_dev(rt, oo, (m, n), np.float32)
        ra = _from_dev(rt, oa, (m, n), np.float32)
        r_o = _rel_l2(ro, rb)
        r_a = _rel_l2(ra - bias, rb)
        assert np.isfinite(ro).all() and np.isfinite(ra).all()
        print(f"  M={m:3d} N={n:3d} K={k:5d}: proj_rel_l2={r_o:.3e} accum_rel_l2={r_a:.3e}")
        assert r_o < 2e-3 and r_a < 2e-3, f"parity fail {m}x{n}x{k}: {r_o}, {r_a}"
        for p in (dw, dsr, dxh, dsx, dp, ob, oo, oa):
            rt.cudaFree(p)


def _run_benchmark(rt: ctypes.CDLL, lib: ctypes.CDLL) -> None:
    max_m, max_n, max_k = 256, 7168, 19968
    n_bufs = 4
    w_words = (max_n // 16) * (max_k // 16) * 24
    bufs = [_dalloc(rt, w_words * 4) for _ in range(n_bufs)]
    for i, b in enumerate(bufs):
        rt.cudaMemset(b, 0x33 + i, w_words * 4)
    ptr_arr = (ctypes.c_void_p * n_bufs)(*bufs)
    u_off = ctypes.c_uint32(0)
    dsr = _dalloc(rt, max_n * 4)
    dxh = _dalloc(rt, max_m * max_k * 2)
    dsx = _dalloc(rt, max_m * 4)
    dx32 = _dalloc(rt, max_m * max_n * 4)
    dp = _dalloc(rt, 12 * max_m * max_n * 4)
    do = _dalloc(rt, max_m * max_n * 4)
    dcnt = _dalloc(rt, max_m * 4)
    for p, nb in ((dsr, max_n * 4), (dxh, max_m * max_k * 2), (dsx, max_m * 4), (dcnt, max_m * 4)):
        rt.cudaMemset(p, 0, nb)

    def _t(kind: int, m: int, n: int, k: int, sk: int, atom: int, iters: int = 24) -> float:
        out_us = ctypes.c_float(0.0)
        rc = lib.fitq2_m32_bench_rotating_us(
            kind, m, n, k, sk, atom, 0, n_bufs, ptr_arr, ctypes.byref(u_off),
            dsr, dxh, dxh, dsx, dx32, dp, dcnt, do, 4, iters, ctypes.byref(out_us), None,
        )
        assert rc == 0
        return float(out_us.value)

    print("\n=== HEAD-TO-HEAD ROTATING-BUFFER BENCH (base vs new proj_opt vs red.add accum) ===")
    print("shape           M  mult | base_us   GB/s | atm_us   GB/s  %roof | acc_us   GB/s  %roof | spd_atm spd_acc")
    m32_shapes = (
        ("down", 6656, 19968, 4, 52.0),
        ("down_b", 7168, 18432, 4, 0.0),
        ("proj_q", 4096, 6656, 2, 104.0),
        ("proj_o", 6656, 4096, 2, 52.0),
        ("proj_kv256", 256, 6656, 4, 104.0),
        ("proj_kv512", 512, 6656, 4, 0.0),
    )
    tot_b = tot_atm = tot_acc = 0.0
    for name, n, k, sk_b, mult in m32_shapes:
        wb = float((n // 16) * (k // 16) * 96)
        ub = _t(2, 32, n, k, sk_b, 0)
        ua = _t(6, 32, n, k, 1, 0)
        ur = _t(6, 32, n, k, 1, 1)
        if mult > 0.0:
            tot_b += mult * ub
            tot_atm += mult * ua
            tot_acc += mult * ur
        print(
            f"{name:11s}  32  {mult:4.0f} | {ub:7.2f} {wb/(ub*1e3):6.1f} | "
            f"{ua:6.2f} {wb/(ua*1e3):6.1f} {wb/(ua*1e3)/_ROOF_GBS*100:5.1f}% | "
            f"{ur:6.2f} {wb/(ur*1e3):6.1f} {wb/(ur*1e3)/_ROOF_GBS*100:5.1f}% | "
            f"{ub/ua:6.3f}x {ub/ur:6.3f}x"
        )
    print(f"WEIGHTED 52L (down+q+k+v+o): base={tot_b/1e3:.2f}ms  atm={tot_atm/1e3:.2f}ms (saved {(tot_b-tot_atm)/1e3:.2f}ms/r)  accum={tot_acc/1e3:.2f}ms (saved {(tot_b-tot_acc)/1e3:.2f}ms/r)")

    print("\n=== PREFILL M=256 (BM=4 auto BN=4/8 H1 vs BM=2 baseline) ===")
    for name, n, k in (("down", 6656, 19968), ("proj_q", 4096, 6656), ("proj_o", 6656, 4096)):
        wb = float((n // 16) * (k // 16) * 96)
        ub = _t(2, 256, n, k, 1, 0, iters=12)
        ua = _t(6, 256, n, k, 1, 0, iters=12)
        print(f"{name:11s} 256 | base={ub:7.2f}us ({wb/(ub*1e3):5.1f} GB/s)  opt={ua:7.2f}us ({wb/(ua*1e3):5.1f} GB/s)  speedup={ub/ua:.3f}x")

    for p in (*bufs, dsr, dxh, dsx, dx32, dp, do, dcnt):
        rt.cudaFree(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-device", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()

    _check_hygiene()
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        if args.require_device:
            print("error: nvcc unavailable with --require-device", file=sys.stderr)
            return 1
        print("HYGIENE_OK (nvcc unavailable locally; skipping device checks)")
        return 0

    strict = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
    cuobjdump = shutil.which("cuobjdump")
    with tempfile.TemporaryDirectory(prefix="fitq2_proj_") as tmp:
        so_path = Path(tmp) / "libfitq2_proj.so"
        cmd = [
            nvcc, "-O3", "-shared", "-arch=sm_121a",
            "-Xcompiler", "-fPIC,-Wall,-Wextra,-Werror",
            "-Xptxas", "-v,-warn-spills",
            str(CU_PATH), "-o", str(so_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        ptxas = res.stdout + "\n" + res.stderr
        assert "warning:" not in ptxas.lower(), ptxas
        spills = re.findall(r"([1-9][0-9]*) bytes (?:spill|stack)", ptxas)
        if strict or spills:
            assert len(spills) == 0, f"spills/stack detected: {spills}\n{ptxas}"
        if cuobjdump is not None:
            sass = subprocess.run([cuobjdump, "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
            odd_ur = re.findall(r"desc\[UR(?:[13579]|[1-5][13579])\]", sass)
            print(f"PTXAS_CLEAN=1 ODD_UR_DESCRIPTOR_COUNT={len(odd_ur)}")
            assert len(odd_ur) == 0, f"ODD_UR_DESCRIPTOR_COUNT={len(odd_ur)}"
        for line in ptxas.splitlines():
            if "tc_m32_opt_kernel" in line or "Used " in line or "stack frame" in line:
                print(line)
        lib = _bind_lib(so_path)
        _verify_selector(lib)
        rt = _load_libcudart()
        _verify_parity(rt, lib)
        if args.benchmark:
            _run_benchmark(rt, lib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
