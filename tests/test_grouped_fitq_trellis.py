#!/usr/bin/env python3
"""Parity, adversarial routing, graph-capture, and paired cost benchmark for grouped_fitq_trellis."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "algorithms/moe/grouped_fitq_trellis/backends/cuda_sm121/champion.cu"
DENSE_SRC = ROOT / "algorithms/gemm/fitq_trellis_gemm/backends/cuda_sm121/champion.cu"
GMOE_SRC = ROOT / "submissions/moe/grouped_moe_fp4/cuda_sm121/grouped_moe_m32_union/challenger.cu"
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
MODE_SPECS = {1: ("fq2p5", 20, 22.5), 2: ("fq3", 24, 19.0)}
STAGES = (("route", 1), ("prep", 2), ("gate_up", 4), ("swiglu", 8), ("down", 16), ("scatter", 32))


def _shf_l_wrap(lo: np.ndarray, hi: np.ndarray, sh: int) -> np.ndarray:
    s = sh & 31
    return hi.astype(np.uint32) if s == 0 else ((hi << np.uint32(s)) | (lo >> np.uint32(32 - s))).astype(np.uint32)


def unpack_fitq_ref(streams: np.ndarray, N: int, K: int, mode: int, s_row: np.ndarray, unit: float) -> np.ndarray:
    _, words, centre = MODE_SPECS[mode]
    nt, kt = (N + 15) // 16, K // 16
    raw = streams.reshape(kt, nt, words).astype(np.uint32)
    w_out = np.zeros((nt * 16, kt * 16), dtype=np.float32)
    for st in range(64):
        ph = st & 3
        if mode == 1:
            s0 = (st * 10 + 618) % 640
            j, jn, off, fi, fs = s0 >> 5, (0 if (s0 >> 5) == 19 else (s0 >> 5) + 1), s0 & 31, 0, 0
        else:
            row = st >> 2
            j, jn, off, fi, fs = (row if ph == 3 else (row - 1) & 15), row, ((ph + 1) & 3) * 8, 16 + (st >> 3), st & 7
        state = _shf_l_wrap(raw[:, :, jn], raw[:, :, j], off)
        pa = ((state.astype(np.uint64) * np.uint64(K0[ph])) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        q2 = pa - np.uint32(15) * ((pa >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
        if mode == 2:
            pk = (q2 + (((raw[:, :, fi] >> np.uint32(fs)) & np.uint32(0x01010101)) << np.uint32(3))).astype(np.uint32)
        else:
            pb = ((state.astype(np.uint64) * np.uint64(K1[ph])) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            pk = (q2 + (pb & np.uint32(0x0F0F0F0F))).astype(np.uint32)
        ro, kc = ((st >> 2) & 7) + (0 if st < 32 else 8), np.arange(kt) * 16 + (st & 3) * 4
        for c in range(4):
            qv = ((pk >> np.uint32(c * 8)) & np.uint32(0xFF)).astype(np.float32) - np.float32(centre)
            for ti in range(nt):
                w_out[ti * 16 + ro, kc + c] = qv[:, ti]
    return w_out[:N, :K] * (s_row.astype(np.float32)[:, None] * np.float32(unit))


def apply_rot_ref(x: np.ndarray, sc: np.ndarray | None, sn: np.ndarray | None, rblk: int) -> np.ndarray:
    cols, eb = x.shape[-1], 1
    while eb * 2 <= rblk and cols % (eb * 2) == 0:
        eb *= 2
    y = x.astype(np.float32).copy()
    if sc is not None:
        y /= np.maximum(sc.astype(np.float32), np.float32(1e-8))
    if sn is not None and eb >= 2:
        y *= sn.astype(np.float32)
    if eb <= 1:
        return y
    orig, h = y.shape, 1
    y = y.reshape(-1, cols // eb, eb)
    while h < eb:
        y = y.reshape(-1, cols // eb, eb // (2 * h), 2, h)
        y = np.stack([y[:, :, :, 0, :] + y[:, :, :, 1, :], y[:, :, :, 0, :] - y[:, :, :, 1, :]], axis=3).reshape(-1, cols // eb, eb)
        h *= 2
    return (y * np.float32(1.0 / np.sqrt(float(eb)))).reshape(orig)


def grouped_ref(x, ei, ew, sg, su, sd, srg, sru, srd, ug, uu, ud, isg, sng, isu, snu, isd, snd, mode: int, rblk: int) -> np.ndarray:
    M, H = x.shape
    E, I = sg.shape[0], srg.shape[1]
    xg, xu = apply_rot_ref(x, isg, sng, rblk), apply_rot_ref(x, isu, snu, rblk)
    out = np.zeros((M, H), dtype=np.float32)
    for e in sorted({int(v) for v in ei.ravel() if 0 <= int(v) < E}):
        wg = unpack_fitq_ref(sg[e], I, H, mode, srg[e], float(ug[e]))
        wu = unpack_fitq_ref(su[e], I, H, mode, sru[e], float(uu[e]))
        wd = unpack_fitq_ref(sd[e], H, I, mode, srd[e], float(ud[e]))
        for t in range(M):
            ws = sum(float(ew[t, k]) for k in range(ei.shape[1]) if int(ei[t, k]) == e)
            if ws == 0.0:
                continue
            g, u = xg[t] @ wg.T, xu[t] @ wu.T
            mid = (g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))) * u
            out[t] += np.float32(ws) * (apply_rot_ref(mid[None, :], isd, snd, rblk)[0] @ wd.T)
    return out


def compile_so(src: Path, out_so: Path, strict_ptx: bool = True) -> dict:
    cmd = ["nvcc", "-arch=sm_121a", "-O3", "-std=c++17", "-Xcompiler", "-fPIC", "-shared", "-cudart", "shared",
           "-Xptxas=-v" + (",-Werror" if strict_ptx else ""), "-o", str(out_so), str(src)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    log = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc failed for {src.name}:\n{log}")
    spills = re.findall(r"([1-9][0-9]*)\s+bytes\s+(?:spill|stack frame)", log)
    sass = subprocess.run(["cuobjdump", "--dump-sass", str(out_so)], capture_output=True, text=True, check=True).stdout
    odd_ur = len(re.findall(r"desc\[UR(?:[13579]|[1-9][0-9]*[13579])\]", sass))
    if strict_ptx and (spills or odd_ur > 0):
        raise RuntimeError(f"PTX/SASS failed on {src.name}: spills={spills} odd_ur={odd_ur}")
    return {"spills": len(spills), "odd_ur": odd_ur, "log_tail": log.strip().splitlines()[-6:]}


def load_cudart() -> ctypes.CDLL:
    rt = ctypes.CDLL("libcudart.so")
    vp, p_vp, sz = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t
    for fn, args in (("cudaMalloc", [p_vp, sz]), ("cudaFree", [vp]), ("cudaMemcpy", [vp, vp, sz, ctypes.c_int]),
                     ("cudaMemset", [vp, ctypes.c_int, sz]), ("cudaStreamCreate", [p_vp]), ("cudaStreamDestroy", [vp]),
                     ("cudaStreamSynchronize", [vp]), ("cudaEventCreate", [p_vp]), ("cudaEventDestroy", [vp]),
                     ("cudaEventRecord", [vp, vp]), ("cudaEventSynchronize", [vp]),
                     ("cudaEventElapsedTime", [ctypes.POINTER(ctypes.c_float), vp, vp]),
                     ("cudaStreamBeginCapture", [vp, ctypes.c_int]), ("cudaStreamEndCapture", [vp, p_vp]),
                     ("cudaGraphInstantiate", [p_vp, vp, ctypes.c_ulonglong]), ("cudaGraphLaunch", [vp, vp]),
                     ("cudaGraphExecDestroy", [vp]), ("cudaGraphDestroy", [vp])):
        getattr(rt, fn).argtypes = args
    return rt


class DevBuf:
    def __init__(self, rt: ctypes.CDLL, nbytes: int, host: np.ndarray | None = None):
        self.rt, self.ptr, self.nbytes = rt, ctypes.c_void_p(), nbytes
        if rt.cudaMalloc(ctypes.byref(self.ptr), max(256, nbytes)) != 0:
            raise RuntimeError(f"cudaMalloc({nbytes}) failed")
        if host is not None:
            ac = np.ascontiguousarray(host)
            if rt.cudaMemcpy(self.ptr, ac.ctypes.data, ac.nbytes, 1) != 0:
                raise RuntimeError("cudaMemcpy H2D failed")

    def download(self, shape: tuple[int, ...], dtype) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        if self.rt.cudaMemcpy(out.ctypes.data, self.ptr, out.nbytes, 2) != 0:
            raise RuntimeError("cudaMemcpy D2H failed")
        return out

    def free(self) -> None:
        if self.ptr.value:
            self.rt.cudaFree(self.ptr)
            self.ptr = ctypes.c_void_p()


def time_fn(rt: ctypes.CDLL, stream: ctypes.c_void_p, fn, warmup: int = 8, reps: int = 30) -> float:
    for _ in range(warmup):
        fn()
    rt.cudaStreamSynchronize(stream)
    e0, e1, ms = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_float(0.0)
    rt.cudaEventCreate(ctypes.byref(e0)); rt.cudaEventCreate(ctypes.byref(e1))
    rt.cudaEventRecord(e0, stream)
    for _ in range(reps):
        fn()
    rt.cudaEventRecord(e1, stream); rt.cudaEventSynchronize(e1)
    rt.cudaEventElapsedTime(ctypes.byref(ms), e0, e1)
    rt.cudaEventDestroy(e0); rt.cudaEventDestroy(e1)
    return (ms.value * 1000.0) / reps


def make_case(rng: np.random.Generator, M: int, H: int, I: int, E: int, K: int, mode: int, ei: np.ndarray):
    w = MODE_SPECS[mode][1]
    return (rng.normal(0, 0.2, (M, H)).astype(np.float32), ei.astype(np.int32), rng.uniform(0.1, 0.9, (M, K)).astype(np.float32),
            rng.integers(0, 0xFFFFFFFF, (E, H // 16, (I + 15) // 16, w), np.uint32),
            rng.integers(0, 0xFFFFFFFF, (E, H // 16, (I + 15) // 16, w), np.uint32),
            rng.integers(0, 0xFFFFFFFF, (E, (I + 15) // 16, H // 16, w), np.uint32),
            rng.uniform(0.02, 0.08, (E, I)).astype(np.float32), rng.uniform(0.02, 0.08, (E, I)).astype(np.float32),
            rng.uniform(0.02, 0.08, (E, H)).astype(np.float32), np.full(E, 0.12, np.float32),
            np.full(E, 0.11, np.float32), np.full(E, 0.13, np.float32))


def bind_gfitq(lib: ctypes.CDLL) -> None:
    lib.grouped_fitq_trellis_ws_bytes.restype = ctypes.c_size_t
    lib.grouped_fitq_trellis_ws_bytes.argtypes = [ctypes.c_int] * 5
    lib.grouped_fitq_trellis_run_cuda.restype = ctypes.c_int
    lib.grouped_fitq_trellis_run_cuda.argtypes = [ctypes.c_int] * 7 + [ctypes.c_void_p] * 20 + [ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]


def run_parity_suite(rt: ctypes.CDLL, lib: ctypes.CDLL) -> dict:
    bind_gfitq(lib)
    rng, stream, results = np.random.default_rng(2026), ctypes.c_void_p(), {}
    rt.cudaStreamCreate(ctypes.byref(stream))
    cases = [
        ("adv_dup_empty_oob_fq3", 2, 6, 128, 64, 12, 4, 128, True,
         np.array([[2, 2, 5, -1], [2, 5, 5, 12], [5, 5, 2, 2], [2, 2, 2, 2], [0, 2, 5, 5], [5, 0, 2, -3]], np.int32)),
        ("tail_144_fq2p5_distinct", 1, 5, 128, 144, 8, 3, 128, True,
         np.array([[0, 3, 7], [3, 3, 1], [7, 0, 4], [1, 4, 7], [0, 0, 3]], np.int32)),
        ("tail_48_fq3_shared", 2, 1, 128, 48, 8, 2, 64, False, np.array([[6, 6]], np.int32)),
    ]
    for name, mode, M, H, I, E, K, rblk, distinct, eids in cases:
        arrs = make_case(rng, M, H, I, E, K, mode, eids)
        isg, sng = rng.uniform(0.7, 1.4, H).astype(np.float32), rng.choice([-1.0, 1.0], H).astype(np.float32)
        isu = rng.uniform(0.7, 1.4, H).astype(np.float32) if distinct else isg
        snu = rng.choice([-1.0, 1.0], H).astype(np.float32) if distinct else sng
        isd, snd = rng.uniform(0.7, 1.4, I).astype(np.float32), rng.choice([-1.0, 1.0], I).astype(np.float32)
        ref = grouped_ref(*arrs, isg, sng, isu, snu, isd, snd, mode, rblk)
        ws_b = lib.grouped_fitq_trellis_ws_bytes(M, H, I, E, K)
        bufs = [DevBuf(rt, a.nbytes, a) for a in (*arrs, isg, sng, isu, snu, isd, snd)]
        d_out, d_ws = DevBuf(rt, M * H * 4), DevBuf(rt, ws_b)
        try:
            def launch(st):
                return lib.grouped_fitq_trellis_run_cuda(mode, M, H, I, E, K, rblk, *[b.ptr for b in bufs], d_out.ptr, d_ws.ptr, ws_b, 63, st)
            assert launch(stream) == 0
            rt.cudaStreamSynchronize(stream)
            got = d_out.download((M, H), np.float32)
            ma = float(np.max(np.abs(got - ref)))
            rl = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-8))
            assert ma < 1e-2 and rl < 1e-3, f"{name}: ma={ma} rl={rl}"
            graph_ok = False
            if name == "adv_dup_empty_oob_fq3":
                g, ge = ctypes.c_void_p(), ctypes.c_void_p()
                assert rt.cudaStreamBeginCapture(stream, 0) == 0 and launch(stream) == 0
                assert rt.cudaStreamEndCapture(stream, ctypes.byref(g)) == 0
                assert rt.cudaGraphInstantiate(ctypes.byref(ge), g, 0) == 0
                rt.cudaMemset(d_out.ptr, 0, d_out.nbytes)
                assert rt.cudaGraphLaunch(ge, stream) == 0
                rt.cudaStreamSynchronize(stream)
                assert float(np.max(np.abs(d_out.download((M, H), np.float32) - ref))) < 1e-2
                rt.cudaGraphExecDestroy(ge); rt.cudaGraphDestroy(g)
                graph_ok = True
            results[name] = {"max_abs": round(ma, 6), "rel_l2": round(rl, 6), "graph_ok": graph_ok, "status": "PASS"}
        finally:
            for b in bufs + [d_out, d_ws]:
                b.free()

    s2, xb = ctypes.c_void_p(), rng.normal(0, 0.2, (1, 128)).astype(np.float32)
    rt.cudaStreamCreate(ctypes.byref(s2))
    a1 = make_case(rng, 1, 128, 48, 8, 2, 2, np.array([[1, 4]], np.int32))
    ones_h, ones_i = np.ones(128, np.float32), np.ones(48, np.float32)
    ra = grouped_ref(*a1, ones_h, ones_h, ones_h, ones_h, ones_i, ones_i, 2, 64)
    rb = grouped_ref(xb, *a1[1:], ones_h, ones_h, ones_h, ones_h, ones_i, ones_i, 2, 64)
    ws_b = lib.grouped_fitq_trellis_ws_bytes(1, 128, 48, 8, 2)
    ba = [DevBuf(rt, a.nbytes, a) for a in (*a1, ones_h, ones_h, ones_i, ones_i)]
    extras = [DevBuf(rt, xb.nbytes, xb), DevBuf(rt, 512), DevBuf(rt, 512), DevBuf(rt, ws_b), DevBuf(rt, ws_b)]
    try:
        p = [b.ptr for b in ba]
        assert lib.grouped_fitq_trellis_run_cuda(2, 1, 128, 48, 8, 2, 64, *p[:14], p[12], p[13], p[14], p[15], extras[1].ptr, extras[3].ptr, ws_b, 63, stream) == 0
        assert lib.grouped_fitq_trellis_run_cuda(2, 1, 128, 48, 8, 2, 64, extras[0].ptr, *p[1:14], p[12], p[13], p[14], p[15], extras[2].ptr, extras[4].ptr, ws_b, 63, s2) == 0
        rt.cudaStreamSynchronize(stream); rt.cudaStreamSynchronize(s2)
        ea, eb = float(np.max(np.abs(extras[1].download((1, 128), np.float32) - ra))), float(np.max(np.abs(extras[2].download((1, 128), np.float32) - rb)))
        assert ea < 1e-2 and eb < 1e-2
        results["stream_isolation"] = {"err_a": round(ea, 6), "err_b": round(eb, 6), "status": "PASS"}
    finally:
        for b in ba + extras:
            b.free()
        rt.cudaStreamDestroy(s2); rt.cudaStreamDestroy(stream)
    return results


def bench_dense(rt: ctypes.CDLL, dlib: ctypes.CDLL, stream: ctypes.c_void_p) -> dict[int, float]:
    dlib.fitq_trellis_ensure_workspace_cuda_launch.argtypes = [ctypes.c_int] * 4
    dlib.fitq_trellis_gemm_swiglu_rot_cuda_launch.argtypes = [ctypes.c_int] * 4 + [ctypes.c_float] * 2 + [ctypes.c_int] + [ctypes.c_void_p] * 11
    dlib.fitq_trellis_gemm_rot_cuda_launch.argtypes = [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_int] + [ctypes.c_void_p] * 7
    for fn in (dlib.fitq_trellis_ensure_workspace_cuda_launch, dlib.fitq_trellis_gemm_swiglu_rot_cuda_launch, dlib.fitq_trellis_gemm_rot_cuda_launch):
        fn.restype = ctypes.c_int
    H, I, w, null = 6656, 19968, 24, ctypes.c_void_p(0)
    assert dlib.fitq_trellis_ensure_workspace_cuda_launch(32, I, I, 12) == 0
    bufs = [DevBuf(rt, n) for n in ((H // 16) * (I // 16) * w * 4, (H // 16) * (I // 16) * w * 4,
                                    (I // 16) * (H // 16) * w * 4, I * 4, I * 4, H * 4, 32 * H * 4, 32 * I * 4, 32 * H * 4)]
    try:
        return {M: round(time_fn(rt, stream, lambda m=M: (
            dlib.fitq_trellis_gemm_swiglu_rot_cuda_launch(m, I, H, 2, 0.12, 0.11, 128, bufs[0].ptr, bufs[1].ptr, bufs[3].ptr, bufs[4].ptr, null, null, null, null, bufs[6].ptr, bufs[7].ptr, stream),
            dlib.fitq_trellis_gemm_rot_cuda_launch(m, H, I, 2, 0.13, 128, bufs[2].ptr, bufs[5].ptr, null, null, bufs[7].ptr, bufs[8].ptr, stream),
        ), 8, 30), 2) for M in (1, 8, 16, 32)}
    finally:
        for b in bufs:
            b.free()


def run_benchmark(rt: ctypes.CDLL, lib: ctypes.CDLL, dlib: ctypes.CDLL, glib: ctypes.CDLL) -> dict:
    bind_gfitq(lib)
    glib.grouped_moe_m32_union_ws_bytes.restype, glib.grouped_moe_m32_union_ws_bytes.argtypes = ctypes.c_size_t, [ctypes.c_int] * 5
    glib.grouped_moe_m32_union_run_cuda.restype = ctypes.c_int
    glib.grouped_moe_m32_union_run_cuda.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 16 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    stream, rng, null, rows = ctypes.c_void_p(), np.random.default_rng(7), ctypes.c_void_p(0), []
    rt.cudaStreamCreate(ctypes.byref(stream))
    dense_us = bench_dense(rt, dlib, stream)
    for H, I, E, K, tag in ((6656, 256, 32, 4, "primary"), (6656, 512, 32, 4, "primary"), (6656, 1024, 32, 4, "primary"), (4096, 512, 16, 2, "distinct")):
        for M in (1, 8, 16, 32):
            for pat in ("tight_union", "spread_union"):
                eids = rng.integers(0, min(E, max(2, K + 2)) if pat == "tight_union" else E, (M, K), np.int32)
                arrs = make_case(rng, M, H, I, E, K, 2, eids)
                oh, oi = np.ones(H, np.float32), np.ones(I, np.float32)
                uniq = len({int(v) for v in eids.ravel()})
                ub = uniq * (arrs[3][0].nbytes + arrs[4][0].nbytes + arrs[5][0].nbytes)
                ws_b = lib.grouped_fitq_trellis_ws_bytes(M, H, I, E, K)
                bufs = [DevBuf(rt, a.nbytes, a) for a in (*arrs, oh, oh, oi, oi)]
                d_out, d_ws = DevBuf(rt, M * H * 4), DevBuf(rt, ws_b)
                nw = glib.grouped_moe_m32_union_ws_bytes(M, I, E, K, 0)
                gb = [DevBuf(rt, n) for n in (E * I * (H // 2), E * I * (H // 16), E * I * (H // 2), E * I * (H // 16), E * H * (I // 2), E * H * (I // 16), nw)]
                try:
                    p, gp = [b.ptr for b in bufs], [b.ptr for b in gb]
                    def lm(mask: int):
                        return lib.grouped_fitq_trellis_run_cuda(2, M, H, I, E, K, 128, *p[:14], p[12], p[13], p[14], p[15], d_out.ptr, d_ws.ptr, ws_b, mask, stream)
                    lm(63); rt.cudaStreamSynchronize(stream)
                    su = {sn: round(time_fn(rt, stream, lambda m=sm: lm(m), 5, 25), 2) for sn, sm in STAGES}
                    tu = round(time_fn(rt, stream, lambda: lm(63), 5, 25), 2)
                    nu = round(time_fn(rt, stream, lambda: glib.grouped_moe_m32_union_run_cuda(M, H, I, E, K, p[0], p[1], p[2], gp[0], gp[1], null, gp[2], gp[3], null, gp[4], gp[5], null, null, null, null, null, 0, d_out.ptr, gp[6], nw, stream), 5, 25), 2)
                    dr = dense_us[M] if H == 6656 else None
                    rows.append({"tag": tag, "H": H, "I": I, "E": E, "K": K, "M": M, "pattern": pat,
                                 "active_rows": sum(len({int(v) for v in eids[t]}) for t in range(M)), "unique_experts": uniq,
                                 "unique_mb": round(ub / 1048576.0, 2), "stages_us": su, "total_us": tu,
                                 "gb_s": round((ub / 1e9) / (tu / 1e6), 2), "gmoe_nvfp4_us": nu, "dense_fitq2_us": dr,
                                 "vs_dense": ("WIN" if tu < dr else "LOSS") if dr is not None else "n/a",
                                 "dense_speedup": round(dr / tu, 3) if dr is not None else None})
                finally:
                    for b in bufs + [d_out, d_ws] + gb:
                        b.free()
    rt.cudaStreamDestroy(stream)
    return {"dense_fitq2_6656_19968_us": dense_us, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-device", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    strict = os.environ.get("ARENA_STRICT_PTX", "1") != "0"
    with tempfile.TemporaryDirectory(prefix="gfitq_") as td:
        so = Path(td) / "grouped_fitq.so"
        build = compile_so(SRC, so, strict)
        try:
            rt = load_cudart()
        except OSError as exc:
            if args.require_device:
                raise RuntimeError(f"CUDA device required: {exc}") from exc
            print(json.dumps({"build": build, "status": "cpu_compile_only"}))
            return 0
        out = {"build": build, "parity": run_parity_suite(rt, ctypes.CDLL(str(so)))}
        if args.benchmark:
            ds, gs = Path(td) / "dense_fitq.so", Path(td) / "gmoe_m32.so"
            out["dense_build"], out["gmoe_build"] = compile_so(DENSE_SRC, ds, strict), compile_so(GMOE_SRC, gs, strict)
            out["benchmarks"] = run_benchmark(rt, ctypes.CDLL(str(so)), ctypes.CDLL(str(ds)), ctypes.CDLL(str(gs)))
        txt = json.dumps(out, indent=2)
        if args.out_json:
            Path(args.out_json).write_text(txt, encoding="utf-8")
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
