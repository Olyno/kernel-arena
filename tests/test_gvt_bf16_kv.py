"""SM121a parity, hygiene, and benchmark tests for BF16/FP16 KV Flash-Decode tree-verify GQA."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SUB_DIR = ROOT_DIR / "submissions" / "attention" / "gqa_verify_tree" / "cuda_sm121" / "gvt_bf16_kv"
HDR_PATH = SUB_DIR / "gvt_bf16_kv.h"
OPS_PATH = SUB_DIR / "gvt_tc_kv16_ops.cuh"
CUH_PATH = SUB_DIR / "gvt_tc_kv16.cuh"
CU_PATH = SUB_DIR / "challenger.cu"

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
            r"n" + r"ie_",
            r"N" + r"IE_",
            r"SP-" + r"[0-9]+",
        )
    )
    + r")\b",
    re.IGNORECASE,
)


def _float_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounded = u32 + 0x7FFF + lsb
    return (rounded >> 16).astype(np.uint16)


def _bf16_u16_to_float(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.uint32) << 16).view(np.float32)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm((got - ref).ravel()) / (np.linalg.norm(ref.ravel()) + 1e-12))


def _load_cudart() -> ctypes.CDLL:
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
    lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.cudaMemcpy.restype = ctypes.c_int
    lib.cudaDeviceSynchronize.argtypes = []
    lib.cudaDeviceSynchronize.restype = ctypes.c_int
    lib.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaEventCreate.restype = ctypes.c_int
    lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaEventDestroy.restype = ctypes.c_int
    lib.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cudaEventRecord.restype = ctypes.c_int
    lib.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaEventSynchronize.restype = ctypes.c_int
    lib.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    lib.cudaEventElapsedTime.restype = ctypes.c_int
    return lib


def _dalloc(rt: ctypes.CDLL, nbytes: int) -> ctypes.c_void_p:
    ptr = ctypes.c_void_p()
    assert rt.cudaMalloc(ctypes.byref(ptr), nbytes) == 0
    return ptr


def _to_dev(rt: ctypes.CDLL, arr: np.ndarray) -> ctypes.c_void_p:
    ptr = _dalloc(rt, arr.nbytes)
    assert rt.cudaMemcpy(ptr, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, 1) == 0
    return ptr


def _from_dev(rt: ctypes.CDLL, ptr: ctypes.c_void_p, shape: tuple[int, ...], dtype) -> np.ndarray:
    out = np.empty(shape, dtype=dtype)
    assert rt.cudaMemcpy(out.ctypes.data_as(ctypes.c_void_p), ptr, out.nbytes, 2) == 0
    return out


def _make_parent_tree(q_tokens: int) -> np.ndarray:
    parents = np.empty((1 + q_tokens,), dtype=np.int32)
    parents[0] = -2
    parents[1] = -1
    for i in range(1, q_tokens):
        parents[1 + i] = (i - 1) // 2 if i < 15 else (i - 1)
    return parents


def _make_packed_tree(q_tokens: int) -> np.ndarray:
    arr = np.zeros((1 + 3 * q_tokens,), dtype=np.int32)
    arr[0] = -1
    for qt in range(q_tokens):
        chain = [0]
        if qt > 0:
            chain.append(min(qt, 1 + (qt % 3)))
        if qt >= 4:
            chain.append(qt)
        packed = 0
        for idx, slot in enumerate(chain[:6]):
            packed |= (slot & 0x1F) << (5 * idx)
        arr[1 + 3 * qt + 0] = len(chain)
        arr[1 + 3 * qt + 1] = 0
        arr[1 + 3 * qt + 2] = packed
    return arr


class TestGvtBf16Kv(unittest.TestCase):
    def test_source_hygiene_and_loc(self) -> None:
        for path in (HDR_PATH, OPS_PATH, CUH_PATH, CU_PATH, Path(__file__).resolve()):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 380, f"{path.name}: {len(text.splitlines())} LoC")
            self.assertIsNone(_FORBIDDEN_RE.search(text), f"forbidden token in {path.name}")
        self.assertIn("gvt_kv16_tree_verify_ring_launch", HDR_PATH.read_text(encoding="utf-8"))
        self.assertIn("gvt_kv16_tree_verify_ring_launch", CU_PATH.read_text(encoding="utf-8"))
        self.assertNotIn("ring_slot(", OPS_PATH.read_text(encoding="utf-8"))

    @unittest.skipUnless(shutil.which("nvcc") is not None, "nvcc unavailable locally")
    def test_sm121_strict_parity_and_bench(self) -> None:
        nvcc = shutil.which("nvcc")
        cuobjdump = shutil.which("cuobjdump")
        assert nvcc is not None
        with tempfile.TemporaryDirectory(prefix="gvt_bf16_") as tmp:
            so_path = Path(tmp) / "libgvt_bf16.so"
            cmd = [
                nvcc, "-O3", "-shared", "-arch=sm_121a",
                "-Xcompiler", "-fPIC,-Wall,-Wextra,-Werror",
                "-Xptxas", "-v,-warn-spills",
                str(CU_PATH), "-o", str(so_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
            ptxas = res.stdout + "\n" + res.stderr
            self.assertNotIn("warning:", ptxas.lower())
            self.assertEqual(len(re.findall(r"([1-9][0-9]*) bytes spill", ptxas)), 0, ptxas)
            self.assertEqual(len(re.findall(r"([1-9][0-9]*) bytes stack", ptxas)), 0, ptxas)
            if cuobjdump is not None:
                sass = subprocess.run([cuobjdump, "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
                odd_ur = re.findall(r"desc\[UR(?:[13579]|[1-5][13579])\]", sass)
                print(f"PTXAS_CLEAN=1 ODD_UR_DESCRIPTOR_COUNT={len(odd_ur)}")
                self.assertEqual(len(odd_ur), 0, f"ODD_UR_DESCRIPTOR_COUNT={len(odd_ur)}")
            for line in ptxas.splitlines():
                if "Function properties" in line or "Used " in line or "spill" in line:
                    print(line)

            lib = ctypes.CDLL(str(so_path))
            lib.gvt_kv16_select_split_kv.argtypes = [ctypes.c_int] * 5
            lib.gvt_kv16_select_split_kv.restype = ctypes.c_int
            lib.gvt_kv16_tree_verify_launch.argtypes = [ctypes.c_int] * 8 + [ctypes.c_void_p] * 11
            lib.gvt_kv16_tree_verify_ring_launch.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 11
            lib.gvt_fp32_baseline_launch.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p] * 8

            self.assertEqual(lib.gvt_kv16_select_split_kv(32, 32, 2, 512, 48), 1)
            self.assertEqual(lib.gvt_kv16_select_split_kv(32, 32, 2, 2048, 48), 2)
            self.assertEqual(lib.gvt_kv16_select_split_kv(32, 32, 2, 8192, 48), 4)

            rt = _load_cudart()
            rng = np.random.default_rng(7703)
            self._verify_parity(rt, lib, rng)
            self._verify_ring_and_graph(rt, lib, rng)
            self._run_bench(rt, lib, rng)

    def _verify_ring_and_graph(self, rt: ctypes.CDLL, lib: ctypes.CDLL, rng: np.random.Generator) -> None:
        rt.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        rt.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        rt.cudaStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
        rt.cudaStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        rt.cudaGraphInstantiate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        rt.cudaGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        rt.cudaGraphDestroy.argtypes = [ctypes.c_void_p]
        rt.cudaGraphExecDestroy.argtypes = [ctypes.c_void_p]
        qh, kvh, kp_lin, vp_lin = 32, 2, rng.uniform(-0.5, 0.5, (20402, 2, 128)).astype(np.float32), rng.uniform(-0.5, 0.5, (20402, 2, 128)).astype(np.float32)
        specs = (
            (0, 2048, (0, 1, 64, 2047, 2048, 2049, 4096, 20370), 32, 4, "tree2"),
            (0, 2047, (-5, 0, 2046, 2047, 2048, 4096), 16, 2, "tree1"),
            (1, 0, (0, 64, 2048, 20370), 32, 4, "tree2"),
            (1, 2048, (-3, 0, 1, 64, 2047, 2048, 2049, 4096, 20370), 8, 2, "tree2"),
            (1, 2048, (0, 2048, 2049), 1, 1, "lin"),
            (1, 2047, (0, 1, 64, 2047, 2048, 2049, 4096, 20370), 32, 4, "tree2"),
            (1, 15, (0, 14, 15, 16, 40), 8, 2, "tree2"),
            (1, 3, (0, 2, 3, 4, 11), 8, 1, "tree2"),
            (1, 1, (0, 1, 5), 4, 1, "lin"),
        )
        for dtype_id, ring_cap, pos_list, q_tok, sk, mode in specs:
            win = (ring_cap - 1) if ring_cap > 0 else -1
            buf_len = ring_cap if ring_cap > 0 else 20402
            conv = _float_to_bf16_u16 if dtype_id == 0 else (lambda a: a.astype(np.float16))
            max_rel = 5e-3 if dtype_id == 0 else 1.5e-3
            q = rng.uniform(-0.5, 0.5, (q_tok, qh, 128)).astype(np.float32)
            kd, vd = rng.uniform(-0.5, 0.5, (q_tok, kvh, 128)).astype(np.float32), rng.uniform(-0.5, 0.5, (q_tok, kvh, 128)).astype(np.float32)
            remap = _make_parent_tree(q_tok) if mode == "tree2" else (_make_packed_tree(q_tok) if mode == "tree1" else None)
            dq, dkd, dvd = _to_dev(rt, q), _to_dev(rt, kd), _to_dev(rt, vd)
            d_rm = _to_dev(rt, remap) if remap is not None else None
            d_out, d_ref, d_pos = _dalloc(rt, q.nbytes), _dalloc(rt, q.nbytes), _dalloc(rt, 4)
            d_pm, d_pl, d_po = _dalloc(rt, sk * q_tok * qh * 4), _dalloc(rt, sk * q_tok * qh * 4), _dalloc(rt, sk * q_tok * qh * 128 * 4)
            kp_q, vp_q = conv(kp_lin), conv(vp_lin)
            dkdh, dvdh = _to_dev(rt, conv(kd)), _to_dev(rt, conv(vd))
            kp_r, vp_r = np.zeros((buf_len, kvh, 128), dtype=kp_q.dtype), np.zeros((buf_len, kvh, 128), dtype=vp_q.dtype)
            dkr, dvr = _to_dev(rt, kp_r), _to_dev(rt, vp_r)
            st, g_raw, g_exec = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
            self.assertEqual(rt.cudaStreamCreate(ctypes.byref(st)), 0)
            self.assertEqual(rt.cudaStreamBeginCapture(st, 2), 0)
            self.assertEqual(lib.gvt_kv16_tree_verify_ring_launch(dtype_id, q_tok, qh, kvh, 128, 0, d_pos, ring_cap, win, sk, dq, dkr, dvr, dkdh, dvdh, d_rm, d_pm, d_pl, d_po, d_out, st), 0)
            self.assertEqual(rt.cudaStreamEndCapture(st, ctypes.byref(g_raw)), 0)
            self.assertEqual(rt.cudaGraphInstantiate(ctypes.byref(g_exec), g_raw, None, None, 0), 0)
            worst = 0.0
            for raw_p in pos_list:
                p_len = max(0, raw_p)
                lo = (p_len - win) if (ring_cap > 0 and p_len >= ring_cap) else 0
                eff_p = p_len - lo
                for abs_p in range(lo, p_len):
                    slot = (abs_p % ring_cap) if ring_cap > 0 else abs_p
                    kp_r[slot], vp_r[slot] = kp_q[abs_p], vp_q[abs_p]
                pos_arr = np.array([raw_p], dtype=np.int32)
                rt.cudaMemcpy(dkr, kp_r.ctypes.data_as(ctypes.c_void_p), kp_r.nbytes, 1)
                rt.cudaMemcpy(dvr, vp_r.ctypes.data_as(ctypes.c_void_p), vp_r.nbytes, 1)
                rt.cudaMemcpy(d_pos, pos_arr.ctypes.data_as(ctypes.c_void_p), 4, 1)
                dkp_e = _to_dev(rt, kp_lin[lo:p_len]) if eff_p > 0 else None
                dvp_e = _to_dev(rt, vp_lin[lo:p_len]) if eff_p > 0 else None
                self.assertEqual(lib.gvt_fp32_baseline_launch(q_tok, qh, kvh, 128, eff_p, win, dq, dkp_e, dvp_e, dkd, dvd, d_rm, d_ref, None), 0)
                self.assertEqual(rt.cudaGraphLaunch(g_exec, st), 0)
                rt.cudaDeviceSynchronize()
                err = _rel_l2(_from_dev(rt, d_out, q.shape, np.float32), _from_dev(rt, d_ref, q.shape, np.float32))
                worst = max(worst, err)
                self.assertLess(err, max_rel, f"dt={dtype_id} ring={ring_cap} mode={mode} q={q_tok} sk={sk} p={raw_p} err={err}")
                if dkp_e is not None:
                    rt.cudaFree(dkp_e); rt.cudaFree(dvp_e)
            print(f"RING_GRAPH_PASS dt={dtype_id} ring={ring_cap} mode={mode} q={q_tok} sk={sk} pos={len(pos_list)} max_rel={worst:.3e}")
            rt.cudaGraphExecDestroy(g_exec); rt.cudaGraphDestroy(g_raw); rt.cudaStreamDestroy(st)
            for ptr in (dq, dkd, dvd, d_out, d_ref, d_pm, d_pl, d_po, d_pos, dkdh, dvdh, dkr, dvr):
                rt.cudaFree(ptr)
            if d_rm is not None:
                rt.cudaFree(d_rm)

    def _verify_parity(self, rt: ctypes.CDLL, lib: ctypes.CDLL, rng: np.random.Generator) -> None:
        cases = (
            ("lin_p512_kvh2", 32, 32, 2, 512, -1, None, 1),
            ("tree2_p512_kvh2_sk1", 32, 32, 2, 512, -1, _make_parent_tree(32), 1),
            ("tree2_p512_kvh2_sk4", 32, 32, 2, 512, -1, _make_parent_tree(32), 4),
            ("tree2_win128_kvh2", 24, 32, 2, 300, 128, _make_parent_tree(24), 2),
            ("tree1_p256_kvh4", 24, 32, 4, 256, -1, _make_packed_tree(24), 2),
        )
        for name, q_tok, qh, kvh, p_len, win, remap, sk in cases:
            q = rng.uniform(-0.5, 0.5, size=(q_tok, qh, 128)).astype(np.float32)
            kp = rng.uniform(-0.5, 0.5, size=(p_len, kvh, 128)).astype(np.float32)
            vp = rng.uniform(-0.5, 0.5, size=(p_len, kvh, 128)).astype(np.float32)
            kd = rng.uniform(-0.5, 0.5, size=(q_tok, kvh, 128)).astype(np.float32)
            vd = rng.uniform(-0.5, 0.5, size=(q_tok, kvh, 128)).astype(np.float32)
            dq, dkp, dvp, dkd, dvd = _to_dev(rt, q), _to_dev(rt, kp), _to_dev(rt, vp), _to_dev(rt, kd), _to_dev(rt, vd)
            d_rm = _to_dev(rt, remap) if remap is not None else None
            d_ref = _dalloc(rt, q.nbytes)
            d_out = _dalloc(rt, q.nbytes)
            d_pm = _dalloc(rt, sk * q_tok * qh * 4)
            d_pl = _dalloc(rt, sk * q_tok * qh * 4)
            d_po = _dalloc(rt, sk * q_tok * qh * 128 * 4)
            self.assertEqual(lib.gvt_fp32_baseline_launch(q_tok, qh, kvh, 128, p_len, win, dq, dkp, dvp, dkd, dvd, d_rm, d_ref, None), 0)
            rt.cudaDeviceSynchronize()
            ref = _from_dev(rt, d_ref, q.shape, np.float32)

            for dtype_id, tag, max_rel in ((0, "BF16", 5e-3), (1, "FP16", 1e-3)):
                if dtype_id == 0:
                    kb, vb = _float_to_bf16_u16(kp), _float_to_bf16_u16(vp)
                    kdb, vdb = _float_to_bf16_u16(kd), _float_to_bf16_u16(vd)
                else:
                    kb, vb = kp.astype(np.float16), vp.astype(np.float16)
                    kdb, vdb = kd.astype(np.float16), vd.astype(np.float16)
                dkb, dvb, dkdb, dvdb = _to_dev(rt, kb), _to_dev(rt, vb), _to_dev(rt, kdb), _to_dev(rt, vdb)
                self.assertEqual(
                    lib.gvt_kv16_tree_verify_launch(
                        dtype_id, q_tok, qh, kvh, 128, p_len, win, sk,
                        dq, dkb, dvb, dkdb, dvdb, d_rm, d_pm, d_pl, d_po, d_out, None,
                    ),
                    0,
                )
                rt.cudaDeviceSynchronize()
                got = _from_dev(rt, d_out, q.shape, np.float32)
                err = _rel_l2(got, ref)
                max_abs = float(np.max(np.abs(got - ref)))
                print(f"PARITY {name:20s} {tag}: rel_l2={err:.3e} max_abs={max_abs:.3e}")
                self.assertLess(err, max_rel)
                for ptr in (dkb, dvb, dkdb, dvdb):
                    rt.cudaFree(ptr)
            for ptr in (dq, dkp, dvp, dkd, dvd, d_ref, d_out, d_pm, d_pl, d_po):
                rt.cudaFree(ptr)
            if d_rm is not None:
                rt.cudaFree(d_rm)

    def _run_bench(self, rt: ctypes.CDLL, lib: ctypes.CDLL, rng: np.random.Generator) -> None:
        q_tok, qh, max_p = 32, 32, 8192
        remap = _make_parent_tree(q_tok)
        d_rm = _to_dev(rt, remap)
        ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
        rt.cudaEventCreate(ctypes.byref(ev0))
        rt.cudaEventCreate(ctypes.byref(ev1))

        def _time_us(fn, iters: int = 40) -> float:
            for _ in range(6):
                fn()
            rt.cudaDeviceSynchronize()
            rt.cudaEventRecord(ev0, None)
            for _ in range(iters):
                fn()
            rt.cudaEventRecord(ev1, None)
            rt.cudaEventSynchronize(ev1)
            ms = ctypes.c_float(0.0)
            rt.cudaEventElapsedTime(ctypes.byref(ms), ev0, ev1)
            return float(ms.value * 1000.0 / iters)

        for kvh in (2, 4):
            q = rng.uniform(-0.5, 0.5, size=(q_tok, qh, 128)).astype(np.float32)
            kp = rng.uniform(-0.5, 0.5, size=(max_p, kvh, 128)).astype(np.float32)
            vp = rng.uniform(-0.5, 0.5, size=(max_p, kvh, 128)).astype(np.float32)
            kd = rng.uniform(-0.5, 0.5, size=(q_tok, kvh, 128)).astype(np.float32)
            vd = rng.uniform(-0.5, 0.5, size=(q_tok, kvh, 128)).astype(np.float32)
            kb, vb = _float_to_bf16_u16(kp), _float_to_bf16_u16(vp)
            kdb, vdb = _float_to_bf16_u16(kd), _float_to_bf16_u16(vd)
            kh, vh = kp.astype(np.float16), vp.astype(np.float16)
            kdh, vdh = kd.astype(np.float16), vd.astype(np.float16)
            dq, dkp, dvp, dkd, dvd = _to_dev(rt, q), _to_dev(rt, kp), _to_dev(rt, vp), _to_dev(rt, kd), _to_dev(rt, vd)
            dkb, dvb, dkdb, dvdb = _to_dev(rt, kb), _to_dev(rt, vb), _to_dev(rt, kdb), _to_dev(rt, vdb)
            dkh, dvh, dkdh, dvdh = _to_dev(rt, kh), _to_dev(rt, vh), _to_dev(rt, kdh), _to_dev(rt, vdh)
            d_out = _dalloc(rt, q.nbytes)
            d_pm = _dalloc(rt, 8 * q_tok * qh * 4)
            d_pl = _dalloc(rt, 8 * q_tok * qh * 4)
            d_po = _dalloc(rt, 8 * q_tok * qh * 128 * 4)
            for p_len in (512, 2048, 8192):
                ub = _time_us(lambda: lib.gvt_fp32_baseline_launch(q_tok, qh, kvh, 128, p_len, -1, dq, dkp, dvp, dkd, dvd, d_rm, d_out, None))
                best_b = min(
                    (_time_us(lambda sk=sk: lib.gvt_kv16_tree_verify_launch(0, q_tok, qh, kvh, 128, p_len, -1, sk, dq, dkb, dvb, dkdb, dvdb, d_rm, d_pm, d_pl, d_po, d_out, None)), sk)
                    for sk in (1, 2, 4)
                )
                best_h = min(
                    (_time_us(lambda sk=sk: lib.gvt_kv16_tree_verify_launch(1, q_tok, qh, kvh, 128, p_len, -1, sk, dq, dkh, dvh, dkdh, dvdh, d_rm, d_pm, d_pl, d_po, d_out, None)), sk)
                    for sk in (1, 2, 4)
                )
                print(
                    f"BENCH KVH={kvh} P={p_len:4d}: fp32={ub:7.2f}us | "
                    f"bf16={best_b[0]:6.2f}us (sk={best_b[1]}, {ub/best_b[0]:.2f}x) | "
                    f"fp16={best_h[0]:6.2f}us (sk={best_h[1]}, {ub/best_h[0]:.2f}x)"
                )
            for ptr in (dq, dkp, dvp, dkd, dvd, dkb, dvb, dkdb, dvdb, dkh, dvh, dkdh, dvdh, d_out, d_pm, d_pl, d_po):
                rt.cudaFree(ptr)
        rt.cudaEventDestroy(ev0)
        rt.cudaEventDestroy(ev1)
        rt.cudaFree(d_rm)


if __name__ == "__main__":
    unittest.main()
