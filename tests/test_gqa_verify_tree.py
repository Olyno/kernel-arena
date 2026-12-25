"""Test suite for attention/gqa_verify_tree (5-bit packed tree remap + sliding window)."""

from __future__ import annotations

import ctypes
import functools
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

ALGO_DIR = ROOT / "algorithms" / "attention" / "gqa_verify_tree"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
CUDA_CU = CUDA_DIR / "champion.cu"
_MODEL_RE = re.compile(r"\b(glimmer|muse|qwen|deepseek|mistral|dflash|llama)\b", re.I)


def pack_tree_remap(paths: list[list[int]]) -> np.ndarray:
    """Encode per-query ancestor paths (1..6 physical slots in 0..31) into int32[1 + 3*M]."""
    m = len(paths)
    table = np.zeros(1 + 3 * m, dtype=np.int32)
    table[0] = -1
    for q, path in enumerate(paths):
        assert 1 <= len(path) <= 6
        packed = 0
        for j, slot in enumerate(path):
            assert 0 <= slot < 32
            packed |= (slot & 0x1F) << (5 * j)
        table[1 + 3 * q + 0] = len(path)
        table[1 + 3 * q + 1] = 0
        table[1 + 3 * q + 2] = np.int32(packed)
    return table


def build_branching_tree_paths(max_q: int) -> list[list[int]]:
    """Build a realistic multi-branch tree up to depth 6 over max_q physical slots (0..max_q-1)."""
    parents: list[int] = [-1]
    for i in range(1, max_q):
        # Find a parent with depth < 5 so every path has length <= 6.
        cand = (i - 1) // 2
        depth = 1
        cur = cand
        while cur != -1:
            depth += 1
            cur = parents[cur]
        while depth >= 6:
            cand = parents[cand]
            depth -= 1
        parents.append(cand)
    paths: list[list[int]] = []
    for i in range(max_q):
        p = []
        cur = i
        while cur != -1:
            p.append(cur)
            cur = parents[cur]
        p.reverse()
        paths.append(p)
    return paths


def ref_gqa_verify_tree(
    q: np.ndarray,
    k_prefix: np.ndarray,
    v_prefix: np.ndarray,
    k_draft: np.ndarray,
    v_draft: np.ndarray,
    tree_remap: np.ndarray | None,
    window_left: int,
) -> np.ndarray:
    M, Qh, D = q.shape
    P, KVh, _ = k_prefix.shape
    gqa = Qh // KVh
    scale = np.float32(1.0 / np.sqrt(float(D)))
    use_tree = tree_remap is not None and int(tree_remap[0]) == -1
    out = np.zeros_like(q, dtype=np.float32)
    for qt in range(M):
        if use_tree:
            seq_sub = int(tree_remap[1 + 3 * qt + 0])
            base_sub = int(tree_remap[1 + 3 * qt + 1])
            packed = int(tree_remap[1 + 3 * qt + 2]) & 0xFFFFFFFF
            slots = [base_sub + ((packed >> (5 * j)) & 0x1F) for j in range(seq_sub)]
            pos_q = P + max(seq_sub - 1, 0)
        else:
            slots = list(range(qt + 1))
            pos_q = P + qt
        p_start = max(0, pos_q - window_left) if window_left >= 0 else 0
        p_start = min(p_start, P)
        for qh in range(Qh):
            kvh = qh // gqa
            ks = []
            vs = []
            for pk in range(p_start, P):
                ks.append(k_prefix[pk, kvh])
                vs.append(v_prefix[pk, kvh])
            for j, sl in enumerate(slots):
                pos_k = P + j
                if window_left >= 0 and pos_k < pos_q - window_left:
                    continue
                if 0 <= sl < M:
                    ks.append(k_draft[sl, kvh])
                    vs.append(v_draft[sl, kvh])
            if not ks:
                continue
            km = np.stack(ks, axis=0)
            vm = np.stack(vs, axis=0)
            logits = (km @ q[qt, qh]) * scale
            logits = logits - logits.max()
            probs = np.exp(logits)
            probs = probs / probs.sum()
            out[qt, qh] = (probs[:, None] * vm).sum(axis=0)
    return out


@functools.lru_cache(maxsize=1)
def load_cpu_lib():
    tmp = Path(tempfile.mkdtemp(prefix="gvt_cpu_"))
    out = tmp / "cpu.so"
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-std=c99", "-O2", "-shared", "-fPIC", str(CPU_C), "-lm", "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int32)
    lib.gqa_verify_tree_run.restype = None
    lib.gqa_verify_tree_run.argtypes = [ctypes.c_int] * 6 + [fp] * 5 + [ip, fp]
    return lib


class TestSourceHygiene(unittest.TestCase):
    def test_loc_spdx_and_no_model_names(self):
        for path in (CUDA_CU, CUDA_DIR / "gqa_verify_tree_helpers.cuh", CPU_C):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 400, path.name)
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        self.assertIsNone(_MODEL_RE.search((ALGO_DIR / "spec.json").read_text(encoding="utf-8")))
        self.assertNotIn("cp.async.cg.L2::cache_hint", CUDA_CU.read_text(encoding="utf-8"))


class TestCpuOracle(unittest.TestCase):
    def test_tree_remap_and_sliding_window(self):
        lib = load_cpu_lib()
        rng = np.random.default_rng(7)
        for M, Qh, KVh, D, P, wl, use_tree in (
            (1, 8, 2, 64, 32, -1, False),
            (8, 8, 2, 64, 48, -1, True),
            (16, 32, 2, 128, 40, 12, True),
            (32, 32, 2, 128, 35, 16, True),
            (32, 32, 2, 128, 0, -1, True),
        ):
            q = rng.uniform(-0.5, 0.5, (M, Qh, D)).astype(np.float32)
            kp = rng.uniform(-0.5, 0.5, (max(P, 1), KVh, D)).astype(np.float32)
            vp = rng.uniform(-0.5, 0.5, (max(P, 1), KVh, D)).astype(np.float32)
            kd = rng.uniform(-0.5, 0.5, (M, KVh, D)).astype(np.float32)
            vd = rng.uniform(-0.5, 0.5, (M, KVh, D)).astype(np.float32)
            remap = pack_tree_remap(build_branching_tree_paths(M)) if use_tree else np.zeros(1 + 3 * M, dtype=np.int32)
            out = np.zeros_like(q)
            kp_arg = kp[:P]
            vp_arg = vp[:P]
            lib.gqa_verify_tree_run(
                M, Qh, KVh, D, P, wl,
                q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                kp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if P > 0 else None,
                vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if P > 0 else None,
                kd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                remap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            ref = ref_gqa_verify_tree(q, kp_arg, vp_arg, kd, vd, remap if use_tree else None, wl)
            self.assertLess(float(np.max(np.abs(out - ref))), 1e-5, msg=(M, Qh, KVh, D, P, wl, use_tree))


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestGpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nvcc = find_nvcc()
        assert nvcc is not None
        out_so = Path(tempfile.mkdtemp(prefix="gvt_gpu_")) / "champion.so"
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
        cls.lib.gqa_verify_tree_cuda_launch.restype = None
        cls.lib.gqa_verify_tree_cuda_launch.argtypes = [ctypes.c_int] * 6 + [vp] * 8

    def test_gpu_exact_tree_verify_m1_to_32(self):
        rt = self.rt
        rng = np.random.default_rng(19)
        for M, Qh, KVh, D, P, wl, use_tree in (
            (1, 32, 2, 128, 128, -1, False),
            (8, 32, 2, 128, 256, -1, True),
            (16, 32, 2, 128, 96, 32, True),
            (32, 32, 2, 128, 257, -1, True),
            (32, 16, 2, 128, 64, 24, True),
            (8, 8, 2, 64, 48, -1, True),
            (32, 32, 2, 128, 0, -1, True),
        ):
            q = rng.uniform(-0.5, 0.5, (M, Qh, D)).astype(np.float32)
            kp = rng.uniform(-0.5, 0.5, (P, KVh, D)).astype(np.float32)
            vp = rng.uniform(-0.5, 0.5, (P, KVh, D)).astype(np.float32)
            kd = rng.uniform(-0.5, 0.5, (M, KVh, D)).astype(np.float32)
            vd = rng.uniform(-0.5, 0.5, (M, KVh, D)).astype(np.float32)
            remap = pack_tree_remap(build_branching_tree_paths(M)) if use_tree else np.zeros(1 + 3 * M, dtype=np.int32)
            with (
                DeviceBuf(rt, q.nbytes) as dq,
                DeviceBuf(rt, max(kp.nbytes, 16)) as dkp,
                DeviceBuf(rt, max(vp.nbytes, 16)) as dvp,
                DeviceBuf(rt, kd.nbytes) as dkd,
                DeviceBuf(rt, vd.nbytes) as dvd,
                DeviceBuf(rt, remap.nbytes) as dr,
                DeviceBuf(rt, q.nbytes) as dout,
            ):
                dq.copy_from_bytes(q.tobytes())
                if P > 0:
                    dkp.copy_from_bytes(kp.tobytes())
                    dvp.copy_from_bytes(vp.tobytes())
                dkd.copy_from_bytes(kd.tobytes())
                dvd.copy_from_bytes(vd.tobytes())
                dr.copy_from_bytes(remap.tobytes())
                self.lib.gqa_verify_tree_cuda_launch(
                    M, Qh, KVh, D, P, wl,
                    dq.ptr, dkp.ptr if P > 0 else None, dvp.ptr if P > 0 else None,
                    dkd.ptr, dvd.ptr, dr.ptr, dout.ptr, None,
                )
                self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                got = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(q.shape)
                ref = ref_gqa_verify_tree(q, kp, vp, kd, vd, remap if use_tree else None, wl)
                self.assertLess(float(np.max(np.abs(got - ref))), 1e-5, msg=(M, Qh, KVh, D, P, wl, use_tree))


if __name__ == "__main__":
    unittest.main(verbosity=2)
