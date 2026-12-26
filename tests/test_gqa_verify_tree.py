"""Test suite for attention/gqa_verify_tree (5-bit packed remap, parent-index trees, sliding window)."""

from __future__ import annotations

import ctypes
import functools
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

ALGO_DIR = ROOT / "algorithms" / "attention" / "gqa_verify_tree"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
CUDA_CU = CUDA_DIR / "champion.cu"
CUDA_HDR = CUDA_DIR / "gqa_verify_tree_helpers.cuh"
CUDA_QTILE = CUDA_DIR / "gqa_verify_tree_qtile.cuh"
_MODEL_RE = re.compile(
    r"\b(" + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma")) + r")\b",
    re.I,
)
_MAX_LOC = 380


def pack_tree_remap(paths: list[list[int]]) -> np.ndarray:
    """Encode per-query ancestor paths (1..6 physical slots in 0..31) into int32[1 + 3*M]."""
    token_count = len(paths)
    table = np.zeros(1 + 3 * token_count, dtype=np.int32)
    table[0] = -1

    for query_idx, path in enumerate(paths):
        assert 1 <= len(path) <= 6
        packed = 0

        for step_idx, slot in enumerate(path):
            assert 0 <= slot < 32
            packed |= (slot & 0x1F) << (5 * step_idx)

        table[1 + 3 * query_idx + 0] = len(path)
        table[1 + 3 * query_idx + 1] = 0
        table[1 + 3 * query_idx + 2] = np.int32(packed)

    return table


def pack_parent_table(parents: list[int]) -> np.ndarray:
    """Encode arbitrary-depth parent_idx[W] into int32[1 + 3*W] using sentinel -2."""
    token_count = len(parents)
    table = np.zeros(1 + 3 * token_count, dtype=np.int32)
    table[0] = -2

    for idx, parent in enumerate(parents):
        table[1 + idx] = np.int32(parent)

    return table


def paths_from_parents(parents: list[int]) -> list[list[int]]:
    """Expand parent indices into root-to-node slot paths."""
    paths: list[list[int]] = []

    for node in range(len(parents)):
        path: list[int] = []
        visited: set[int] = set()
        cur = node

        while 0 <= cur < len(parents) and cur not in visited:
            visited.add(cur)
            path.append(cur)
            cur = parents[cur]

        path.reverse()
        paths.append(path)

    return paths


def build_branching_tree_paths(max_q: int) -> list[list[int]]:
    """Build a multi-branch tree up to depth 6 over max_q physical slots (0..max_q-1)."""
    parents: list[int] = [-1]

    for i in range(1, max_q):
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

    return paths_from_parents(parents)


def build_topology_parents(name: str, token_count: int) -> list[int]:
    """Generate deterministic tree topologies for parity verification."""
    if name == "single_chain":
        return [-1] + [i - 1 for i in range(1, token_count)]

    if name == "binary_tree":
        return [-1] + [(i - 1) // 2 for i in range(1, token_count)]

    if name == "deep_skewed":
        # Long spine of length ~3/4*W with side branches at multiple depths (> 6).
        spine_len = max(1, (3 * token_count) // 4)
        parents = [-1] + [i - 1 for i in range(1, spine_len)]

        for i in range(spine_len, token_count):
            attach = (i - spine_len) * 2
            parents.append(min(attach, spine_len - 1))

        return parents

    if name == "wide_star":
        return [-1] + [0 for _ in range(1, token_count)]

    if name == "forest":
        root_count = min(4, max(1, token_count // 4))
        parents = [-1 for _ in range(root_count)]

        for i in range(root_count, token_count):
            parents.append(i - root_count)

        return parents

    raise ValueError(f"unknown topology: {name}")


def ref_gqa_verify_tree(
    q: np.ndarray,
    k_prefix: np.ndarray,
    v_prefix: np.ndarray,
    k_draft: np.ndarray,
    v_draft: np.ndarray,
    tree_remap: np.ndarray | None,
    window_left: int,
) -> np.ndarray:
    """Naive per-branch FP32 reference matching prefix U ancestor causal/window rules."""
    token_count, q_heads, head_dim = q.shape
    prefix_len, kv_heads, _ = k_prefix.shape
    gqa_ratio = q_heads // kv_heads
    scale = np.float32(1.0 / np.sqrt(float(head_dim)))
    tag = int(tree_remap[0]) if tree_remap is not None else 0
    out = np.zeros_like(q, dtype=np.float32)

    parent_paths: list[list[int]] = []
    if tag == -2:
        assert tree_remap is not None
        parent_paths = paths_from_parents([int(tree_remap[1 + i]) for i in range(token_count)])

    for qt in range(token_count):
        if tag == -1:
            assert tree_remap is not None
            seq_sub = int(tree_remap[1 + 3 * qt + 0])
            base_sub = int(tree_remap[1 + 3 * qt + 1])
            packed = int(tree_remap[1 + 3 * qt + 2]) & 0xFFFFFFFF
            slots = [
                base_sub + ((packed >> (5 * j)) & 0x1F) if j < 6 else (base_sub + j)
                for j in range(seq_sub)
            ]
            pos_q = prefix_len + max(seq_sub - 1, 0)
        elif tag == -2:
            slots = parent_paths[qt]
            pos_q = prefix_len + max(len(slots) - 1, 0)
        else:
            slots = list(range(qt + 1))
            pos_q = prefix_len + qt

        prefix_start = max(0, pos_q - window_left) if window_left >= 0 else 0
        prefix_start = min(prefix_start, prefix_len)

        for qh in range(q_heads):
            kvh = qh // gqa_ratio
            ks = [k_prefix[pk, kvh] for pk in range(prefix_start, prefix_len)]
            vs = [v_prefix[pk, kvh] for pk in range(prefix_start, prefix_len)]

            for step_idx, slot in enumerate(slots):
                pos_k = prefix_len + step_idx
                if window_left >= 0 and pos_k < pos_q - window_left:
                    continue
                if 0 <= slot < token_count:
                    ks.append(k_draft[slot, kvh])
                    vs.append(v_draft[slot, kvh])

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


def rel_l2_err(actual: np.ndarray, expected: np.ndarray) -> float:
    denom = float(np.linalg.norm(expected))
    if denom == 0.0:
        return float(np.linalg.norm(actual - expected))
    return float(np.linalg.norm(actual - expected) / denom)


def _mock_cuda_runtime_header() -> str:
    return r"""
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define __global__
#define __device__
#define __host__
#define __shared__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)
#define __align__(x) alignas(x)

struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint4 { uint32_t x, y, z, w; };
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

using cudaStream_t = void*;
static constexpr dim3 blockIdx(0, 0, 0);
static constexpr dim3 threadIdx(0, 0, 0);

inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline void __syncthreads() {}
"""


def _strip_cuda_launches(source: str) -> str:
    return re.sub(
        r"<<<([^>]+)>>>\s*\(",
        lambda m: f"/*launch({m.group(1)})*/(",
        source,
    )


@functools.lru_cache(maxsize=1)
def load_cpu_lib():
    tmp = Path(tempfile.mkdtemp(prefix="gvt_cpu_"))
    out = tmp / "cpu.so"
    cc = os.environ.get("CC", "cc")
    subprocess.run(
        [cc, "-std=c99", "-O2", "-shared", "-fPIC", str(CPU_C), "-lm", "-o", str(out)],
        check=True,
    )
    lib = ctypes.CDLL(str(out))
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int32)
    lib.gqa_verify_tree_run.restype = None
    lib.gqa_verify_tree_run.argtypes = [ctypes.c_int] * 6 + [fp] * 5 + [ip, fp]
    return lib


class TestSourceHygiene(unittest.TestCase):
    def test_loc_spdx_and_no_model_names(self):
        for path in (CUDA_CU, CUDA_HDR, CUDA_QTILE, CPU_C):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), _MAX_LOC, path.name)
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")

        self.assertIsNone(_MODEL_RE.search((ALGO_DIR / "spec.json").read_text(encoding="utf-8")))
        self.assertNotIn("cp.async.cg.L2::cache_hint", CUDA_CU.read_text(encoding="utf-8"))
        self.assertNotIn("cp.async.cg.L2::cache_hint", CUDA_HDR.read_text(encoding="utf-8"))
        self.assertNotIn("cp.async.cg.L2::cache_hint", CUDA_QTILE.read_text(encoding="utf-8"))

    def test_cuda_mock_cpp17_strict_syntax(self):
        cxx = shutil.which("g++")
        self.assertIsNotNone(cxx, "g++ required for mock CUDA syntax verification")

        with tempfile.TemporaryDirectory(prefix="gvt_cxx_") as tmp_dir:
            tmp = Path(tmp_dir)
            (tmp / "cuda_runtime.h").write_text(_mock_cuda_runtime_header(), encoding="utf-8")
            (tmp / "gqa_verify_tree_helpers.cuh").write_text(
                CUDA_HDR.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (tmp / "gqa_verify_tree_qtile.cuh").write_text(
                CUDA_QTILE.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            mock_cu = tmp / "champion_mock.cpp"
            mock_src = _strip_cuda_launches(CUDA_CU.read_text(encoding="utf-8"))
            mock_src = re.sub(
                r"(gvt_ksplit_qtile_kernel<[^>]+>/\*launch\([^)]*\)\*/\()",
                r"(void)grid; (void)stream; \1",
                mock_src,
            )
            mock_src = mock_src.replace(
                "gvt_generic_kernel/*launch(",
                "(void)grid; (void)stream; gvt_generic_kernel/*launch(",
            )
            mock_cu.write_text(mock_src, encoding="utf-8")
            res = subprocess.run(
                [
                    cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-Wno-unknown-pragmas", "-fsyntax-only", f"-I{tmp}", str(mock_cu),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=f"g++ stderr:\n{res.stderr}")


class TestCpuOracle(unittest.TestCase):
    def _run_cpu_case(
        self,
        token_count: int,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        prefix_len: int,
        window_left: int,
        remap: np.ndarray | None,
        seed: int,
    ) -> tuple[float, float]:
        lib = load_cpu_lib()
        rng = np.random.default_rng(seed)
        q = rng.uniform(-0.5, 0.5, (token_count, q_heads, head_dim)).astype(np.float32)
        kp = rng.uniform(-0.5, 0.5, (max(prefix_len, 1), kv_heads, head_dim)).astype(np.float32)
        vp = rng.uniform(-0.5, 0.5, (max(prefix_len, 1), kv_heads, head_dim)).astype(np.float32)
        kd = rng.uniform(-0.5, 0.5, (token_count, kv_heads, head_dim)).astype(np.float32)
        vd = rng.uniform(-0.5, 0.5, (token_count, kv_heads, head_dim)).astype(np.float32)
        out = np.zeros_like(q)
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int32)
        lib.gqa_verify_tree_run(
            token_count,
            q_heads,
            kv_heads,
            head_dim,
            prefix_len,
            window_left,
            q.ctypes.data_as(fp),
            kp.ctypes.data_as(fp) if prefix_len > 0 else None,
            vp.ctypes.data_as(fp) if prefix_len > 0 else None,
            kd.ctypes.data_as(fp),
            vd.ctypes.data_as(fp),
            remap.ctypes.data_as(ip) if remap is not None else None,
            out.ctypes.data_as(fp),
        )
        ref = ref_gqa_verify_tree(q, kp[:prefix_len], vp[:prefix_len], kd, vd, remap, window_left)
        return float(np.max(np.abs(out - ref))), rel_l2_err(out, ref)

    def test_tree_remap_and_sliding_window(self):
        cases = (
            (1, 8, 2, 64, 32, -1, False),
            (8, 8, 2, 64, 48, -1, True),
            (16, 32, 2, 128, 40, 12, True),
            (32, 32, 2, 128, 35, 16, True),
            (32, 32, 2, 128, 0, -1, True),
            (16, 20, 1, 96, 33, 18, True),
            (8, 6, 2, 256, 29, 14, True),
            (8, 16, 4, 256, 0, -1, False),
        )

        for idx, (token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, use_tree) in enumerate(cases):
            remap = pack_tree_remap(build_branching_tree_paths(token_count)) if use_tree else None
            max_abs, rel_err = self._run_cpu_case(
                token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, remap, seed=7 + idx
            )
            self.assertLess(max_abs, 1e-5, msg=(token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, use_tree))
            self.assertLess(rel_err, 1e-5, msg=(token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, use_tree))

    def test_parent_index_all_topologies_and_dims(self):
        topologies = ("single_chain", "binary_tree", "deep_skewed", "wide_star", "forest")
        configs = (
            (8, 8, 2, 64, 24, -1),
            (16, 16, 2, 128, 48, 20),
            (32, 32, 2, 128, 37, -1),
            (16, 12, 4, 256, 31, 16),
            (32, 20, 1, 96, 0, -1),
        )

        worst_abs = 0.0
        worst_rel = 0.0

        for t_idx, topo in enumerate(topologies):
            for c_idx, (token_count, q_heads, kv_heads, head_dim, prefix_len, window_left) in enumerate(configs):
                parents = build_topology_parents(topo, token_count)
                remap = pack_parent_table(parents)
                max_abs, rel_err = self._run_cpu_case(
                    token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, remap, seed=100 + t_idx * 17 + c_idx
                )
                worst_abs = max(worst_abs, max_abs)
                worst_rel = max(worst_rel, rel_err)
                self.assertLess(max_abs, 1e-4, msg=(topo, token_count, q_heads, kv_heads, head_dim, prefix_len, window_left))
                self.assertLess(rel_err, 1e-4, msg=(topo, token_count, q_heads, kv_heads, head_dim, prefix_len, window_left))

        self.assertLess(worst_abs, 1e-5)
        self.assertLess(worst_rel, 1e-5)

    def test_qtile_lengths_window_and_parent_modes(self):
        for token_count in (1, 7, 16, 24, 32):
            for window_left in (-1, 16):
                parents = build_topology_parents("deep_skewed" if token_count >= 8 else "single_chain", token_count)
                remap = pack_parent_table(parents)
                max_abs, rel_err = self._run_cpu_case(token_count, 32, 2, 128, 65, window_left, remap, seed=300 + token_count + window_left)
                self.assertLessEqual(max_abs, 1e-6, msg=(token_count, window_left, max_abs))
                self.assertLessEqual(rel_err, 1e-6, msg=(token_count, window_left, rel_err))

    def test_parent_index_cycle_guard_and_null_remap(self):
        # Cyclic parent pointers must terminate cleanly without hanging or crashing.
        cyclic = pack_parent_table([1, 2, 0, 2])
        max_abs, rel_err = self._run_cpu_case(4, 4, 2, 64, 8, -1, cyclic, seed=55)
        self.assertLess(max_abs, 1e-5)
        self.assertLess(rel_err, 1e-5)

        max_abs_null, rel_err_null = self._run_cpu_case(8, 8, 2, 64, 16, 10, None, seed=56)
        self.assertLess(max_abs_null, 1e-5)
        self.assertLess(rel_err_null, 1e-5)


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

    def _run_gpu_case(
        self,
        token_count: int,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        prefix_len: int,
        window_left: int,
        remap: np.ndarray | None,
        seed: int,
    ) -> tuple[float, float]:
        rt = self.rt
        rng = np.random.default_rng(seed)
        q = rng.uniform(-0.5, 0.5, (token_count, q_heads, head_dim)).astype(np.float32)
        kp = rng.uniform(-0.5, 0.5, (prefix_len, kv_heads, head_dim)).astype(np.float32)
        vp = rng.uniform(-0.5, 0.5, (prefix_len, kv_heads, head_dim)).astype(np.float32)
        kd = rng.uniform(-0.5, 0.5, (token_count, kv_heads, head_dim)).astype(np.float32)
        vd = rng.uniform(-0.5, 0.5, (token_count, kv_heads, head_dim)).astype(np.float32)
        remap_buf = remap if remap is not None else np.zeros(1 + 3 * token_count, dtype=np.int32)

        with (
            DeviceBuf(rt, q.nbytes) as dq,
            DeviceBuf(rt, max(kp.nbytes, 16)) as dkp,
            DeviceBuf(rt, max(vp.nbytes, 16)) as dvp,
            DeviceBuf(rt, kd.nbytes) as dkd,
            DeviceBuf(rt, vd.nbytes) as dvd,
            DeviceBuf(rt, remap_buf.nbytes) as dr,
            DeviceBuf(rt, q.nbytes) as dout,
        ):
            dq.copy_from_bytes(q.tobytes())
            if prefix_len > 0:
                dkp.copy_from_bytes(kp.tobytes())
                dvp.copy_from_bytes(vp.tobytes())
            dkd.copy_from_bytes(kd.tobytes())
            dvd.copy_from_bytes(vd.tobytes())
            dr.copy_from_bytes(remap_buf.tobytes())
            self.lib.gqa_verify_tree_cuda_launch(
                token_count,
                q_heads,
                kv_heads,
                head_dim,
                prefix_len,
                window_left,
                dq.ptr,
                dkp.ptr if prefix_len > 0 else None,
                dvp.ptr if prefix_len > 0 else None,
                dkd.ptr,
                dvd.ptr,
                dr.ptr if remap is not None else None,
                dout.ptr,
                None,
            )
            self.assertEqual(rt.cudaStreamSynchronize(None), 0)
            got = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(q.shape)
            ref = ref_gqa_verify_tree(q, kp, vp, kd, vd, remap, window_left)
            return float(np.max(np.abs(got - ref))), rel_l2_err(got, ref)

    def test_gpu_exact_tree_verify_m1_to_32(self):
        cases = (
            (1, 32, 2, 128, 128, -1, False),
            (7, 32, 2, 128, 257, 16, True),
            (8, 32, 2, 128, 256, -1, True),
            (16, 32, 2, 128, 96, 32, True),
            (24, 32, 2, 128, 257, 24, True),
            (32, 32, 2, 128, 257, -1, True),
            (32, 16, 2, 128, 64, 24, True),
            (8, 8, 2, 64, 48, -1, True),
            (16, 32, 2, 64, 257, 16, True),
            (16, 32, 2, 256, 65, 24, True),
            (8, 20, 1, 96, 33, -1, True),
            (32, 32, 2, 128, 0, -1, True),
        )

        for idx, (token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, use_tree) in enumerate(cases):
            remap = pack_tree_remap(build_branching_tree_paths(token_count)) if use_tree else None
            max_abs, rel_err = self._run_gpu_case(
                token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, remap, seed=19 + idx
            )
            self.assertLessEqual(max_abs, 1e-6, msg=(token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, use_tree))
            self.assertLessEqual(rel_err, 1e-5, msg=(token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, use_tree))

    def test_gpu_parent_index_topologies(self):
        for t_idx, topo in enumerate(("single_chain", "binary_tree", "deep_skewed", "wide_star", "forest")):
            for c_idx, (token_count, q_heads, kv_heads, head_dim, prefix_len, window_left) in enumerate((
                (7, 8, 2, 64, 65, 16),
                (16, 8, 2, 64, 65, -1),
                (24, 32, 2, 128, 257, 24),
                (32, 32, 2, 128, 257, 32),
                (16, 16, 2, 256, 33, 16),
                (16, 20, 1, 96, 0, -1),
            )):
                remap = pack_parent_table(build_topology_parents(topo, token_count))
                max_abs, rel_err = self._run_gpu_case(
                    token_count, q_heads, kv_heads, head_dim, prefix_len, window_left, remap, seed=200 + t_idx * 13 + c_idx
                )
                self.assertLessEqual(max_abs, 1e-6, msg=(topo, token_count, q_heads, kv_heads, head_dim, prefix_len, window_left))
                self.assertLessEqual(rel_err, 1e-5, msg=(topo, token_count, q_heads, kv_heads, head_dim, prefix_len, window_left))


if __name__ == "__main__":
    unittest.main(verbosity=2)
