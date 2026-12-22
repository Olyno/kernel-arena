"""Workspace-contract tests for the Arena CUDA runner (``scripts/bench.py``).

The contract under test is the optional per-invocation scratch a CUDA challenger may
declare in ``c_abi.workspace``:

* the arena sizes it by geometry, allocates it *before* the first launch (so a caller may
  wrap any of it in a graph capture), passes ownership explicitly to the challenger, and
  releases it stream-ordered once the stream has consumed it;
* the capture-safe ``arena_launch_ws`` entry point lets a caller own both the stream and
  the scratch, refusing anything smaller than the declaration demands;
* a challenger that declares nothing keeps the stateless contract: the generated runner is
  exactly what it always was, with no workspace plumbing at all.

Everything hardware-facing runs on a real SM121 device and goes through bench.py's public
API (``generate_cuda_runner_source`` / ``compile_cuda_shared_runner`` /
``execute_cuda_runner`` / ``execute_cuda_parity`` / ``execute_cuda_launch_ws``) with the
arena's own nvcc flags and ``ARENA_STRICT_PTX`` enforcement. No mocks and no tolerance-only
comparisons: cross-ownership parity is asserted bit-for-bit on identical inputs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ARENA_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ARENA_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import bench  # noqa: E402

REMOTE_PREFIX = "arena_ws_contract"
ARENA_STRICT = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
CASE_NAMES = (
    "stateless", "zero", "arena_owned", "growth", "capture",
    "insufficient", "two_streams", "release_order", "violations", "alloc_failure",
)


def _probe_spec(workspace: dict[str, Any] | None) -> dict[str, Any]:
    c_abi: dict[str, Any] = {
        "symbol": "probe_run",
        "args": [
            {"name": "n", "type": "int"},
            {"name": "k", "type": "int"},
            {"name": "scale", "type": "float"},
            {"name": "in", "type": "float*", "len_expr": "n", "init": {"low": -1.0, "high": 1.0}},
            {"name": "out", "type": "float*", "role": "output", "len_expr": "n + 1"},
        ],
    }
    if workspace is not None:
        c_abi["workspace"] = workspace
    return {
        "id": "probe",
        "category": "contract",
        "seed": 4201,
        "shapes": {"verify": {"n": 4096, "k": 41, "scale": 0.5}, "bench": {"n": 65536, "k": 41, "scale": 0.5}},
        "tolerances": {"max_abs_err": 1e-5, "rel_l2": 1e-5},
        "c_abi": c_abi,
    }


# --------------------------------------------------------------------------- static side


class TestWorkspaceContractDeclaration(unittest.TestCase):
    """Pure-generation guarantees: stateless compatibility and geometry sizing."""

    def test_stateless_generation_carries_no_workspace_plumbing(self) -> None:
        seen = 0
        for spec_path in sorted((ARENA_ROOT / "algorithms").glob("*/*/spec.json")):
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if (spec.get("c_abi") or {}).get("workspace") is not None:
                continue
            src = bench.generate_cuda_runner_source(spec_path.parent.name, spec, "champion_cuda_launch")
            seen += 1
            for entry in ("arena_run_verify", "arena_run_bench", "arena_run_parity"):
                self.assertIn(entry, src, msg=f"{spec_path.parent.name} lost its {entry} entry point")
            shape = bench.resolve_bench_shape(spec)
            self.assertEqual(bench.cuda_workspace_requirement(spec, shape)["declared"], 0)
            for token in (
                "arena_launch_ws", "arena_alloc_workspace", "cudaMallocAsync", "cudaFreeAsync",
                "ws_bytes", "ws_v", "__builtin_mul_overflow",
            ):
                self.assertNotIn(token, src, msg=f"{spec_path.parent.name} is stateless but gained {token}")
            self.assertEqual(src.count("{"), src.count("}"), msg=f"{spec_path.parent.name} runner is unbalanced")
        self.assertGreater(seen, 20, msg="too few algorithms discovered; the sweep proves nothing")

    def test_declared_runner_wires_arena_and_caller_paths(self) -> None:
        for algo, workspace in (
            ("probe_ws", {"bytes": "n * 4", "alignment": 256}),
            ("probe_zero", {"bytes": 0, "alignment": 256}),
        ):
            src = bench.generate_cuda_runner_source(algo, _probe_spec(workspace), "probe_cuda_launch")
            self.assertEqual(src.count("{"), src.count("}"), msg=f"{algo} braces are unbalanced")
            self.assertIn("extern \"C\" int arena_launch_ws(", src)
            self.assertIn("cudaMallocAsync", src)
            self.assertEqual(src.count("cudaFreeAsync"), 3, msg="verify, bench and parity must each release scratch")
            self.assertEqual(src.count("cudaDeviceSynchronize"), 0, msg="the contract forbids device-wide sync")
            # Release must be enqueued on the stream that used the scratch, before it dies.
            self.assertLess(src.index("cudaFreeAsync"), src.index("cudaStreamDestroy"))
        ws_src = bench.generate_cuda_runner_source("probe_ws", _probe_spec({"bytes": "n * 4", "alignment": 256}), "probe_cuda_launch")
        self.assertIn(
            "if (ws_bytes < ws_need || (ws_need > 0ull && (ws_addr == 0ull || (ws_addr & 255ull) != 0ull))) {",
            ws_src,
            msg="the launch contract does not refuse a null or misaligned scratch",
        )
        self.assertIn("alignment 256 required), %llu bytes required", ws_src)
        self.assertIn("return 4;", ws_src, msg="an unsatisfied contract must be refused with its own code")
        self.assertIn("return 5;", ws_src, msg="an unsizable declaration must be refused distinctly")

    def test_bytes_expression_tracks_geometry(self) -> None:
        spec = _probe_spec({"bytes": "n * 4 + 64", "alignment": 256})
        small = bench.cuda_workspace_requirement(spec, {"n": 1024, "scale": 0.5})
        large = bench.cuda_workspace_requirement(spec, {"n": 4096, "scale": 0.5})
        self.assertEqual(small, {"declared": 1, "bytes": 4160, "alignment": 256})
        self.assertEqual(large["bytes"], 16448)

    def test_declaration_validation_rejects_unusable_contracts(self) -> None:
        for bad in (
            {"bytes": 16, "alignment": 96},          # not a power of two
            {"bytes": 16, "alignment": 8},           # below the 16-byte floor
            {"bytes": 16, "alignment": 1 << 30},     # beyond any alignment that can be honoured
            {"bytes": 16, "alignment": "256"},       # not an integer
            {"bytes": 16, "alignment": True},        # a boolean is not an alignment
            {"bytes": 1.5},                          # fractional byte count
            {"bytes": "n ^ 4"},                      # outside the length-expression grammar
            {"bytes": "n ** 2"},                     # and no unbounded exponentiation either
            {"bytes": "unknown * 4"},                # not a scalar of the challenger
        ):
            with self.assertRaises(RuntimeError, msg=str(bad)):
                bench.resolve_cuda_workspace({"c_abi": {"workspace": bad}})
        with self.assertRaises(RuntimeError):
            bench.generate_cuda_runner_source("probe", _probe_spec({"bytes": "n ^ 4"}), "probe_cuda_launch")

    def test_byte_count_faults_are_reported_not_silently_reinterpreted(self) -> None:
        for expr, env, fault in (
            ("n * -4", {"n": 8}, "evaluates to -32"),
            ("-8", {}, "evaluates to -8"),
            ("k - 4194304", {"k": 1}, "evaluates to -4194303"),
            ("n / (k - k)", {"n": 8, "k": 7}, "divides by zero"),
            ("k * k * 16", {"k": 1 << 30}, "signed 64-bit"),
            ("k / 0", {"k": 5}, "divides by zero"),
        ):
            with self.assertRaises(RuntimeError, msg=expr) as got:
                bench.cuda_workspace_bytes({"bytes": expr}, env)
            self.assertIn(fault, str(got.exception), msg=expr)

    def test_checked_evaluation_stays_inside_its_temporaries(self) -> None:
        for expr in (
            "n * (-n + 4)",
            "-n",
            "n - -n",
            "k * (-k) + n",
            "(0 - 9223372036854775807 - n) / (0 - n)",
            "n * n * 16 + k / 4 - 8",
        ):
            src = bench.generate_cuda_runner_source(
                "probe", _probe_spec({"bytes": expr, "alignment": 256}), "probe_cuda_launch"
            )
            self.assertEqual(src.count("{"), src.count("}"), msg=expr)
            sizes = {int(m) for m in re.findall(r"long long ws_v\[(\d+)\];", src)}
            used = [
                int(idx)
                for line in src.splitlines()
                if "long long ws_v[" not in line
                for idx in re.findall(r"ws_v\[(\d+)\]", line)
            ]
            self.assertEqual(len(sizes), 1, msg=f"{expr}: the entry points disagree on temporaries")
            size = sizes.pop()
            self.assertLess(max(used), size, msg=f"{expr}: index {max(used)} escapes long long ws_v[{size}]")
            self.assertGreaterEqual(min(used), 0, msg=expr)

    def test_division_guards_cover_zero_and_the_signed_minimum(self) -> None:
        src = bench.generate_cuda_runner_source(
            "probe", _probe_spec({"bytes": "n / (0 - k)", "alignment": 256}), "probe_cuda_launch"
        )
        divided = [line for line in src.splitlines() if "/ ws_v[" in line]
        self.assertTrue(divided, msg="the declared division never reached the generated code")
        for line in divided:
            self.assertIn("!ws_ok", line, msg="a division is attempted even after the evaluation failed")
            self.assertIn("== 0ll", line, msg="a division is not guarded against a zero divisor")
            self.assertIn("== -1ll", line, msg="a division is not guarded against -1")
            self.assertIn(bench.WORKSPACE_INT64_MIN_C, line, msg="MIN / -1 would overflow the quotient")

    def test_python_sizing_agrees_with_the_generated_arithmetic(self) -> None:
        for expr, env, expected in (
            ("n * 4", {"n": 4096}, 16384),
            ("n * 4 + 64", {"n": 1024}, 4160),
            ("(n + 8) / 4", {"n": -7}, 0),  # C truncates toward zero, so Python must too
            ("-n", {"n": -64}, 64),
            ("k * k * 16", {"k": 1024}, 16777216),
            ("1125899906842624", {}, 1125899906842624),  # 1 PiB stays representable
        ):
            self.assertEqual(bench.cuda_workspace_bytes({"bytes": expr}, env), expected, msg=expr)

        src = bench.generate_cuda_runner_source(
            "probe", _probe_spec({"bytes": "n * n * 16 + k / 4 - 8", "alignment": 256}), "probe_cuda_launch"
        )
        for builtin in ("__builtin_add_overflow", "__builtin_sub_overflow", "__builtin_mul_overflow"):
            self.assertIn(builtin, src, msg=f"the generated requirement never checks {builtin}")
        self.assertNotRegex(src, r"ws_v\[\d+\]\s*[+*-]\s*ws_v\[", msg="requirement arithmetic is unchecked")
        self.assertNotIn("static_cast<unsigned long long>((static_cast<long long>", src)
        self.assertRegex(src, r"ws_v\[\d+\] == 0ll", msg="no zero-divisor guard")
        self.assertRegex(src, r"ws_v\[\d+\] < 0ll", msg="no sign guard before the unsigned cast")
        self.assertIn("(ws_addr & 255ull) != 0ull", src, msg="the launch contract does not check alignment")
        self.assertIn("return cudaErrorInvalidValue;", src, msg="no guard on the allocation headroom")
        self.assertIn("bytes > SIZE_MAX - align", src, msg="the allocation headroom can wrap")


# --------------------------------------------------------------------------- fixtures


_PROBE_COMMON = r"""
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr unsigned long long kProbeAlign = 256ull;

// Textually identical in every fixture, so a scratch-backed run and a scratch-free run
// must agree bit-for-bit rather than approximately.
__device__ __forceinline__ float probe_term(const float* in, int i, float scale) {
    return in[i] * scale + scale;
}

__global__ void probe_scratch_fill(float* __restrict__ ws, const float* __restrict__ in, int n, float scale) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        ws[i] = probe_term(in, i, scale);
    }
}

__global__ void probe_scratch_read(
    float* __restrict__ out, const float* __restrict__ ws, int n, float scale, void* ws_ptr
) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int j = (i + 1 < n) ? (i + 1) : 0;
        out[i] = ws[i] + ws[j];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned long long raw = reinterpret_cast<unsigned long long>(ws_ptr);
        // -1 records "no scratch was handed to me"; anything else is the misalignment of
        // the pointer the arena or caller actually provided.
        out[n] = (ws_ptr == nullptr) ? -1.0f : static_cast<float>(raw % kProbeAlign);
    }
}

__global__ void probe_direct(float* __restrict__ out, const float* __restrict__ in, int n, float scale) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int j = (i + 1 < n) ? (i + 1) : 0;
        out[i] = probe_term(in, i, scale) + probe_term(in, j, scale);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[n] = -1.0f;
}

inline unsigned int probe_grid(int n) {
    int blocks = (n + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    return static_cast<unsigned int>(blocks);
}
"""

_PROBE_WS_TAIL = r"""
}  // namespace

extern "C" void probe_cuda_launch(
    int n, int k, float scale, const float* in, float* out, void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    (void)k;
    const unsigned int grid = probe_grid(n);
    float* scratch = reinterpret_cast<float*>(ws);
    if (scratch != nullptr && ws_bytes >= static_cast<unsigned long long>(n) * 4ull) {
        probe_scratch_fill<<<grid, 256, 0, stream>>>(scratch, in, n, scale);
        probe_scratch_read<<<grid, 256, 0, stream>>>(out, scratch, n, scale, ws);
    } else {
        probe_direct<<<grid, 256, 0, stream>>>(out, in, n, scale);
    }
}
"""

_PROBE_ZERO_TAIL = r"""
}  // namespace

// Declares a zero-byte workspace: it must be entered with a null scratch and no arena
// allocation on its behalf, and it stays scratch-free by construction.
extern "C" void probe_cuda_launch(
    int n, int k, float scale, const float* in, float* out, void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    (void)k;
    (void)ws;
    (void)ws_bytes;
    probe_direct<<<probe_grid(n), 256, 0, stream>>>(out, in, n, scale);
}
"""

_PROBE_STATELESS_TAIL = r"""
}  // namespace

extern "C" void probe_cuda_launch(
    int n, int k, float scale, const float* in, float* out, cudaStream_t stream
) {
    (void)k;
    probe_direct<<<probe_grid(n), 256, 0, stream>>>(out, in, n, scale);
}
"""

_FIXTURES = {
    "probe_ws.cu": _PROBE_COMMON + _PROBE_WS_TAIL,
    "probe_zero.cu": _PROBE_COMMON + _PROBE_ZERO_TAIL,
    "probe_stateless.cu": _PROBE_COMMON + _PROBE_STATELESS_TAIL,
}


# --------------------------------------------------------------------------- SM121 driver


_DRIVER = r'''
"""Runs the workspace-contract cases against bench.py's public API on this CUDA host.

Everything here plays the part of a runtime caller: it owns streams, workspaces and device
buffers through the CUDA runtime, and reaches the challenger only through bench.py.
"""

import array
import ctypes
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
import bench  # noqa: E402


def _load_runtime():
    for cand in ("libcudart.so", "libcudart.so.13", "libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so"):
        try:
            rt = ctypes.CDLL(cand)
        except OSError:
            continue
        rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        rt.cudaFree.argtypes = [ctypes.c_void_p]
        rt.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        rt.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        rt.cudaMemsetAsync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
        rt.cudaMallocAsync.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_void_p]
        rt.cudaFreeAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        rt.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        rt.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        rt.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        rt.cudaStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
        rt.cudaStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        rt.cudaGraphInstantiateWithFlags.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_ulonglong
        ]
        rt.cudaGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        rt.cudaGraphExecDestroy.argtypes = [ctypes.c_void_p]
        rt.cudaGraphDestroy.argtypes = [ctypes.c_void_p]
        rt.cudaGetErrorString.restype = ctypes.c_char_p
        rt.cudaGetLastError.restype = ctypes.c_int
        rt.cudaGetLastError.argtypes = []
        return rt
    raise RuntimeError("libcudart is not loadable on this host")


RT = _load_runtime()
H2D, D2H = 1, 2
# Global is the strictest mode this CUDA (13.0) header defines -- there is no
# cudaStreamCaptureModeStrict -- and it invalidates a capture sequence over any allocation,
# copy, event or synchronisation performed while capturing.
CAPTURE_GLOBAL = 0
ERRORS = []


def _check(err, what):
    err = int(err)
    if err != 0:
        ERRORS.append("%s: %s" % (what, RT.cudaGetErrorString(ctypes.c_int(err)).decode("utf-8", "replace")))
    return err


def _alloc(size, stream=None):
    """Device allocation, returned as the integer address the C contract speaks."""
    ptr = ctypes.c_void_p()
    if stream is None:
        _check(RT.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(size)), "cudaMalloc")
    else:
        _check(RT.cudaMallocAsync(ctypes.byref(ptr), ctypes.c_size_t(size), stream), "cudaMallocAsync")
    return ptr.value


def _stream():
    s = ctypes.c_void_p()
    _check(RT.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
    return s.value


def _workspace(req, stream, poison=0xFF):
    """Caller-owned scratch, aligned the way the declaration demands.

    Alignment is the obligation of whoever hands the pointer over, so the caller rounds up
    inside a block with headroom and keeps the base address for the stream-ordered release.
    """
    align = req["alignment"]
    base = _alloc(req["bytes"] + 3 * align, stream)
    aligned = ((base + align - 1) // align) * align + align
    _check(RT.cudaMemsetAsync(aligned, poison, ctypes.c_size_t(req["bytes"]), stream), "poison-ws")
    return aligned, base


def _h2d(values):
    buf = array.array("f", values)
    ptr = _alloc(len(buf) * 4)
    _check(RT.cudaMemcpy(ptr, ctypes.c_void_p(buf.buffer_info()[0]), ctypes.c_size_t(len(buf) * 4), H2D), "h2d")
    return ptr


def _d2h(ptr, count):
    buf = (ctypes.c_char * (count * 4))()
    _check(RT.cudaMemcpy(buf, ptr, ctypes.c_size_t(count * 4), D2H), "d2h")
    return bytes(buf)


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()[:16]


def _f32(raw4):
    a = array.array("f")
    a.frombytes(raw4)
    return a[0]


def _ramp(n, mod, step, low):
    return [round(step * (i % mod) + low, 6) for i in range(n)]


def _compile(name, kernel, spec, tag):
    return bench.compile_cuda_shared_runner(name, spec, "cuda_sm121", HERE / kernel, HERE / "build", tag)


def _spec(workspace):
    spec = json.loads((HERE / "probe_spec.json").read_text())
    if workspace == "keep":
        return spec
    spec["c_abi"].pop("workspace", None)
    if workspace is not None:
        spec["c_abi"]["workspace"] = workspace
    return spec


def _stateless_shape(spec):
    return dict(spec["shapes"]["verify"])


def case_stateless(out):
    spec = _spec(None)
    res = _compile("probe_stateless", "probe_stateless.cu", spec, "st")
    out["compiled"] = bool(res.get("compiled"))
    out["reason"] = str(res.get("reason"))
    out["spills"] = res.get("spills_bytes")
    out["launch_ws_exported"] = "arena_launch_ws" in bench.generate_cuda_runner_source(
        "probe_stateless", spec, "probe_cuda_launch"
    )
    if not out["compiled"]:
        return
    inputs = bench.generate_inputs_from_spec(spec)
    exec_res = bench.execute_cuda_runner(Path(res["so_path"]), spec, inputs, _stateless_shape(spec), 1, 2)
    out["ok"] = bool(exec_res.get("ok"))
    out["reason"] = str(exec_res.get("reason", "ok"))
    if out["ok"]:
        out["diag"] = float(exec_res["out"][-1])
        out["verify_hash"] = _hash(exec_res["out"].tobytes())


def case_zero(out):
    spec = _spec({"bytes": 0, "alignment": 256})
    res = _compile("probe_zero", "probe_zero.cu", spec, "z")
    out["compiled"] = bool(res.get("compiled"))
    out["reason"] = str(res.get("reason"))
    out["spills"] = res.get("spills_bytes")
    out["launch_ws_exported"] = "arena_launch_ws" in bench.generate_cuda_runner_source(
        "probe_zero", spec, "probe_cuda_launch"
    )
    if not out["compiled"]:
        return
    shape = _stateless_shape(spec)
    out["required"] = bench.cuda_workspace_requirement(spec, shape)["bytes"]
    inputs = bench.generate_inputs_from_spec(spec)
    exec_res = bench.execute_cuda_runner(Path(res["so_path"]), spec, inputs, shape, 1, 2)
    out["ok"] = bool(exec_res.get("ok"))
    out["reason"] = str(exec_res.get("reason", "ok"))
    if out["ok"]:
        out["diag"] = float(exec_res["out"][-1])
        out["verify_hash"] = _hash(exec_res["out"].tobytes())


K_DEFAULT = 41


def _shape(n, scale, k=None):
    """One launch geometry, carrying every scalar the probe challenger declares."""
    return {"n": n, "scale": scale, "k": K_DEFAULT if k is None else k}


def _caller_launch(so, spec, shape, in_ptr, out_ptr, ws_ptr, ws_bytes, stream):
    return bench.execute_cuda_launch_ws(
        Path(so), spec, shape, {"in": in_ptr, "out": out_ptr},
        ws_ptr, ws_bytes, stream,
    )


def _caller_run(so, spec, n, scale, values):
    """One eager caller-owned launch: the caller allocates inputs, scratch and output."""
    shape = _shape(n, scale)
    req = bench.cuda_workspace_requirement(spec, shape)
    in_ptr = _h2d(values)
    out_ptr = _alloc((n + 1) * 4)
    _check(RT.cudaMemset(out_ptr, 0x5A, ctypes.c_size_t((n + 1) * 4)), "poison-out")
    stream = _stream()
    ws, ws_base = _workspace(req, stream)
    res = _caller_launch(so, spec, shape, in_ptr, out_ptr, ws, req["bytes"], stream)
    _check(RT.cudaStreamSynchronize(stream), "caller-sync")
    raw = _d2h(out_ptr, n + 1)
    _check(RT.cudaFreeAsync(ws_base, stream), "freeAsync-ws")
    _check(RT.cudaStreamSynchronize(stream), "sync-after-free")
    _check(RT.cudaStreamDestroy(stream), "streamDestroy")
    return res, raw


def case_arena_owned(out):
    spec = _spec("keep")
    res = _compile("probe_ws", "probe_ws.cu", spec, "ws")
    out["compiled"] = bool(res.get("compiled"))
    out["reason"] = str(res.get("reason"))
    out["spills"] = res.get("spills_bytes")
    if not out["compiled"]:
        return
    shape = _stateless_shape(spec)
    inputs = bench.generate_inputs_from_spec(spec)
    exec_res = bench.execute_cuda_runner(Path(res["so_path"]), spec, inputs, shape, 2, 3)
    out["ok"] = bool(exec_res.get("ok"))
    if not out["ok"]:
        out["reason"] = str(exec_res.get("reason", "verify failed"))
        return
    out["diag"] = float(exec_res["out"][-1])
    out["verify_hash"] = _hash(exec_res["out"].tobytes())
    bench_shape = dict(spec["shapes"]["bench"])
    par_a = bench.execute_cuda_parity(Path(res["so_path"]), spec, bench_shape)
    par_b = bench.execute_cuda_parity(Path(res["so_path"]), spec, bench_shape)
    out["parity_ok"] = bool(par_a.get("ok")) and bool(par_b.get("ok"))
    out["parity_hash"] = str(par_a.get("out_sha256", ""))[:16]
    out["parity_repeat_hash"] = str(par_b.get("out_sha256", ""))[:16]
    out["parity_diag"] = _f32(par_a["raw"][-4:]) if par_a.get("ok") else None
    # Identical inputs, same kernel, caller-owned scratch: must be bit-identical.
    c_res, c_raw = _caller_run(res["so_path"], spec, shape["n"], shape["scale"], inputs["in"])
    out["caller_rc"] = c_res["rc"]
    out["caller_hash"] = _hash(c_raw)
    out["caller_diag"] = _f32(c_raw[-4:])


def case_growth(out):
    spec = _spec("keep")
    res = _compile("probe_ws", "probe_ws.cu", spec, "ws")
    out["compiled"] = bool(res.get("compiled"))
    out["reason"] = str(res.get("reason"))
    if not out["compiled"]:
        return
    small_n, large_n = 4096, 65536
    out["small_bytes"] = bench.cuda_workspace_requirement(spec, _shape(small_n, 0.5))["bytes"]
    out["large_bytes"] = bench.cuda_workspace_requirement(spec, _shape(large_n, 0.5))["bytes"]
    _r, raw_small = _caller_run(res["so_path"], spec, small_n, 0.5, _ramp(small_n, 977, 0.001, -2.0))
    _r, raw_large = _caller_run(res["so_path"], spec, large_n, 0.5, _ramp(large_n, 977, 0.001, -2.0))
    out["small_hash"], out["large_hash"] = _hash(raw_small), _hash(raw_large)
    out["small_diag"], out["large_diag"] = _f32(raw_small[-4:]), _f32(raw_large[-4:])
    par = bench.execute_cuda_parity(Path(res["so_path"]), spec, dict(spec["shapes"]["bench"]))
    out["arena_large_ok"] = bool(par.get("ok"))
    out["arena_large_diag"] = _f32(par["raw"][-4:]) if par.get("ok") else None


def case_capture(out):
    spec = _spec("keep")
    res = _compile("probe_ws", "probe_ws.cu", spec, "ws")
    out["compiled"] = bool(res.get("compiled"))
    out["reason"] = str(res.get("reason"))
    if not out["compiled"]:
        return
    shape = _shape(8192, 0.25)
    values = [round(math.sin(i * 0.013), 6) for i in range(shape["n"])]
    req = bench.cuda_workspace_requirement(spec, shape)
    in_ptr, out_ptr = _h2d(values), _alloc((shape["n"] + 1) * 4)
    _check(RT.cudaMemset(out_ptr, 0x5A, ctypes.c_size_t((shape["n"] + 1) * 4)), "poison-out")
    eager = _stream()
    ws, ws_base = _workspace(req, eager)
    eager_res = _caller_launch(res["so_path"], spec, shape, in_ptr, out_ptr, ws, req["bytes"], eager)
    _check(RT.cudaStreamSynchronize(eager), "eager-sync")
    eager_raw = _d2h(out_ptr, shape["n"] + 1)
    out["eager_rc"] = eager_res["rc"]
    out["eager_hash"] = _hash(eager_raw)
    _check(RT.cudaMemset(out_ptr, 0x5A, ctypes.c_size_t((shape["n"] + 1) * 4)), "reset-out")

    cap = _stream()
    out["begin_capture_err"] = int(RT.cudaStreamBeginCapture(ctypes.c_void_p(cap), ctypes.c_int(CAPTURE_GLOBAL)))
    launch = _caller_launch(res["so_path"], spec, shape, in_ptr, out_ptr, ws, req["bytes"], cap)
    out["launch_rc"] = launch["rc"]
    graph = ctypes.c_void_p()
    end_err = int(RT.cudaStreamEndCapture(cap, ctypes.byref(graph))) if out["begin_capture_err"] == 0 else -1
    out["capture_err"] = end_err
    out["capture_error_text"] = (
        RT.cudaGetErrorString(ctypes.c_int(end_err)).decode("utf-8", "replace") if end_err > 0
        else ("ok" if end_err == 0 else "capture never started")
    )
    out["instantiate_err"] = -1
    replay_raw = b""
    if end_err == 0:
        exec_graph = ctypes.c_void_p()
        inst = int(RT.cudaGraphInstantiateWithFlags(ctypes.byref(exec_graph), graph, ctypes.c_ulonglong(0)))
        out["instantiate_err"] = inst
        if inst == 0:
            for _ in range(3):
                _check(RT.cudaGraphLaunch(exec_graph, cap), "graphLaunch")
            _check(RT.cudaStreamSynchronize(cap), "replay-sync")
            replay_raw = _d2h(out_ptr, shape["n"] + 1)
            RT.cudaGraphExecDestroy(exec_graph)
        RT.cudaGraphDestroy(graph)
    out["replay_hash"] = _hash(replay_raw)
    out["replay_diag"] = _f32(replay_raw[-4:]) if replay_raw else None
    # Control, so the clean capture above is not vacuous: a plain cudaMalloc performed while
    # capturing is a prohibited operation and must blow the capture up. The launch contract
    # passing capture therefore really does mean "no allocation, copy, event or sync".
    ctl = _stream()
    out["ctl_begin_err"] = int(RT.cudaStreamBeginCapture(ctypes.c_void_p(ctl), ctypes.c_int(CAPTURE_GLOBAL)))
    stray = ctypes.c_void_p()
    out["ctl_malloc_err"] = int(RT.cudaMalloc(ctypes.byref(stray), ctypes.c_size_t(1 << 20)))
    ctl_graph = ctypes.c_void_p()
    ctl_end = int(RT.cudaStreamEndCapture(ctl, ctypes.byref(ctl_graph))) if out["ctl_begin_err"] == 0 else -1
    out["ctl_capture_err"] = ctl_end
    out["ctl_error_text"] = (
        RT.cudaGetErrorString(ctypes.c_int(ctl_end)).decode("utf-8", "replace") if ctl_end > 0
        else ("capture survived" if ctl_end == 0 else "capture never started")
    )
    if ctl_end == 0 and ctl_graph:
        RT.cudaGraphDestroy(ctl_graph)
    if out["ctl_malloc_err"] == 0 and stray:
        RT.cudaFree(stray)
    _check(RT.cudaFreeAsync(ws_base, eager), "freeAsync-ws")
    _check(RT.cudaStreamSynchronize(eager), "final-sync")
    for s in (eager, cap):
        _check(RT.cudaStreamSynchronize(s), "pre-destroy-sync")
        _check(RT.cudaStreamDestroy(s), "destroy")


def case_insufficient(out):
    spec = _spec("keep")
    res = _compile("probe_ws", "probe_ws.cu", spec, "ws")
    out["compiled"] = bool(res.get("compiled"))
    out["reason"] = str(res.get("reason"))
    if not out["compiled"]:
        return
    shape = _shape(4096, 0.5)
    req = bench.cuda_workspace_requirement(spec, shape)
    in_ptr, out_ptr = _h2d(_ramp(shape["n"], 977, 0.001, -2.0)), _alloc((shape["n"] + 1) * 4)
    _check(RT.cudaMemset(out_ptr, 0x5A, ctypes.c_size_t((shape["n"] + 1) * 4)), "poison-out")
    stream = _stream()
    ws, ws_base = _workspace(req, stream)
    short = _caller_launch(res["so_path"], spec, shape, in_ptr, out_ptr, ws, req["bytes"] - 4, stream)
    out["short_rc"], out["short_reason"] = short["rc"], short["reason"]
    null = bench.execute_cuda_launch_ws(
        Path(res["so_path"]), spec, shape, {"in": in_ptr, "out": out_ptr}, 0, req["bytes"], stream
    )
    out["null_rc"], out["null_reason"] = null["rc"], null["reason"]
    out["refused_untouched"] = _d2h(out_ptr, shape["n"] + 1)[:40] == b"\x5a" * 40
    exact = _caller_launch(res["so_path"], spec, shape, in_ptr, out_ptr, ws, req["bytes"], stream)
    _check(RT.cudaStreamSynchronize(stream), "exact-sync")
    out["exact_rc"] = exact["rc"]
    out["exact_diag"] = _f32(_d2h(out_ptr, shape["n"] + 1)[-4:])
    _check(RT.cudaFreeAsync(ws_base, stream), "freeAsync-ws")
    _check(RT.cudaStreamSynchronize(stream), "final-sync")
    _check(RT.cudaStreamDestroy(stream), "destroy")


def case_two_streams(out):
    spec = _spec("keep")
    res = _compile("probe_ws", "probe_ws.cu", spec, "ws")
    out["compiled"] = bool(res.get("compiled"))
    out["reason"] = str(res.get("reason"))
    if not out["compiled"]:
        return
    n = 16384
    values = _ramp(n, 512, 0.00091, -1.5)
    shape_a, shape_b = _shape(n, 0.5), _shape(n, -0.25)
    req_a = bench.cuda_workspace_requirement(spec, shape_a)
    req_b = bench.cuda_workspace_requirement(spec, shape_b)
    in_ptr = _h2d(values)
    out_a, out_b = _alloc((n + 1) * 4), _alloc((n + 1) * 4)
    _check(RT.cudaMemset(out_a, 0x5A, ctypes.c_size_t((n + 1) * 4)), "poison-a")
    _check(RT.cudaMemset(out_b, 0x5A, ctypes.c_size_t((n + 1) * 4)), "poison-b")
    sa, sb = _stream(), _stream()
    ws_a, base_a = _workspace(req_a, sa, 0xFF)
    ws_b, base_b = _workspace(req_b, sb, 0x11)
    out["ws_distinct"] = ws_a != ws_b
    ra = _caller_launch(res["so_path"], spec, shape_a, in_ptr, out_a, ws_a, req_a["bytes"], sa)
    rb = _caller_launch(res["so_path"], spec, shape_b, in_ptr, out_b, ws_b, req_b["bytes"], sb)
    _check(RT.cudaStreamSynchronize(sa), "sync-a")
    _check(RT.cudaStreamSynchronize(sb), "sync-b")
    raw_a, raw_b = _d2h(out_a, n + 1), _d2h(out_b, n + 1)
    out["rc"] = [ra["rc"], rb["rc"]]
    out["concurrent_hash_a"], out["concurrent_hash_b"] = _hash(raw_a), _hash(raw_b)
    out["diag"] = [_f32(raw_a[-4:]), _f32(raw_b[-4:])]
    # The same work run by one owner at a time is the isolation baseline.
    serial = _stream()
    ws_s, base_s = _workspace(req_a, serial)
    _caller_launch(res["so_path"], spec, shape_a, in_ptr, out_a, ws_s, req_a["bytes"], serial)
    _check(RT.cudaStreamSynchronize(serial), "serial-a-sync")
    out["serial_hash_a"] = _hash(_d2h(out_a, n + 1))
    _caller_launch(res["so_path"], spec, shape_b, in_ptr, out_b, ws_s, req_b["bytes"], serial)
    _check(RT.cudaStreamSynchronize(serial), "serial-b-sync")
    out["serial_hash_b"] = _hash(_d2h(out_b, n + 1))
    _check(RT.cudaFreeAsync(base_a, sa), "free-a")
    _check(RT.cudaFreeAsync(base_b, sb), "free-b")
    _check(RT.cudaFreeAsync(base_s, serial), "free-serial")
    for s in (sa, sb, serial):
        _check(RT.cudaStreamSynchronize(s), "pre-destroy-sync")
        _check(RT.cudaStreamDestroy(s), "destroy")


def case_release_order(out):
    spec = _spec("keep")
    res = _compile("probe_ws", "probe_ws.cu", spec, "ws")
    out["compiled"] = bool(res.get("compiled"))
    out["reason"] = str(res.get("reason"))
    if not out["compiled"]:
        return
    n = 1 << 20
    shape = _shape(n, 0.5)
    req = bench.cuda_workspace_requirement(spec, shape)
    in_ptr, out_ptr = _h2d(_ramp(n, 4093, 0.00037, -1.9)), _alloc((n + 1) * 4)
    _check(RT.cudaMemset(out_ptr, 0x5A, ctypes.c_size_t((n + 1) * 4)), "poison-out")
    worker, other = _stream(), _stream()
    ws, ws_base = _workspace(req, worker)
    order = _caller_launch(res["so_path"], spec, shape, in_ptr, out_ptr, ws, req["bytes"], worker)
    out["rc"] = order["rc"]
    # Release while the launch is still in flight, then hand the recycled block to another
    # stream and scribble over it: releasing after the stream consumed the scratch means
    # the in-flight launch still reads its own data.
    _check(RT.cudaFreeAsync(ws_base, worker), "freeAsync")
    ws2, base2 = _workspace(req, other, 0xAA)
    _check(RT.cudaStreamSynchronize(worker), "worker-sync")
    _check(RT.cudaStreamSynchronize(other), "other-sync")
    raw = _d2h(out_ptr, n + 1)
    out["hash"] = _hash(raw)
    out["recycled"] = base2 == ws_base
    out["diag"] = _f32(raw[-4:])
    _check(RT.cudaMemset(out_ptr, 0x5A, ctypes.c_size_t((n + 1) * 4)), "reset-out")
    base_addr, base_ptr = _workspace(req, worker)
    _caller_launch(res["so_path"], spec, shape, in_ptr, out_ptr, base_addr, req["bytes"], worker)
    _check(RT.cudaStreamSynchronize(worker), "baseline-sync")
    out["serial_hash"] = _hash(_d2h(out_ptr, n + 1))
    _check(RT.cudaFreeAsync(base_ptr, worker), "freeAsync-base")
    _check(RT.cudaFreeAsync(base2, other), "freeAsync-ws2")
    for s in (worker, other):
        _check(RT.cudaStreamSynchronize(s), "final-sync")
        _check(RT.cudaStreamDestroy(s), "destroy")


def _variant(tag, workspace):
    """Compile a challenger that declares one particular workspace contract."""
    spec = _spec(workspace)
    res = _compile("probe_" + tag, "probe_ws.cu", spec, tag)
    if not res.get("compiled"):
        raise RuntimeError("fixture %s did not compile: %s" % (tag, res.get("reason")))
    return str(res["so_path"]), spec


def _still_poisoned(out_ptr, n):
    """Whether the output buffer is still untouched, reading no further than it was sized."""
    words = min(8, n + 1)
    return _d2h(out_ptr, words) == b"\x5a" * (4 * words)


def _refusal(so, spec, shape, ws_addr, ws_bytes):
    """One caller-side attempt against poisoned buffers, exactly as a runtime caller would make it."""
    n = shape["n"]
    in_ptr, out_ptr = _h2d(_ramp(n, 977, 0.001, -2.0)), _alloc((n + 1) * 4)
    _check(RT.cudaMemset(out_ptr, 0x5A, ctypes.c_size_t((n + 1) * 4)), "poison-out")
    stream = _stream()
    res = _caller_launch(so, spec, shape, in_ptr, out_ptr, ws_addr, ws_bytes, stream)
    _check(RT.cudaStreamSynchronize(stream), "refusal-sync")
    facts = {
        "rc": res["rc"],
        "insufficient": res["insufficient"],
        "invalid": res["invalid"],
        "untouched": _still_poisoned(out_ptr, n),
        "reason": str(res["reason"])[:180],
        "python": str(res["requirement_fault"])[:180],
    }
    _check(RT.cudaStreamDestroy(stream), "refusal-destroy")
    return facts


def _arena_failure(so, spec, shape):
    """Arena-owned attempt with a geometry the declaration cannot serve."""
    inputs = bench.generate_inputs_from_spec(spec, shape)
    exec_res = bench.execute_cuda_runner(Path(so), spec, inputs, shape, 1, 1)
    par = bench.execute_cuda_parity(Path(so), spec, shape)
    return {
        "ok": bool(exec_res.get("ok")),
        "timed": "bench_gpu_us" in exec_res,
        "reason": str(exec_res.get("reason", ""))[:180],
        "parity_ok": bool(par.get("ok")),
    }


def _rejected_attempt(so, spec, shape, ws_addr, ws_bytes):
    """A malformed caller argument must be caught before anything reaches the challenger."""
    n = shape["n"]
    in_ptr, out_ptr = _h2d(_ramp(n, 977, 0.001, -2.0)), _alloc((n + 1) * 4)
    _check(RT.cudaMemset(out_ptr, 0x5A, ctypes.c_size_t((n + 1) * 4)), "poison-out")
    stream = _stream()
    try:
        res = _caller_launch(so, spec, shape, in_ptr, out_ptr, ws_addr, ws_bytes, stream)
        fault, rc = "", res["rc"]
    except RuntimeError as exc:
        fault, rc = str(exc)[:160], -1
    _check(RT.cudaStreamSynchronize(stream), "guarded-sync")
    facts = {"fault": fault, "rc": rc, "untouched": _still_poisoned(out_ptr, n)}
    _check(RT.cudaStreamDestroy(stream), "guarded-destroy")
    return facts


def case_violations(out):
    """Every way a caller or a geometry can break the contract: refused, never launched."""
    so, spec = _variant("ws", "keep")
    ov_so, ov_spec = _variant("ov", {"bytes": "k * k * 16", "alignment": 256})
    ng_so, ng_spec = _variant("ng", {"bytes": "k - 4194304", "alignment": 256})
    zd_so, zd_spec = _variant("zd", {"bytes": "n / (k - k)", "alignment": 64})

    shape = _shape(4096, 0.5)
    req = bench.cuda_workspace_requirement(spec, shape)
    block = _alloc(req["bytes"] + 4 * req["alignment"])
    aligned = ((block + req["alignment"] - 1) // req["alignment"]) * req["alignment"]

    # One pointer satisfies the declaration; every offset below the alignment must not.
    out["aligned_ok"] = _refusal(so, spec, shape, aligned, req["bytes"])
    out["offset1"] = _refusal(so, spec, shape, aligned + 1, req["bytes"] + 64)
    out["offset16"] = _refusal(so, spec, shape, aligned + 16, req["bytes"] + 64)

    # A byte count that is huge but representable is an ordinary capacity refusal.
    big = _shape(4096, 0.5, k=65536)
    out["huge_python_bytes"] = bench.cuda_workspace_requirement(ov_spec, big)["bytes"]
    out["huge_need"] = _refusal(ov_so, ov_spec, big, aligned, 4096)

    # A byte count that cannot be represented is a contract fault on both sides of the
    # boundary, and neither side may hand the wrapped value to a kernel.
    over = _shape(4096, 0.5, k=1 << 30)
    out["overflow_python_raised"] = False
    try:
        bench.cuda_workspace_requirement(ov_spec, over)
    except RuntimeError as exc:
        out["overflow_python_raised"] = True
        out["overflow_python_text"] = str(exc)[:180]
    out["overflow_need"] = _refusal(ov_so, ov_spec, over, aligned, 4096)
    out["overflow_arena"] = _arena_failure(ov_so, ov_spec, over)

    neg = _shape(4096, 0.5, k=1)
    out["negative_need"] = _refusal(ng_so, ng_spec, neg, aligned, 4096)
    out["negative_arena"] = _arena_failure(ng_so, ng_spec, neg)

    zdiv = _shape(4096, 0.5, k=7)
    out["zerodivisor_need"] = _refusal(zd_so, zd_spec, zdiv, aligned, 4096)
    out["zerodivisor_arena"] = _arena_failure(zd_so, zd_spec, zdiv)

    # Negation folded into a product: it needs one temporary per operation, not one per node.
    ne_so, ne_spec = _variant("ne", {"bytes": "n * (-n + 4)", "alignment": 256})
    tiny = _shape(1, 0.5)
    out["negexpr_python_bytes"] = bench.cuda_workspace_requirement(ne_spec, tiny)["bytes"]
    out["negexpr_need"] = _refusal(ne_so, ne_spec, tiny, aligned, 4096)

    # The largest negative value divided by -1: refused before the division, not after it.
    md_so, md_spec = _variant("md", {"bytes": "(0 - 9223372036854775807 - n) / (0 - n)", "alignment": 256})
    out["mindiv_need"] = _refusal(md_so, md_spec, tiny, aligned, 4096)
    out["mindiv_arena"] = _arena_failure(md_so, md_spec, tiny)

    # A caller argument that ctypes would happily wrap into a plausible 64-bit value is a
    # caller bug, caught here rather than presented to the challenger as a satisfied contract.
    out["negative_capacity"] = _rejected_attempt(so, spec, shape, aligned, -1)
    out["wrapped_capacity"] = _rejected_attempt(so, spec, shape, aligned, 2 ** 64)
    out["fractional_capacity"] = _rejected_attempt(so, spec, shape, aligned, 4096.5)
    out["negative_pointer"] = _rejected_attempt(so, spec, shape, -1, req["bytes"] + 4096)

    _check(RT.cudaFree(block), "free-probe-block")
    out["survived"] = True


def case_alloc_failure(out):
    spec = _spec("keep")
    spec["c_abi"]["workspace"] = {"bytes": "n * 4 + 1125899906842624", "alignment": 256}  # 1 PiB
    res = _compile("probe_ws", "probe_ws.cu", spec, "ws_oom")
    out["compiled"] = bool(res.get("compiled"))
    out["reason"] = str(res.get("reason"))
    if not out["compiled"]:
        return
    shape = _stateless_shape(spec)
    inputs = bench.generate_inputs_from_spec(spec)
    out["required"] = bench.cuda_workspace_requirement(spec, shape)["bytes"]
    exec_res = bench.execute_cuda_runner(Path(res["so_path"]), spec, inputs, shape, 1, 1)
    out["ok"] = bool(exec_res.get("ok"))
    out["timed"] = "bench_gpu_us" in exec_res
    out["failure_reason"] = str(exec_res.get("reason", ""))[:200]
    par = bench.execute_cuda_parity(Path(res["so_path"]), spec, shape)
    out["parity_oom"] = bool(par.get("oom"))
    out["parity_ok"] = bool(par.get("ok"))
    out["parity_reason"] = str(par.get("reason", ""))[:200]


CASES = (
    "stateless", "zero", "arena_owned", "growth", "capture",
    "insufficient", "two_streams", "release_order", "violations", "alloc_failure",
)


def main():
    for name in (sys.argv[1:] or CASES):
        facts = {}
        # Cases that trigger errors on purpose (the capture control) must not leave that
        # state behind for the next case's launch status.
        int(RT.cudaGetLastError())
        globals()["case_" + name](facts)
        facts["cuda_errors"] = list(ERRORS)
        del ERRORS[:]
        print("WSRESULT " + json.dumps({"case": name, "facts": facts}), flush=True)


if __name__ == "__main__":
    main()
'''


# --------------------------------------------------------------------------- hardware


class TestWorkspaceContractSM121(unittest.TestCase):
    """Real SM121 evidence through bench.py's public API; never a silent skip."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.host = os.environ.get("ARENA_GPU_HOST", "").strip()
        cls.local_cuda = bool(shutil.which("nvcc"))
        if not cls.host and not cls.local_cuda:
            message = (
                "no CUDA host available: set ARENA_GPU_HOST or run on a host with nvcc"
                if ARENA_STRICT
                else "Set ARENA_GPU_HOST (or run on a CUDA host) for the SM121 workspace cases"
            )
            if ARENA_STRICT:
                raise cls.failureException(message)
            raise unittest.SkipTest(message)
        cls.scratch = Path(tempfile.mkdtemp(prefix="arena_ws_contract_"))
        (cls.scratch / "scripts").mkdir()
        (cls.scratch / "build").mkdir()
        shutil.copy2(SCRIPTS / "bench.py", cls.scratch / "scripts" / "bench.py")
        for name, text in _FIXTURES.items():
            (cls.scratch / name).write_text(text, encoding="utf-8")
        (cls.scratch / "ws_driver.py").write_text(_DRIVER, encoding="utf-8")
        (cls.scratch / "probe_spec.json").write_text(
            json.dumps(_probe_spec({"bytes": "n * 4", "alignment": 256})), encoding="utf-8"
        )
        cls.facts = cls._run_driver()
        missing = [name for name in CASE_NAMES if name not in cls.facts]
        if missing:
            raise cls.failureException(
                f"driver produced no result for {missing}; output tail:\n{cls.driver_output[-4000:]}"
            )

    @classmethod
    def tearDownClass(cls) -> None:
        scratch = getattr(cls, "scratch", None)
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)

    @classmethod
    def _run_driver(cls) -> dict[str, dict[str, Any]]:
        env = dict(os.environ, ARENA_STRICT_PTX="1")
        if cls.local_cuda:
            cmd = [sys.executable, str(cls.scratch / "ws_driver.py")]
            proc = subprocess.run(
                cmd, cwd=str(cls.scratch), capture_output=True, text=True, env=env, timeout=3600
            )
        else:
            remote = f"/tmp/{REMOTE_PREFIX}_{os.getpid()}"
            subprocess.run(["ssh", cls.host, f"mkdir -p {remote}"], check=True, capture_output=True, text=True)
            subprocess.run(
                ["rsync", "-az", f"{cls.scratch}/", f"{cls.host}:{remote}/"],
                check=True, capture_output=True, text=True,
            )
            inner = (
                f"cd {remote} && PATH=/usr/local/cuda/bin:$PATH "
                f"LD_LIBRARY_PATH=/usr/local/cuda/lib64:${{LD_LIBRARY_PATH:-}} "
                f"ARENA_STRICT_PTX=1 python3 ws_driver.py"
            )
            try:
                proc = subprocess.run(
                    ["ssh", cls.host, inner], capture_output=True, text=True, env=env, timeout=3600
                )
            finally:
                subprocess.run(["ssh", cls.host, f"rm -rf {remote}"], capture_output=True, text=True)
        cls.driver_returncode = proc.returncode
        cls.driver_output = proc.stdout + proc.stderr
        results: dict[str, dict[str, Any]] = {}
        for line in proc.stdout.splitlines():
            if line.startswith("WSRESULT "):
                payload = json.loads(line[len("WSRESULT "):])
                results[payload["case"]] = payload["facts"]
        return results

    def _facts(self, case: str) -> dict[str, Any]:
        facts = self.facts[case]
        self.assertEqual(facts.get("cuda_errors"), [], msg=f"{case} hit CUDA runtime errors")
        return facts

    def test_stateless_challenger_keeps_the_old_abi(self) -> None:
        f = self._facts("stateless")
        self.assertTrue(f["compiled"], msg=f.get("reason"))
        self.assertEqual(f["spills"], 0, msg="ARENA_STRICT_PTX: stateless fixture spilled")
        self.assertTrue(f["ok"], msg=str(f))
        self.assertFalse(f["launch_ws_exported"], msg="a stateless challenger must not export a workspace entry")
        self.assertEqual(f["diag"], -1.0, msg="a stateless challenger must not receive scratch")

    def test_zero_workspace_allocates_nothing_and_matches_stateless_bits(self) -> None:
        stateless = self._facts("stateless")
        f = self._facts("zero")
        self.assertTrue(f["compiled"], msg=f.get("reason"))
        self.assertEqual(f["spills"], 0, msg="ARENA_STRICT_PTX: zero-workspace fixture spilled")
        self.assertTrue(f["ok"], msg=str(f))
        self.assertEqual(f["required"], 0)
        self.assertTrue(f["launch_ws_exported"], msg="a declaring challenger must export the launch contract")
        self.assertEqual(f["diag"], -1.0, msg="a declared zero-byte workspace must hand the kernel nullptr")
        self.assertEqual(
            f["verify_hash"], stateless["verify_hash"],
            msg="zero-workspace and stateless challengers must be bit-identical on identical inputs",
        )

    def test_arena_owned_scratch_matches_caller_owned_bits(self) -> None:
        f = self._facts("arena_owned")
        self.assertTrue(f["compiled"], msg=f.get("reason"))
        self.assertEqual(f["spills"], 0, msg="ARENA_STRICT_PTX: workspace challenger spilled")
        self.assertTrue(f["ok"], msg=str(f))
        self.assertEqual(f["diag"], 0.0, msg="arena-owned scratch is not alignment-conformant")
        self.assertEqual(f["caller_rc"], 0, msg=f"caller-owned launch rejected: {f.get('caller_rc')}")
        self.assertEqual(f["caller_diag"], 0.0, msg="caller-owned scratch is not alignment-conformant")
        self.assertEqual(
            f["verify_hash"], f["caller_hash"],
            msg="arena-owned and caller-owned scratch must be bit-identical on identical inputs",
        )
        self.assertTrue(f["parity_ok"], msg="parity replay of the timing shape must succeed")
        self.assertEqual(f["parity_diag"], 0.0, msg="parity replay received misaligned scratch")
        self.assertEqual(
            f["parity_hash"], f["parity_repeat_hash"],
            msg="two parity replays of the same geometry must be bit-identical",
        )

    def test_capacity_growth_is_honoured_by_both_owners(self) -> None:
        f = self._facts("growth")
        self.assertEqual(f["large_bytes"], 16 * f["small_bytes"])
        self.assertEqual(f["small_diag"], 0.0)
        self.assertEqual(f["large_diag"], 0.0, msg="the 16x scratch was not handed over aligned")
        self.assertNotEqual(f["small_hash"], f["large_hash"], msg="the two geometries were not distinct runs")
        self.assertTrue(f["arena_large_ok"], msg="the 16x geometry failed on the arena-owned path")
        self.assertEqual(f["arena_large_diag"], 0.0, msg="the 16x arena-owned scratch was misaligned")

    def test_graph_capture_replay_matches_eager_bits(self) -> None:
        f = self._facts("capture")
        self.assertEqual(f["begin_capture_err"], 0, msg=f.get("capture_error_text"))
        self.assertEqual(f["launch_rc"], 0, msg="an adequately sized caller workspace must be accepted")
        # Global capture is invalidated by any allocation, copy, event or synchronisation
        # performed while capturing, so a clean capture plus a replayable graph is the proof
        # the launch contract brings nothing of its own into the caller's graph.
        self.assertEqual(f["capture_err"], 0, msg=f"capture rejected the launch contract: {f}")
        self.assertEqual(f["instantiate_err"], 0, msg="graph instantiation failed")
        self.assertEqual(f["replay_diag"], 0.0, msg="captured replay received a misaligned workspace")
        self.assertEqual(
            f["replay_hash"], f["eager_hash"],
            msg="three graph replays must reproduce the eager launch bit-for-bit",
        )

    def test_capture_control_rejects_allocation_inside_the_capture(self) -> None:
        f = self._facts("capture")
        self.assertEqual(f["ctl_begin_err"], 0, msg="control capture could not start")
        self.assertNotEqual(
            f["ctl_capture_err"], 0,
            msg=f"a cudaMalloc inside the capture must invalidate it, so the clean "
                f"contract capture would prove nothing: {f.get('ctl_error_text')}",
        )

    def test_insufficient_workspace_is_refused_without_launching(self) -> None:
        f = self._facts("insufficient")
        self.assertEqual(f["short_rc"], bench.WORKSPACE_INSUFFICIENT_RC, msg=f.get("short_reason"))
        self.assertEqual(f["null_rc"], bench.WORKSPACE_INSUFFICIENT_RC, msg=f"null scratch: {f.get('null_reason')}")
        self.assertTrue(f["refused_untouched"], msg="a refused launch must leave the output buffer untouched")
        self.assertIn("required", f["short_reason"].lower())
        self.assertEqual(f["exact_rc"], 0, msg="the declared size must be accepted")
        self.assertEqual(f["exact_diag"], 0.0)

    def test_two_concurrent_streams_keep_owners_isolated(self) -> None:
        f = self._facts("two_streams")
        self.assertTrue(f["ws_distinct"], msg="two owners must not be handed the same scratch")
        self.assertEqual(f["rc"], [0, 0])
        self.assertEqual(f["diag"], [0.0, 0.0])
        self.assertEqual(f["concurrent_hash_a"], f["serial_hash_a"], msg="owner A saw cross-stream interference")
        self.assertEqual(f["concurrent_hash_b"], f["serial_hash_b"], msg="owner B saw cross-stream interference")
        self.assertNotEqual(f["concurrent_hash_a"], f["concurrent_hash_b"], msg="the two owners must differ")

    def test_scratch_misaligned_by_any_offset_is_refused(self) -> None:
        f = self._facts("violations")
        self.assertEqual(f["aligned_ok"]["rc"], 0, msg=f["aligned_ok"]["reason"])
        self.assertFalse(f["aligned_ok"]["untouched"], msg="the correctly aligned scratch must have been used")
        for key in ("offset1", "offset16"):
            v = f[key]
            self.assertEqual(v["rc"], bench.WORKSPACE_INSUFFICIENT_RC, msg=f"{key}: {v['reason']}")
            self.assertTrue(v["insufficient"], msg=f"{key}: {v}")
            self.assertTrue(v["untouched"], msg=f"{key}: a refused launch must leave the output buffer alone")
            self.assertIn("alignment", v["reason"].lower(), msg=f"{key}: {v['reason']}")

    def test_unrepresentable_byte_count_is_a_fault_on_both_sides_of_the_boundary(self) -> None:
        f = self._facts("violations")
        self.assertGreater(f["huge_python_bytes"], 1 << 30, msg="the huge geometry stopped being absurd")
        self.assertLess(f["huge_python_bytes"], 1 << 62, msg="the huge geometry must stay representable")
        self.assertEqual(f["huge_need"]["python"], "", msg="a huge value is still representable")
        self.assertEqual(f["huge_need"]["rc"], bench.WORKSPACE_INSUFFICIENT_RC, msg=f["huge_need"])
        self.assertTrue(f["huge_need"]["untouched"], msg="a capacity refusal must not launch")
        self.assertTrue(f["overflow_python_raised"], msg=f"Python sized the overflow: {f['overflow_python_text']}")
        self.assertTrue(f["overflow_need"]["invalid"], msg=f["overflow_need"])
        self.assertEqual(f["overflow_need"]["rc"], bench.WORKSPACE_INVALID_RC, msg=f["overflow_need"])
        self.assertTrue(f["overflow_need"]["untouched"], msg="the wrapped capacity must never reach a kernel")
        for key in ("overflow_arena", "negative_arena", "zerodivisor_arena"):
            v = f[key]
            self.assertFalse(v["ok"], msg=f"{key} must not be certified: {v}")
            self.assertFalse(v["timed"], msg=f"{key} must not yield a timing")
            self.assertFalse(v["parity_ok"], msg=f"{key} parity must not certify")
            self.assertIn("workspaceRange", v["reason"], msg=f"{key}: {v['reason']}")

    def test_negative_and_zero_divisor_geometries_never_reach_the_kernel(self) -> None:
        f = self._facts("violations")
        for key in ("negative_need", "zerodivisor_need"):
            v = f[key]
            self.assertEqual(v["rc"], bench.WORKSPACE_INVALID_RC, msg=f"{key}: {v['reason']}")
            self.assertTrue(v["untouched"], msg=f"{key}: the kernel must not have run")
        self.assertTrue(f["survived"], msg="a zero divisor must not take the host process down")

    def test_negation_folding_and_min_division_survive_checked_evaluation(self) -> None:
        f = self._facts("violations")
        self.assertEqual(f["negexpr_python_bytes"], 3, msg="n * (-n + 4) at n=1 is three bytes")
        self.assertEqual(f["negexpr_need"]["rc"], 0, msg=f"negation folded into a product was refused: {f['negexpr_need']}")
        self.assertFalse(f["negexpr_need"]["untouched"], msg="the accepted launch must have run")
        self.assertEqual(f["mindiv_need"]["rc"], bench.WORKSPACE_INVALID_RC, msg=f["mindiv_need"])
        self.assertTrue(f["mindiv_need"]["untouched"], msg="MIN / -1 must be refused, never divided")
        v = f["mindiv_arena"]
        self.assertFalse(v["ok"] or v["timed"] or v["parity_ok"], msg=str(v))
        self.assertIn("workspaceRange", v["reason"], msg=v["reason"])

    def test_caller_handles_that_would_wrap_are_caught_before_dispatch(self) -> None:
        f = self._facts("violations")
        for key, field in (
            ("negative_capacity", "workspace_bytes"),
            ("wrapped_capacity", "workspace_bytes"),
            ("fractional_capacity", "workspace_bytes"),
            ("negative_pointer", "workspace_ptr"),
        ):
            v = f[key]
            self.assertIn(field, v["fault"], msg=f"{key}: {v}")
            self.assertEqual(v["rc"], -1, msg=f"{key}: nothing may be dispatched: {v}")
            self.assertTrue(v["untouched"], msg=f"{key}: a wrapped handle must never reach the kernel")

    def test_release_after_stream_completion_keeps_in_flight_work_intact(self) -> None:
        f = self._facts("release_order")
        self.assertEqual(f["rc"], 0)
        self.assertEqual(f["diag"], 0.0)
        self.assertEqual(
            f["hash"], f["serial_hash"],
            msg="scratch released while a launch was in flight corrupted that launch",
        )

    def test_workspace_allocation_failure_is_reported_not_certified(self) -> None:
        f = self._facts("alloc_failure")
        self.assertTrue(f["compiled"], msg=f.get("reason"))
        self.assertGreater(f["required"], 1024 ** 5)
        self.assertFalse(f["ok"])
        self.assertFalse(f["timed"], msg="an allocation failure must never yield a timing")
        self.assertIn("workspaceAlloc", f["failure_reason"], msg=f["failure_reason"])
        self.assertTrue(f["parity_oom"], msg=f["parity_reason"])
        self.assertFalse(f["parity_ok"])
        self.assertNotIn("IllegalAddress", f["failure_reason"] + f["parity_reason"])


if __name__ == "__main__":
    unittest.main()
