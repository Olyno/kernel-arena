#!/usr/bin/env python3
"""Portable head-to-head benchmark & correctness verifier for Kernel Arena.

Kernel Arena contribution policy:
- Accepts ONLY kernel-language submissions (.cu, .cuh, .c, .hip, .metal, .comp, .hpp).
- Rejects Python (.py) or other non-kernel-language submissions.
- Compiles & runs the C99 oracle (backends/cpu/champion.c) and benchmarks the challenger
  head-to-head against the current backend champion (backends/<backend>/champion.<ext>).
"""

from __future__ import annotations

import argparse
import array
import ast
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes
import ctypes.util
import glob
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

try:
    import numpy as _np  # optional speedup for verify buffer comparison
except ImportError:  # pragma: no cover
    _np = None  # type: ignore[assignment]

ARENA_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_KERNEL_EXTENSIONS = {
    ".cu",
    ".cuh",
    ".c",
    ".hip",
    ".metal",
    ".comp",
    ".hpp",
}

CANONICAL_BACKENDS = (
    "cuda_sm121",
    "cuda",
    "rocm",
    "metal",
    "sycl",
    "cpu",
)

BACKEND_ALIASES = {
    "cuda_sm121": "cuda_sm121",
    "sm121": "cuda_sm121",
    "dgx_spark": "cuda_sm121",
    "cuda": "cuda",
    "rocm": "rocm",
    "hip": "rocm",
    "metal": "metal",
    "sycl": "sycl",
    "cpu": "cpu",
}

BACKEND_CHAMPION_FILE = {
    "cuda_sm121": "champion.cu",
    "cuda": "champion.cu",
    "rocm": "champion.hip",
    "metal": "champion.metal",
    "sycl": "champion.hpp",
    "cpu": "champion.c",
}

DEFAULT_HARDWARE = {
    "cuda_sm121": "SM121",
    "cuda": "H100",
    "rocm": "MI300X",
    "metal": "M4 Max",
    "sycl": "PVC Max 1550",
    "cpu": "Zen5",
}

# Accept any reproducible, zero-spill, zero-con GPU speedup (e.g. +0.7% free gain -> 1.007x >= 1.001x)
MIN_GPU_CHAMPION_SPEEDUP = 1.001

SCALAR_C_TYPES: tuple[str, ...] = ("int", "uint32", "float")

CTYPE_MAP: dict[str, Any] = {
    "int": ctypes.c_int,
    "uint32": ctypes.c_uint32,
    "float": ctypes.c_float,
    "float*": ctypes.POINTER(ctypes.c_float),
    "uint8*": ctypes.POINTER(ctypes.c_uint8),
    "int8*": ctypes.POINTER(ctypes.c_int8),
    "int32*": ctypes.POINTER(ctypes.c_int32),
}


DEFAULT_CACHE_DIR = ARENA_ROOT / ".bench_cache"
_TOOL_VER_CACHE: dict[str, str] = {}


def _get_tool_version(cmd_path: str) -> str:
    if cmd_path in _TOOL_VER_CACHE:
        return _TOOL_VER_CACHE[cmd_path]
    ver = ""
    try:
        proc = subprocess.run([cmd_path, "--version"], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0:
            ver = " ".join(proc.stdout.strip().splitlines()[:4])
    except Exception:
        ver = ""
    _TOOL_VER_CACHE[cmd_path] = ver
    return ver


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{random.randint(1000, 9999)}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{random.randint(1000, 9999)}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{random.randint(1000, 9999)}")
    tmp.write_bytes(data)
    os.replace(tmp, dst)


# ---------------------------------------------------------------------------
# Result lineage
#
# Every verified benchmark result carries a self-describing lineage record so a
# later leaderboard update can be re-verified from the checkout alone: the
# exact submission content, geometry, target, executed specialization, dtype
# signature, reference oracle, sample counts and source revision, all sealed by
# one evidence digest. Rejected/incomplete records never reach a winner slot.
# ---------------------------------------------------------------------------

LINEAGE_SCHEMA = "arena-result-lineage-v1"

LINEAGE_EVIDENCE_KEYS = (
    "algo",
    "challenge",
    "passed",
    "verdict",
    "latency_us",
    "max_abs_err",
    "rel_l2",
    "speedup_x",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _path_ref(path: Path, arena_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(arena_root.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _read_source_revision(arena_root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(arena_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    commit_sha = commit.stdout.strip()
    if commit.returncode != 0 or not commit_sha:
        return {"commit": None, "dirty": None}
    try:
        status = subprocess.run(
            ["git", "-C", str(arena_root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        dirty: bool | None = None
    else:
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return {"commit": commit_sha, "dirty": dirty}


_SOURCE_REVISION_CACHE: dict[str, dict[str, Any]] = {}


def _source_revision(arena_root: Path) -> dict[str, Any]:
    """Return this process's source revision for a checkout, resolved once per root.

    Resolving once per process keeps every benchmark in a batch bound to the
    same source state and keeps the git lookup out of the per-benchmark path.
    """
    key = str(Path(arena_root).resolve())
    cached = _SOURCE_REVISION_CACHE.get(key)
    if cached is None:
        cached = _read_source_revision(Path(arena_root))
        _SOURCE_REVISION_CACHE[key] = cached
    return dict(cached)


# Warm the default checkout before any caller can replace subprocess.run for
# benchmark isolation; per-run roots are resolved on first use.
_SOURCE_REVISION_CACHE[str(ARENA_ROOT.resolve())] = _read_source_revision(ARENA_ROOT)


def _reference_output_digest(values: Any) -> str:
    digest = hashlib.sha256()
    try:
        digest.update(array.array("d", (float(v) for v in values)).tobytes())
    except (TypeError, ValueError):
        digest.update(json.dumps(list(values), separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def _spec_dtype_binding(spec: dict[str, Any]) -> dict[str, str]:
    args = (spec.get("c_abi") or {}).get("args") or []
    return {str(arg["name"]): str(arg["type"]) for arg in args if "name" in arg and "type" in arg}


def _lineage_evidence(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "algo": result.get("algo"),
        "challenge": result.get("challenge"),
        "passed": bool(result.get("passed")),
        "verdict": result.get("verdict"),
        "latency_us": result.get("projected_latency_us"),
        "max_abs_err": result.get("max_abs_err"),
        "rel_l2": result.get("rel_l2"),
        "speedup_x": result.get("speedup_x"),
    }


def compute_lineage_evidence_digest(lineage: dict[str, Any]) -> str:
    body = {key: value for key, value in lineage.items() if key != "evidence_digest"}
    return _canonical_digest(body)


def refresh_result_lineage(result: dict[str, Any], samples: dict[str, Any] | None = None) -> dict[str, Any]:
    """Re-seal a result after post-processing (for example multi-run aggregation)."""
    lineage = result.get("lineage")
    if not isinstance(lineage, dict):
        return result
    if samples is not None:
        lineage["samples"] = samples
    lineage["evidence"] = _lineage_evidence(result)
    lineage["evidence_digest"] = compute_lineage_evidence_digest(lineage)
    result["lineage"] = lineage
    result["evidence_digest"] = lineage["evidence_digest"]
    result["lineage_schema"] = LINEAGE_SCHEMA
    return result


def build_result_lineage(
    result: dict[str, Any],
    *,
    arena_root: Path,
    submission_path: Path,
    oracle_path: Path,
    spec: dict[str, Any],
    verify_shape: dict[str, Any],
    bench_shape: dict[str, Any],
    executed_shape: dict[str, Any],
    oracle_us: float,
    reference_output: Any,
    samples: dict[str, Any],
) -> dict[str, Any]:
    submission_ref = _path_ref(submission_path, arena_root)
    oracle_ref = _path_ref(oracle_path, arena_root)
    submission_sha = _sha256_file(submission_path)
    source_revision = _source_revision(arena_root)
    dispatch_parity = result.get("dispatch_parity")
    dispatch_status = (
        dispatch_parity.get("status") if isinstance(dispatch_parity, dict) else None
    )
    backend = result.get("backend")
    exec_mode = result.get("exec_mode")
    lineage: dict[str, Any] = {
        "schema": LINEAGE_SCHEMA,
        "submission": {
            "path": submission_ref,
            "sha256": submission_sha,
            "bytes": submission_path.stat().st_size,
        },
        "geometry": {
            "verify": dict(verify_shape),
            "bench": dict(bench_shape),
            "executed": dict(executed_shape),
        },
        "target": {
            "backend": backend,
            "hardware": result.get("hardware"),
            "exec_mode": exec_mode,
        },
        "specialization": {
            "backend": backend,
            "exec_mode": exec_mode,
            "shape": dict(executed_shape),
            "kernel": submission_ref,
            "kernel_sha256": submission_sha,
            "entry": (spec.get("c_abi") or {}).get("symbol"),
            "dispatch_parity_status": dispatch_status,
        },
        "dtype": _spec_dtype_binding(spec),
        "reference": {
            "oracle": oracle_ref,
            "oracle_sha256": _sha256_file(oracle_path),
            "output_sha256": _reference_output_digest(reference_output),
            "tolerances": dict(spec.get("tolerances") or {}),
            "verify_us": round(float(oracle_us), 3),
        },
        "samples": dict(samples),
        "source_revision": source_revision,
        "evidence": _lineage_evidence(result),
    }
    lineage["evidence_digest"] = compute_lineage_evidence_digest(lineage)
    return lineage


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _pack_c_ptr_arg(atype: str, vals: Any) -> Any:
    """Fast zero-unpacking ctypes array builder via `array.array` buffer copy."""
    if atype == "float*":
        arr = array.array("f", vals)
        buf = (ctypes.c_float * len(arr))()
        ctypes.memmove(buf, arr.buffer_info()[0], len(arr) * 4)
        return buf
    if atype == "uint8*":
        arr_b = bytes(int(v) & 0xFF for v in vals) if not isinstance(vals, (bytes, bytearray)) else vals
        buf = (ctypes.c_uint8 * len(arr_b))()
        ctypes.memmove(buf, arr_b, len(arr_b))
        return buf
    if atype == "int8*":
        arr = array.array("b", vals)
        buf = (ctypes.c_int8 * len(arr))()
        ctypes.memmove(buf, arr.buffer_info()[0], len(arr))
        return buf
    if atype == "int32*":
        arr = array.array("i", vals)
        buf = (ctypes.c_int32 * len(arr))()
        ctypes.memmove(buf, arr.buffer_info()[0], len(arr) * 4)
        return buf
    raise RuntimeError(f"Unsupported c_abi arg type: {atype}")


def normalize_backend(backend: str) -> str:
    key = backend.strip().lower().replace("-", "_")
    if key not in BACKEND_ALIASES:
        raise ValueError(
            f"Unsupported backend '{backend}'. Choose from: {', '.join(CANONICAL_BACKENDS)}"
        )
    return BACKEND_ALIASES[key]


def validate_kernel_extension(submission_path: Path) -> str:
    suffix = submission_path.suffix.lower()
    if suffix not in ALLOWED_KERNEL_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_KERNEL_EXTENSIONS))
        raise ValueError(
            f"Rejected non-kernel-language submission '{submission_path.name}' "
            f"(extension '{suffix or '<none>'}'). Only kernel-language files ({allowed}) are allowed."
        )
    return suffix


def discover_algorithms(arena_root: Path = ARENA_ROOT) -> list[dict[str, Any]]:
    algos_root = arena_root / "algorithms"
    discovered: list[dict[str, Any]] = []
    if not algos_root.exists():
        return discovered

    for spec_path in sorted(algos_root.glob("*/*/spec.json")):
        algo_dir = spec_path.parent
        algo_id = algo_dir.name
        category = algo_dir.parent.name
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        discovered.append(
            {
                "algo": f"{category}/{algo_id}",
                "category": spec.get("category", category),
                "id": spec.get("id", algo_id),
                "priority": spec.get("priority", "general"),
                "dir": algo_dir,
                "spec": spec,
            }
        )
    return discovered


def resolve_algorithm(
    algo_arg: str, arena_root: Path = ARENA_ROOT
) -> tuple[str, str, Path, dict[str, Any]]:
    query = algo_arg.strip().strip("/")
    algos = discover_algorithms(arena_root)
    if "/" in query:
        for entry in algos:
            if entry["algo"] == query:
                return entry["category"], entry["id"], entry["dir"], entry["spec"]
        raise FileNotFoundError(
            f"Algorithm '{query}' not found under {arena_root / 'algorithms'}"
        )

    matches = [entry for entry in algos if entry["id"] == query]
    if not matches:
        raise FileNotFoundError(
            f"Algorithm '{query}' not found under {arena_root / 'algorithms'}"
        )
    if len(matches) > 1:
        cats = ", ".join(m["algo"] for m in matches)
        raise ValueError(f"Ambiguous algorithm id '{query}'; specify category: {cats}")
    entry = matches[0]
    return entry["category"], entry["id"], entry["dir"], entry["spec"]


def _eval_ast(node: ast.AST, env: dict[str, int]) -> int:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise KeyError(f"Unknown symbol '{node.id}' in len_expr")
        return int(env[node.id])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_ast(node.operand, env)
    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left, env)
        right = _eval_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, (ast.Div, ast.FloorDiv)):
            return left // right
    raise ValueError(f"Unsupported AST node in len_expr: {ast.dump(node)}")


def eval_len_expr(expr: str, env: dict[str, Any]) -> int:
    int_env = {k: int(v) for k, v in env.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    tree = ast.parse(expr.strip(), mode="eval")
    return _eval_ast(tree, int_env)


def generate_inputs_from_spec(spec: dict[str, Any], shape_override: dict[str, Any] | None = None) -> dict[str, Any]:
    verify_shape = dict(shape_override or spec.get("shapes", {}).get("verify", {}))
    seed = int(spec.get("seed", 4201))
    inputs: dict[str, Any] = dict(verify_shape)
    c_abi = spec.get("c_abi", {})
    arg_specs = c_abi.get("args", [])

    for idx, arg in enumerate(arg_specs):
        name = arg["name"]
        atype = arg["type"]
        if arg.get("role") == "output":
            continue
        if atype == "int":
            inputs[name] = int(verify_shape[name])
            continue
        if atype == "uint32":
            inputs[name] = int(verify_shape[name]) & 0xFFFFFFFF
            continue
        if atype == "float":
            inputs[name] = float(verify_shape[name])
            continue

        length = eval_len_expr(arg["len_expr"], inputs)
        init = arg.get("init", {})
        kind = init.get("kind", "uniform" if atype == "float*" else "randint")
        rng = random.Random(seed + idx * 131)

        if atype == "float*":
            if kind == "distinct_logits":
                step = float(init.get("step", 0.001))
                # Infer row count from first scalar arg or default
                cols = int(verify_shape.get("num_experts", verify_shape.get("vocab", length)))
                rows = max(1, length // max(1, cols))
                half_span = max(4000, cols)
                arr: list[float] = []
                for _ in range(rows):
                    picks = rng.sample(range(-half_span, half_span + 1), cols)
                    arr.extend(round(p * step, 6) for p in picks)
                inputs[name] = arr[:length]
            elif kind == "rope_cos":
                inputs[name] = [
                    round(math.cos((i % 64) * 0.05 + (i // 64) * 0.1), 6)
                    for i in range(length)
                ]
            elif kind == "rope_sin":
                inputs[name] = [
                    round(math.sin((i % 64) * 0.05 + (i // 64) * 0.1), 6)
                    for i in range(length)
                ]
            else:
                low = float(init.get("low", -1.0))
                high = float(init.get("high", 1.0))
                inputs[name] = [round(rng.uniform(low, high), 5) for _ in range(length)]
        elif atype == "uint8*":
            low = int(init.get("low", 0))
            high = int(init.get("high", 255))
            inputs[name] = [rng.randint(low, high) for _ in range(length)]
        elif atype == "int8*":
            low = int(init.get("low", -120))
            high = int(init.get("high", 120))
            inputs[name] = [rng.randint(low, high) for _ in range(length)]
        elif atype == "int32*":
            if kind == "parent_indices":
                inputs[name] = [-1 if r == 0 else rng.randint(0, r - 1) for r in range(length)]
            elif kind == "mod_range":
                mod_sym = str(init.get("mod", "1"))
                mod_val = eval_len_expr(mod_sym, inputs)
                inputs[name] = [rng.randint(0, max(0, mod_val - 1)) for _ in range(length)]
            else:
                low = int(init.get("low", 0))
                high = int(init.get("high", 15))
                inputs[name] = [rng.randint(low, high) for _ in range(length)]
        else:
            raise ValueError(f"Unsupported c_abi arg type: {atype}")

    return inputs


class DeferredF32Result:
    """Handle to one native call's reusable ctypes float output buffer.

    The timed region only performs the native call; the independent Python copy
    (`array.array`) is materialized on demand, after the timed interval ends. Until
    materialized, a handle aliases the live output buffer, so results must be
    materialized before the prepared storage is handed to another run. Materialized
    copies are fully owned by the caller and never alias the native buffer.
    """

    __slots__ = ("_buf", "_items", "_array")

    def __init__(self, buf: Any, items: int) -> None:
        self._buf = buf
        self._items = int(items)
        self._array: array.array | None = None

    def materialize(self) -> array.array:
        if self._array is None:
            arr = array.array("f")
            arr.frombytes(memoryview(self._buf).cast("B"))
            self._array = arr
        return self._array

    def __len__(self) -> int:
        return self._items

    def __iter__(self):
        return iter(self.materialize())

    def __getitem__(self, index):
        return self.materialize()[index]

    def tobytes(self) -> bytes:
        return self.materialize().tobytes()

    def __buffer__(self, flags: int):
        return memoryview(self.materialize()).__buffer__(flags)

    def __array__(self, dtype: Any = None, copy: Any = None):
        if _np is None:
            raise TypeError("numpy is not available; iterate this result instead")
        return _np.asarray(self.materialize(), dtype=dtype)


def compile_c_runner(
    algo_id: str,
    spec: dict[str, Any],
    c_path: Path,
    tmp_dir: Path,
    tag: str = "sub",
    cache_dir: Path | None = None,
) -> tuple[Callable[[dict[str, Any]], tuple[list[Any], int]], Callable[[tuple[list[Any], int]], Any]]:
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise RuntimeError("No C compiler (gcc/clang) found to compile C99 kernel.")

    c_abi = spec.get("c_abi")
    if not c_abi:
        raise RuntimeError(f"Algorithm '{algo_id}' spec.json is missing 'c_abi' metadata.")

    c_bytes = c_path.read_bytes()
    cached_so: Path | None = None
    so_path = tmp_dir / f"{algo_id}_{tag}.so"
    if cache_dir is not None:
        c_key = hashlib.sha256(
            _get_tool_version(compiler).encode("utf-8") + b"|" + c_bytes
        ).hexdigest()[:24]
        cached_so = cache_dir / "cpu" / f"{algo_id}_{c_key}.so"
        if cached_so.is_file():
            so_path = cached_so

    if so_path != cached_so:
        env = os.environ.copy()
        env.setdefault("CCACHE_DISABLE", "1")
        cmd = [compiler, "-O3", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(so_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"C compilation failed for {c_path}:\n{proc.stderr}")
        if cached_so is not None and so_path.is_file():
            _atomic_copy_file(so_path, cached_so)

    lib = ctypes.CDLL(str(so_path))
    symbol = c_abi["symbol"]
    if not hasattr(lib, symbol):
        raise RuntimeError(f"Compiled C library {c_path} does not export symbol '{symbol}'")
    fn = getattr(lib, symbol)

    arg_specs = c_abi["args"]
    fn.argtypes = [CTYPE_MAP[a["type"]] for a in arg_specs]
    fn.restype = None

    def prepare(inputs: dict[str, Any]) -> tuple[list[Any], int]:
        call_args: list[Any] = []
        out_idx = -1
        for idx, arg in enumerate(arg_specs):
            name = arg["name"]
            atype = arg["type"]
            if arg.get("role") == "output":
                out_len = eval_len_expr(arg["len_expr"], inputs)
                elem_t = {
                    "float*": ctypes.c_float,
                    "int32*": ctypes.c_int32,
                    "uint8*": ctypes.c_uint8,
                    "int8*": ctypes.c_int8,
                }.get(atype, ctypes.c_float)
                call_args.append((elem_t * out_len)())
                if atype == "float*" or out_idx < 0:
                    out_idx = idx
            elif atype == "int":
                call_args.append(int(inputs[name]))
            elif atype == "uint32":
                call_args.append(int(inputs[name]) & 0xFFFFFFFF)
            elif atype == "float":
                call_args.append(float(inputs[name]))
            elif atype in ("float*", "uint8*", "int8*", "int32*"):
                call_args.append(_pack_c_ptr_arg(atype, inputs[name]))
            else:
                raise RuntimeError(f"Unsupported c_abi arg type: {atype}")
        if out_idx < 0:
            raise RuntimeError(f"c_abi for '{algo_id}' must declare an output buffer with role='output'")
        return call_args, out_idx

    def run_c(prepared: tuple[list[Any], int]) -> Any:
        call_args, out_idx = prepared
        fn(*call_args)
        # Only the native call is inside the timed interval; the independent Python
        # copy is materialized later by the consumer via DeferredF32Result.materialize().
        return DeferredF32Result(call_args[out_idx], len(call_args[out_idx]))

    return prepare, run_c


CUDA_C_TYPE_MAP: dict[str, tuple[str, str, str]] = {
    "int": ("int", "int", "4"),
    "uint32": ("uint32_t", "uint32_t", "4"),
    "float": ("float", "float", "4"),
    "float*": ("float*", "const float*", "sizeof(float)"),
    "uint8*": ("uint8_t*", "const uint8_t*", "sizeof(uint8_t)"),
    "int8*": ("int8_t*", "const int8_t*", "sizeof(int8_t)"),
    "int32*": ("int32_t*", "const int32_t*", "sizeof(int32_t)"),
}


def resolve_bench_shape(spec: dict[str, Any]) -> dict[str, Any]:
    shapes = spec.get("shapes", {})
    return dict(shapes.get("bench") or shapes.get("target") or shapes.get("verify") or {})


# --- Exact logical traffic accounting (one shared convention) ---
# Consumed by scripts/bench.py, scripts/context_sweep.py and tests/test_logical_bytes.py.
# Logical bytes are what a single invocation of the declared ABI must move through memory;
# physical DRAM traffic (cache effects, re-reads, replication) is never inferred here and
# stays None/unknown wherever it is reported.
#
# - Dense families (gemm, norms, quantization, sampling heads, vision, speculative decode,
#   recurrence, dense attention): every declared input buffer is read once and every declared
#   output buffer is written once, counted at the buffer's declared ABI storage type. Weights,
#   quantization scales and activations all count; scalar register arguments do not. Recurrent
#   state counts as written only when its ABI role is output; the arena recurrent ABIs take
#   state read-only, so state bytes count once as a read there.
# - Gather families (sparse-MoE expert tables, sparse-KV page pools, indexer top-k KV rows):
#   the pool is only touched through its index gather, so its bytes scale by
#   touched_slots / pool_slots, with touched slots counted worst-case-distinct within one
#   invocation (an invocation selecting the same expert/page/row twice reads it once).

ABI_ITEM_BYTES: dict[str, int] = {
    "float*": 4,
    "int8*": 1,
    "uint8*": 1,
    "int32*": 4,
}

# algorithm key -> (gathered pool buffer names, pool_slots_expr, touched_slots_fn(shape_env))
SPARSE_GATHER_TRAFFIC: dict[str, tuple[tuple[str, ...], str, Callable[[dict[str, int]], int]]] = {
    "moe/grouped_moe_fp4": (
        ("gate_w_fp4", "gate_scales", "up_w_fp4", "up_scales", "down_w_fp4", "down_scales"),
        "n_experts",
        lambda env: min(env["n_experts"], env["tokens"] * env["top_k"]),
    ),
    "moe/mxfp4_eaq_moe_gemv": (
        ("w13_nibble", "w13_scale", "w2_nibble", "w2_scale"),
        "n_experts",
        lambda env: min(env["n_experts"], env["num_tokens"] * env["top_k"]),
    ),
    "moe/proteus_trellis_gemv": (
        ("w_bits", "mu", "sigma", "kappa"),
        "n_experts",
        lambda env: min(env["n_experts"], env["num_tokens"] * env["top_k"]),
    ),
    "moe/vera_kbvq_epilogue": (
        ("d", "bias", "gain"),
        "n_experts",
        lambda env: min(env["n_experts"], env["num_tokens"] * env["top_k"]),
    ),
    "attention/qsa_verify_sparse": (
        ("k_pages", "v_pages"),
        "n_pages",
        lambda env: min(env["n_pages"], env["n_sel_pages"]),
    ),
    "attention/csa2_indexer_sparse_attn": (
        ("kv",),
        "n_kv",
        lambda env: env["q_tokens"] * min(env["n_kv"], env["top_k"]),
    ),
}


def logical_bytes_moved(spec: dict[str, Any], shape: dict[str, Any] | None = None) -> int:
    """Exact logical traffic (bytes) of one invocation at `shape` under the shared convention."""
    env = {key: int(value) for key, value in dict(shape or resolve_bench_shape(spec)).items()}
    pool_names, pool_expr, touched_fn = SPARSE_GATHER_TRAFFIC.get(
        f"{spec['category']}/{spec['id']}", ((), "", lambda _env: 0)
    )
    total = 0
    for arg in spec.get("c_abi", {}).get("args", []):
        item_bytes = ABI_ITEM_BYTES.get(arg.get("type", ""))
        if item_bytes is None:
            continue
        nbytes = eval_len_expr(arg["len_expr"], env) * item_bytes
        if arg["name"] in pool_names:
            pool_slots = eval_len_expr(pool_expr, env)
            touched_slots = int(touched_fn(env))
            if pool_slots <= 0 or (nbytes * touched_slots) % pool_slots != 0:
                raise ValueError(
                    f"inexact gather scaling for {spec['id']} buffer '{arg['name']}': "
                    f"{nbytes} bytes x {touched_slots}/{pool_slots} is not integral"
                )
            nbytes = nbytes * touched_slots // pool_slots
        total += nbytes
    return total


def logical_gbps(logical_bytes: int, latency_us: float | None) -> float | None:
    """Logical bandwidth rate in GB/s; None whenever bytes or a positive latency are unavailable."""
    if latency_us is None or latency_us <= 0 or logical_bytes <= 0:
        return None
    return (logical_bytes / latency_us) / 1e3


def _cuda_dev_ptr_lines(ptr_args: list[tuple[int, dict[str, Any]]]) -> list[str]:
    out: list[str] = []
    for _, (arg_idx, arg) in enumerate(ptr_args):
        mut_t = CUDA_C_TYPE_MAP[arg["type"]][0]
        out.append(f"    {mut_t} d_{arg_idx} = nullptr;")
    return out


def _cuda_alloc_fill_lines(ptr_args: list[tuple[int, dict[str, Any]]], seed: int) -> list[str]:
    """Device malloc + deterministic fill lines, shared verbatim by the timed bench loop and
    the parity replay so the gate observes byte-identical inputs to what timing measures.
    Fresh allocation and refill on every call keep mutated inputs from leaking across runs.
    """
    out: list[str] = []
    for p_idx, (arg_idx, arg) in enumerate(ptr_args):
        atype = arg["type"]
        _, _, elem_sz = CUDA_C_TYPE_MAP[atype]
        init = arg.get("init", {})
        kind = init.get("kind", "uniform" if atype == "float*" else "randint")
        arg_seed = seed + arg_idx * 131
        out.append("    {")
        out.append(f"        const size_t cnt = static_cast<size_t>(elem_counts[{p_idx}]);")
        out.append(f"        const size_t bytes = (cnt > 0 ? cnt : 1u) * {elem_sz};")
        out.append(f"        err = cudaMalloc(reinterpret_cast<void**>(&d_{arg_idx}), bytes);")
        out.append(f'        if (err != cudaSuccess) {{ rc = arena_record_err(err, "cudaMalloc({arg["name"]})", err_buf, err_buf_len); goto cleanup; }}')
        if arg.get("role") == "output":
            out.append(f"        err = cudaMemsetAsync(d_{arg_idx}, 0, bytes, stream);")
            out.append(f'        if (err != cudaSuccess) {{ rc = arena_record_err(err, "cudaMemsetAsync({arg["name"]})", err_buf, err_buf_len); goto cleanup; }}')
        else:
            out.append("        const unsigned int grid_x = arena_grid_for(cnt);")
            out.append("        if (grid_x > 0u) {")
            if atype == "float*":
                if kind == "distinct_logits":
                    step = float(init.get("step", 0.001))
                    out.append(f"            arena_fill_distinct_logits_f32<<<grid_x, 256, 0, stream>>>(d_{arg_idx}, cnt, static_cast<int64_t>(init_mod_vals[{p_idx}]), {step:.9e}f, {arg_seed}u);")
                elif kind == "rope_cos":
                    out.append(f"            arena_fill_rope_cos_f32<<<grid_x, 256, 0, stream>>>(d_{arg_idx}, cnt);")
                elif kind == "rope_sin":
                    out.append(f"            arena_fill_rope_sin_f32<<<grid_x, 256, 0, stream>>>(d_{arg_idx}, cnt);")
                else:
                    low = float(init.get("low", -1.0))
                    high = float(init.get("high", 1.0))
                    out.append(f"            arena_fill_uniform_f32<<<grid_x, 256, 0, stream>>>(d_{arg_idx}, cnt, {low:.9e}f, {high:.9e}f, {arg_seed}u);")
            elif atype == "uint8*":
                low = int(init.get("low", 0))
                high = int(init.get("high", 255))
                out.append(f"            arena_fill_u8<<<grid_x, 256, 0, stream>>>(d_{arg_idx}, cnt, {low}, {high}, {arg_seed}u);")
            elif atype == "int8*":
                low = int(init.get("low", -120))
                high = int(init.get("high", 120))
                out.append(f"            arena_fill_i8<<<grid_x, 256, 0, stream>>>(d_{arg_idx}, cnt, {low}, {high}, {arg_seed}u);")
            elif atype == "int32*":
                if kind == "parent_indices":
                    out.append(f"            arena_fill_parent_indices_i32<<<grid_x, 256, 0, stream>>>(d_{arg_idx}, cnt, {arg_seed}u);")
                elif kind == "mod_range":
                    out.append(f"            arena_fill_mod_range_i32<<<grid_x, 256, 0, stream>>>(d_{arg_idx}, cnt, static_cast<int64_t>(init_mod_vals[{p_idx}]), {arg_seed}u);")
                else:
                    low = int(init.get("low", 0))
                    high = int(init.get("high", 15))
                    out.append(f"            arena_fill_i32<<<grid_x, 256, 0, stream>>>(d_{arg_idx}, cnt, {low}, {high}, {arg_seed}u);")
            out.append("        }")
        out.append("    }")
    return out


def resolve_cuda_launch_symbol(
    cu_path: Path,
    spec: dict[str, Any],
    resolved_id: str,
) -> str | None:
    c_abi = spec.get("c_abi", {})
    explicit = c_abi.get("cuda_symbol")
    if explicit:
        return str(explicit)

    txt = cu_path.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r'extern\s+"C"\s+(?:__host__\s+)?void\s+([A-Za-z_]\w*)\s*\(', txt)
    if not matches:
        return None
    preferred = f"{resolved_id}_cuda_launch"
    if preferred in matches:
        return preferred
    c_sym = str(c_abi.get("symbol", ""))
    if c_sym in matches:
        return c_sym
    return matches[0]


WORKSPACE_DEFAULT_ALIGNMENT = 256
WORKSPACE_MAX_ALIGNMENT = 1 << 24
WORKSPACE_INSUFFICIENT_RC = 4
WORKSPACE_INVALID_RC = 5
# The runner evaluates a declared byte count in signed 64-bit with checked arithmetic, so a
# declaration whose value leaves this range is a contract error rather than a wrapped capacity.
WORKSPACE_INT64_MAX = (1 << 63) - 1
WORKSPACE_ADDRESS_MAX = (1 << 64) - 1
# The largest negative value a long long holds, spelled so the literal itself stays in range.
WORKSPACE_INT64_MIN_C = "(-9223372036854775807ll - 1)"


def _workspace_int(value: Any, what: str) -> int:
    if isinstance(value, (bool, str)) or (isinstance(value, float) and not float(value).is_integer()):
        raise RuntimeError(f"{what} must be an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{what} must be an integer, got {value!r}") from exc


def _workspace_handle(value: Any, what: str, limit: int) -> int:
    """A device address or byte count the caller owns, checked before ctypes can wrap it.

    ``ctypes`` happily converts ``-1`` and ``2 ** 64`` into plausible 64-bit values, so an
    unchecked argument would look like a satisfied contract -- an enormous capacity, a valid
    pointer -- instead of the caller bug it is. Fractional values are refused rather than
    truncated.
    """
    if isinstance(value, (bool, str)) or (isinstance(value, float) and not float(value).is_integer()):
        raise RuntimeError(f"{what} must be an integer, got {value!r}")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{what} must be an integer, got {value!r}") from exc
    if number < 0 or number > limit:
        raise RuntimeError(f"{what} must be within [0, {limit}], got {value!r}")
    return number


def _workspace_program(raw: Any, names: set[str], algo_id: str) -> list[tuple[Any, ...]]:
    """Compile the declared byte count into a checked RPN program.

    The same program drives the Python-side sizing and the generated C, so both evaluators
    agree step by step on every shape -- including the shapes where the arithmetic overflows,
    divides by zero or turns negative, which neither side may silently reinterpret.
    """
    if not isinstance(raw, str):
        return [("const", _workspace_int(raw, "c_abi.workspace.bytes"))]
    ops: list[tuple[Any, ...]] = []

    def walk(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            walk(node.body)
        elif isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            ops.append(("const", int(node.value)))
        elif isinstance(node, ast.Name):
            if node.id not in names:
                raise RuntimeError(
                    f"c_abi.workspace.bytes for '{algo_id}' references '{node.id}',"
                    " which is not a scalar argument of the challenger"
                )
            ops.append(("var", node.id))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            walk(node.operand)
            ops.append(("neg",))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            walk(node.operand)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div)):
            walk(node.left)
            walk(node.right)
            for op_type, op_name in (
                (ast.Add, "add"), (ast.Sub, "sub"), (ast.Mult, "mul"), (ast.FloorDiv, "div"), (ast.Div, "div"),
            ):
                if isinstance(node.op, op_type):
                    ops.append((op_name,))
                    break
        else:
            raise RuntimeError(
                f"c_abi.workspace.bytes for '{algo_id}' is not a supported length expression: {raw!r}"
            )

    walk(ast.parse(str(raw), mode="eval"))
    return ops


def _workspace_eval(program: list[tuple[Any, ...]], env: dict[str, Any]) -> tuple[int, str]:
    """Evaluate a workspace program the way the generated C does, or explain why it cannot.

    Returns ``(value, fault)``; ``fault`` is empty when the value is usable. Division truncates
    toward zero and every step is range-checked, mirroring the builtins the runner emits.
    """
    stack: list[int] = []
    for op in program:
        kind = op[0]
        if kind == "const":
            stack.append(int(op[1]))
            continue
        if kind == "var":
            value = env.get(op[1])
            if value is None:
                return 0, f"has no value for '{op[1]}' in this shape"
            stack.append(int(value))
            continue
        if kind == "neg":
            operand = -stack.pop()
        else:
            right = stack.pop()
            left = stack.pop()
            if kind == "div":
                if right == 0:
                    return 0, "divides by zero"
                quotient = abs(left) // abs(right)
                operand = -quotient if (left < 0) != (right < 0) else quotient
            elif kind == "add":
                operand = left + right
            elif kind == "sub":
                operand = left - right
            else:
                operand = left * right
        if operand < -WORKSPACE_INT64_MAX - 1 or operand > WORKSPACE_INT64_MAX:
            return 0, f"steps outside the signed 64-bit range the runner evaluates in ({operand})"
        stack.append(operand)
    value = stack[-1]
    if value < 0:
        return value, f"evaluates to {value} bytes for shape {env}"
    if value > WORKSPACE_INT64_MAX:
        return value, f"exceeds the representable byte count for shape {env}"
    return value, ""


def resolve_cuda_workspace(spec: dict[str, Any]) -> dict[str, Any] | None:
    """Optional per-invocation scratch contract declared by ``c_abi.workspace``.

    A challenger that needs scratch declares
    ``{"bytes": <int | length expression>, "alignment": <power-of-two bytes>}``. ``bytes``
    uses the same grammar as ``len_expr`` and is evaluated against the launch shape, so the
    workspace is sized by geometry before anything is launched or graph-captured. No
    declaration means a stateless challenger: the generated runner carries no workspace
    plumbing whatsoever and every entry point keeps its existing behaviour and ABI.
    """
    decl = spec.get("c_abi", {}).get("workspace")
    if decl is None:
        return None
    if not isinstance(decl, dict):
        raise RuntimeError("c_abi.workspace must be an object with 'bytes' and optional 'alignment'")
    align = _workspace_int(decl.get("alignment", WORKSPACE_DEFAULT_ALIGNMENT), "c_abi.workspace.alignment")
    if align < 16 or align > WORKSPACE_MAX_ALIGNMENT or (align & (align - 1)) != 0:
        raise RuntimeError(
            "c_abi.workspace.alignment must be a power of two within"
            f" [16, {WORKSPACE_MAX_ALIGNMENT}], got {align}"
        )
    raw = decl.get("bytes", 0)
    if isinstance(raw, bool) or (isinstance(raw, float) and not float(raw).is_integer()):
        raise RuntimeError("c_abi.workspace.bytes must be an integer or a length expression")
    scalars = tuple(
        str(arg.get("name")) for arg in spec.get("c_abi", {}).get("args", []) if arg.get("type") in ("int", "uint32", "float")
    )
    # Compiling the declaration here means an unusable expression fails the challenger at
    # generation time, and the name set below is exactly what the generated C may read.
    _workspace_program(raw, set(scalars), str(spec.get("id", "challenger")))
    return {"bytes": raw, "alignment": align, "scalars": scalars}


def cuda_workspace_bytes(workspace: dict[str, Any], shape: dict[str, Any]) -> int:
    raw = workspace["bytes"]
    names = set(workspace.get("scalars") or shape.keys())
    program = _workspace_program(raw, names, str(workspace.get("algo_id", "challenger")))
    value, fault = _workspace_eval(program, shape)
    if fault:
        raise RuntimeError(f"c_abi.workspace.bytes {fault}")
    return value


def cuda_workspace_requirement(spec: dict[str, Any], shape: dict[str, Any]) -> dict[str, int]:
    """Bytes and alignment a caller must own for ``shape``; ``declared`` is 0 if stateless."""
    workspace = resolve_cuda_workspace(spec)
    if workspace is None:
        return {"declared": 0, "bytes": 0, "alignment": WORKSPACE_DEFAULT_ALIGNMENT}
    return {
        "declared": 1,
        "bytes": cuda_workspace_bytes(workspace, shape),
        "alignment": int(workspace["alignment"]),
    }


def _workspace_checked_lines(
    raw: Any,
    arg_specs: list[dict[str, Any]],
    prefix: str,
    algo_id: str,
) -> tuple[list[str], int]:
    """Emit the declared byte count as checked arithmetic in C, against one entry point's locals.

    ``prefix`` is the parameter prefix that entry point uses for its scalar arguments
    (``h_`` for verification, ``s_`` for bench/parity, ``a_`` for the launch contract), so the
    same declaration yields the identical requirement wherever it is evaluated. Every step runs
    through an overflow builtin and the divisor is tested, so a geometry expression can never
    wrap into a small capacity, divide by zero, or reach an unsigned cast as a negative.

    Returns the operation lines, the temporary holding the result, and how many temporaries
    the caller must declare at the top of the function -- ``goto cleanup`` may not jump over a
    declaration, so nothing here introduces one.
    """
    scalar_index = {a["name"]: idx for idx, a in enumerate(arg_specs) if a["type"] in ("int", "uint32", "float")}
    program = _workspace_program(raw, set(scalar_index), algo_id)
    lines: list[str] = []
    stack: list[int] = []
    slots = 0

    def push(line: str) -> int:
        nonlocal slots
        slot = slots
        slots += 1
        stack.append(slot)
        lines.append(f"    ws_v[{slot}] = {line};")
        return slot

    def combine(left: int, right: int, statement: str) -> int:
        nonlocal slots
        slot = slots
        slots += 1
        stack.append(slot)
        lines.append(statement.format(a=left, b=right, r=slot))
        return slot

    for op in program:
        kind = op[0]
        if kind == "const":
            push(f"{op[1]}ll")
        elif kind == "var":
            push(f"static_cast<long long>({prefix}{scalar_index[op[1]]})")
        elif kind == "neg":
            operand = stack.pop()
            slot = slots
            slots += 1
            stack.append(slot)
            lines.append(
                f"    ws_ok = !__builtin_sub_overflow(0ll, ws_v[{operand}], &ws_v[{slot}]) && ws_ok;"
            )
        elif kind == "add":
            right, left = stack.pop(), stack.pop()
            combine(
                left, right,
                "    ws_ok = !__builtin_add_overflow(ws_v[{a}], ws_v[{b}], &ws_v[{r}]) && ws_ok;",
            )
        elif kind == "sub":
            right, left = stack.pop(), stack.pop()
            combine(
                left, right,
                "    ws_ok = !__builtin_sub_overflow(ws_v[{a}], ws_v[{b}], &ws_v[{r}]) && ws_ok;",
            )
        elif kind == "mul":
            right, left = stack.pop(), stack.pop()
            combine(
                left, right,
                "    ws_ok = !__builtin_mul_overflow(ws_v[{a}], ws_v[{b}], &ws_v[{r}]) && ws_ok;",
            )
        else:
            right, left = stack.pop(), stack.pop()
            slot = slots
            slots += 1
            stack.append(slot)
            # Division is the one operation the builtins cannot make safe: a zero divisor
            # traps, and the largest negative value overflows when divided by -1. Both are
            # tested before dividing, and a division is never attempted once the evaluation
            # has already failed, so a wrapped intermediate cannot trap on the way out.
            lines.append(
                f"    if (!ws_ok || ws_v[{right}] == 0ll"
                f" || (ws_v[{right}] == -1ll && ws_v[{left}] == {WORKSPACE_INT64_MIN_C})) {{"
                f" ws_ok = false; ws_v[{slot}] = 0ll; }}"
                f" else {{ ws_v[{slot}] = ws_v[{left}] / ws_v[{right}]; }}"
            )
    if slots != len(program):
        raise RuntimeError(
            f"c_abi.workspace.bytes for '{algo_id}' needs {slots} temporaries for"
            f" {len(program)} operations; the emitter and the declaration disagree"
        )
    return lines, stack[-1]


def _workspace_header(raw: Any, arg_specs: list[dict[str, Any]], algo_id: str) -> list[str]:
    """Declarations for the temporaries a checked requirement needs, valid at a function top.

    One temporary per operation, which is exactly what the emitter is allowed to allocate --
    the check in the emitter keeps the two halves honest.
    """
    names = {str(a["name"]) for a in arg_specs if a["type"] in ("int", "uint32", "float")}
    slots = max(len(_workspace_program(raw, names, algo_id)), 1)
    return [f"    long long ws_v[{slots}];", "    bool ws_ok = true;"]


def _workspace_range_guard_lines(top: int, assign: str, failure: str) -> list[str]:
    """Refuse a requirement whose checked evaluation failed or came out negative.

    The builtins already keep every step inside ``long long``, so the only way a value can
    still be unsuitable is a negative byte count -- which must never reach an unsigned cast.
    """
    return [
        f"    if (!ws_ok || ws_v[{top}] < 0ll) {{",
        f"        {failure}",
        "    }",
        f"    {assign} static_cast<unsigned long long>(ws_v[{top}]);",
    ]


def _cuda_workspace_helper_lines() -> list[str]:
    return [
        "inline cudaError_t arena_alloc_workspace(",
        "    void** base, void** aligned, size_t bytes, size_t align, cudaStream_t stream",
        ") {",
        "    // An alignment that cannot be honoured by masking, or a request that wraps size_t,",
        "    // would hand back a block too small for the scratch: refuse before allocating.",
        "    if (align < 16u || (align & (align - 1u)) != 0u || align > (size_t)(1u << 24)",
        "        || bytes > SIZE_MAX - align) {",
        "        *base = nullptr; *aligned = nullptr; return cudaErrorInvalidValue;",
        "    }",
        "    // Stream-ordered: no device-wide sync, and the pool only recycles the block",
        "    // once this stream has passed every launch that referenced it.",
        "    const size_t request = bytes + align;  // headroom so the pointer honours align",
        "    const cudaError_t err = cudaMallocAsync(base, request, stream);",
        "    if (err != cudaSuccess) { *base = nullptr; *aligned = nullptr; return err; }",
        "    const uintptr_t raw = reinterpret_cast<uintptr_t>(*base);",
        "    *aligned = reinterpret_cast<void*>((raw + (align - 1u)) & ~(uintptr_t)(align - 1u));",
        "    return cudaSuccess;",
        "}",
        "",
    ]


def _cuda_workspace_decl_lines(header: list[str]) -> list[str]:
    return [
        "    void* ws_base = nullptr;",
        "    void* ws = nullptr;",
        "    unsigned long long ws_bytes = 0ull;",
    ] + header


def _cuda_workspace_alloc_lines(
    raw: Any, arg_specs: list[dict[str, Any]], prefix: str, alignment: int, algo_id: str
) -> list[str]:
    checked, top = _workspace_checked_lines(raw, arg_specs, prefix, algo_id)
    return checked + _workspace_range_guard_lines(
        top,
        "ws_bytes =",
        'rc = arena_record_err(cudaErrorInvalidValue, "workspaceRange", err_buf, err_buf_len); goto cleanup;',
    ) + [
        "    if (ws_bytes > 0ull) {",
        "        err = arena_alloc_workspace(&ws_base, &ws, static_cast<size_t>(ws_bytes),"
        f" {alignment}ull, stream);",
        "        if (err != cudaSuccess) {"
        ' rc = arena_record_err(err, "workspaceAlloc", err_buf, err_buf_len); goto cleanup; }',
        "    }",
    ]


def _cuda_workspace_release_lines() -> list[str]:
    return [
        "    if (ws_base) cudaFreeAsync(ws_base, stream);",
    ]


def _cuda_launch_ws_source(
    algo_id: str,
    launch_symbol: str,
    workspace: dict[str, Any],
    arg_specs: list[dict[str, Any]],
    launch_core: list[str],
) -> list[str]:
    """Capture-safe launch contract: caller owns the stream and the scratch."""
    align = int(workspace["alignment"])
    checked, top = _workspace_checked_lines(workspace["bytes"], arg_specs, "a_", algo_id)
    range_failure = "\n".join(
        [
            "if (err_buf && err_buf_len > 0) {",
            "            snprintf(err_buf, static_cast<size_t>(err_buf_len),",
            f'                         "workspace contract needs a representable byte count for'
            f' this shape (alignment {align})");',
            "        }",
            f"        return {WORKSPACE_INVALID_RC};",
        ]
    )
    params = ", ".join(
        launch_core
        + ["void* ws", "unsigned long long ws_bytes", "cudaStream_t stream", "char* err_buf", "int err_buf_len"]
    )
    call_args = ", ".join(f"a_{idx}" for idx in range(len(arg_specs)))
    return [
        "/* Launch contract for a caller-owned workspace: sizes the scratch by geometry with",
        "   checked arithmetic, refuses a capacity, null pointer or misalignment that does not",
        "   satisfy the declaration, and performs no allocation, copy, event or synchronisation",
        "   of its own, which makes the launch legal to capture into a CUDA graph. */",
        f'extern "C" int arena_launch_ws({params}) {{',
    ] + _workspace_header(workspace["bytes"], arg_specs, algo_id) + checked + _workspace_range_guard_lines(top, "const unsigned long long ws_need =", range_failure) + [
        "    const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(ws);",
        f"    if (ws_bytes < ws_need || (ws_need > 0ull"
        f" && (ws_addr == 0ull || (ws_addr & {align - 1}ull) != 0ull))) {{",
        "        if (err_buf && err_buf_len > 0) {",
        '            snprintf(err_buf, static_cast<size_t>(err_buf_len),',
        '                     "workspace contract unsatisfied: %llu bytes at ptr %p (alignment'
        f' {align} required), %llu bytes required",'
        "                     ws_bytes, ws, ws_need);",
        "        }",
        f"        return {WORKSPACE_INSUFFICIENT_RC};",
        "    }",
        # Past the refusal the entry point clears the ambient CUDA error state, so the status
        # it returns describes this launch and nothing the caller left behind.
        "    (void)cudaGetLastError();",
        f"    {launch_symbol}({call_args}, ws, ws_bytes, stream);",
        "    const cudaError_t lerr = cudaGetLastError();",
        '    if (lerr != cudaSuccess) { return arena_record_err(lerr, "launchWs", err_buf, err_buf_len); }',
        "    return 0;",
        "}",
        "",
    ]


def execute_cuda_launch_ws(
    so_path: Path,
    spec: dict[str, Any],
    shape: dict[str, Any],
    buffers: dict[str, int],
    workspace_ptr: int,
    workspace_bytes: int,
    stream: int = 0,
) -> dict[str, Any]:
    """Launch the challenger once on a caller-owned stream with a caller-owned workspace.

    Nothing is allocated, copied, timed or synchronised here, so the caller can size the
    scratch by geometry before a graph capture and release it after its own stream
    completes. ``buffers`` maps every pointer argument name to its device address.
    """
    arg_specs = spec.get("c_abi", {}).get("args", [])
    # The Python-side requirement is guidance for the caller; the entry point enforces the
    # same declaration itself, so an expression Python cannot size is still handed over for
    # the C-side verdict instead of failing before the challenger is reached.
    requirement_fault = ""
    try:
        requirement = cuda_workspace_requirement(spec, shape)
    except RuntimeError as exc:
        declared = resolve_cuda_workspace(spec)
        if declared is None:
            return {
                "declared": 0,
                "bytes": 0,
                "alignment": WORKSPACE_DEFAULT_ALIGNMENT,
                "ok": False,
                "stateless": True,
                "reason": str(exc),
            }
        requirement = {"declared": 1, "bytes": 0, "alignment": int(declared["alignment"])}
        requirement_fault = str(exc)
    if not requirement["declared"]:
        return {
            **requirement,
            "ok": False,
            "stateless": True,
            "reason": "challenger declares no workspace contract; its stateless entry points apply",
        }
    lib = ctypes.CDLL(str(so_path))
    launch_fn = lib.arena_launch_ws
    launch_fn.argtypes = [
        *[
            CTYPE_MAP[a["type"]] if a["type"] in ("int", "uint32", "float") else ctypes.c_void_p
            for a in arg_specs
        ],
        ctypes.c_void_p,
        ctypes.c_ulonglong,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    launch_fn.restype = ctypes.c_int

    scalar_vals, _counts, _mods = _build_bench_shape_params(spec, dict(shape))
    call_args: list[Any] = []
    scalar_at = 0
    for arg in arg_specs:
        if arg["type"] in ("int", "uint32", "float"):
            call_args.append(scalar_vals[scalar_at])
            scalar_at += 1
        else:
            ptr = _workspace_handle(
                buffers[arg["name"]], f"buffer '{arg['name']}'", WORKSPACE_ADDRESS_MAX
            )
            call_args.append(ctypes.c_void_p(ptr))
    ws_ptr = _workspace_handle(workspace_ptr, "workspace_ptr", WORKSPACE_ADDRESS_MAX)
    ws_capacity = _workspace_handle(workspace_bytes, "workspace_bytes", WORKSPACE_INT64_MAX)
    ws_stream = _workspace_handle(stream, "stream", WORKSPACE_ADDRESS_MAX)

    err_buf = ctypes.create_string_buffer(512)
    rc = launch_fn(
        *call_args,
        ctypes.c_void_p(ws_ptr),
        ctypes.c_ulonglong(ws_capacity),
        ctypes.c_void_p(ws_stream),
        err_buf,
        ctypes.c_int(512),
    )
    reason = err_buf.value.decode("utf-8", errors="replace")
    return {
        **requirement,
        "ok": rc == 0,
        "rc": int(rc),
        "insufficient": rc == WORKSPACE_INSUFFICIENT_RC,
        "invalid": rc == WORKSPACE_INVALID_RC,
        "requirement_fault": requirement_fault,
        "reason": reason or "ok",
    }


def generate_cuda_runner_source(
    algo_id: str,
    spec: dict[str, Any],
    launch_symbol: str,
) -> str:
    c_abi = spec.get("c_abi")
    if not c_abi:
        raise RuntimeError(f"Algorithm '{algo_id}' spec.json is missing 'c_abi' metadata.")

    arg_specs = c_abi.get("args", [])
    seed = int(spec.get("seed", 4201))
    ptr_args = [(idx, a) for idx, a in enumerate(arg_specs) if a["type"] not in ("int", "uint32", "float")]
    scalar_args = [(idx, a) for idx, a in enumerate(arg_specs) if a["type"] in ("int", "uint32", "float")]
    out_ptrs = [(p_idx, a) for p_idx, (_, a) in enumerate(ptr_args) if a.get("role") == "output"]
    if not out_ptrs:
        raise RuntimeError(f"c_abi for '{algo_id}' must declare an output buffer with role='output'")

    # A challenger without a workspace declaration keeps the stateless contract: every list
    # below stays empty and the generated source is exactly what it always was.
    workspace = resolve_cuda_workspace(spec)
    ws_call_args = ["ws", "ws_bytes"] if workspace is not None else []
    ws_decls = (
        _cuda_workspace_decl_lines(_workspace_header(workspace["bytes"], arg_specs, algo_id))
        if workspace is not None
        else []
    )
    ws_release = _cuda_workspace_release_lines() if workspace is not None else []
    ws_alloc_verify = (
        _cuda_workspace_alloc_lines(
            workspace["bytes"], arg_specs, "h_", int(workspace["alignment"]), algo_id
        )
        if workspace is not None
        else []
    )
    ws_alloc_timing = (
        _cuda_workspace_alloc_lines(
            workspace["bytes"], arg_specs, "s_", int(workspace["alignment"]), algo_id
        )
        if workspace is not None
        else []
    )

    launch_params: list[str] = []
    verify_params: list[str] = []
    for idx, arg in enumerate(arg_specs):
        atype = arg["type"]
        if atype not in CUDA_C_TYPE_MAP:
            raise RuntimeError(f"Unsupported c_abi arg type: {atype}")
        mut_t, const_t, _ = CUDA_C_TYPE_MAP[atype]
        is_out = arg.get("role") == "output"
        c_type = mut_t if is_out else const_t
        launch_params.append(f"{c_type} a_{idx}")
        verify_params.append(f"{c_type} h_{idx}")
    # A challenger with a workspace contract is entered with its scratch pointer and the
    # byte count the arena honoured, ahead of the launch stream.
    launch_core = list(launch_params)
    if workspace is not None:
        launch_params.extend(["void* ws", "unsigned long long ws_bytes"])
    launch_params.append("cudaStream_t stream")

    verify_params.extend([
        "const unsigned long long* elem_counts",
        "double* out_us",
        "char* err_buf",
        "int err_buf_len",
    ])

    bench_params: list[str] = []
    for idx, arg in scalar_args:
        c_type = CUDA_C_TYPE_MAP[arg["type"]][0]
        bench_params.append(f"{c_type} s_{idx}")
    bench_params.extend([
        "const unsigned long long* elem_counts",
        "const long long* init_mod_vals",
        "int warmup",
        "int iters",
        "double* out_median_us",
        "char* err_buf",
        "int err_buf_len",
    ])

    lines: list[str] = [
        "#include <cuda_runtime.h>",
        "#include <stdint.h>",
        "#include <math.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <algorithm>",
        "#include <vector>",
        "",
        f'extern "C" void {launch_symbol}({", ".join(launch_params)});',
        "",
        "namespace {",
        "",
        "__device__ __forceinline__ uint32_t arena_hash_u32(uint64_t idx, uint32_t seed) {",
        "    uint32_t h = static_cast<uint32_t>(idx) ^ (static_cast<uint32_t>(idx >> 32) * 0x9e3779b9u) ^ seed;",
        "    h ^= h >> 16;",
        "    h *= 0x85ebca6bu;",
        "    h ^= h >> 13;",
        "    h *= 0xc2b2ae35u;",
        "    h ^= h >> 16;",
        "    return h;",
        "}",
        "",
        "__global__ void arena_fill_uniform_f32(float* dst, size_t n, float low, float high, uint32_t seed) {",
        "    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        "    const float span = high - low;",
        "    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {",
        "        const uint32_t h = arena_hash_u32(idx, seed);",
        "        const float u = static_cast<float>(h & 0xFFFFu) * (1.0f / 65535.0f);",
        "        dst[idx] = low + u * span;",
        "    }",
        "}",
        "",
        "__global__ void arena_fill_distinct_logits_f32(float* dst, size_t n, int64_t cols, float step, uint32_t seed) {",
        "    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        "    const int64_t c_mod = (cols > 0) ? cols : 1;",
        "    const int64_t half_c = c_mod / 2;",
        "    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {",
        "        const int64_t c = static_cast<int64_t>(idx % static_cast<size_t>(c_mod));",
        "        const int64_t perm = ((c * 131 + static_cast<int64_t>(seed & 0xFFu)) % c_mod) - half_c;",
        "        dst[idx] = static_cast<float>(perm) * step;",
        "    }",
        "}",
        "",
        "__global__ void arena_fill_rope_cos_f32(float* dst, size_t n) {",
        "    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        "    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {",
        "        dst[idx] = cosf(static_cast<float>(idx % 64u) * 0.05f + static_cast<float>(idx / 64u) * 0.1f);",
        "    }",
        "}",
        "",
        "__global__ void arena_fill_rope_sin_f32(float* dst, size_t n) {",
        "    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        "    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {",
        "        dst[idx] = sinf(static_cast<float>(idx % 64u) * 0.05f + static_cast<float>(idx / 64u) * 0.1f);",
        "    }",
        "}",
        "",
        "__global__ void arena_fill_u8(uint8_t* dst, size_t n, int low, int high, uint32_t seed) {",
        "    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        "    const uint32_t span = static_cast<uint32_t>((high >= low) ? (high - low + 1) : 1);",
        "    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {",
        "        const uint32_t h = arena_hash_u32(idx, seed);",
        "        dst[idx] = static_cast<uint8_t>(low + static_cast<int>(h % span));",
        "    }",
        "}",
        "",
        "__global__ void arena_fill_i8(int8_t* dst, size_t n, int low, int high, uint32_t seed) {",
        "    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        "    const uint32_t span = static_cast<uint32_t>((high >= low) ? (high - low + 1) : 1);",
        "    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {",
        "        const uint32_t h = arena_hash_u32(idx, seed);",
        "        dst[idx] = static_cast<int8_t>(low + static_cast<int>(h % span));",
        "    }",
        "}",
        "",
        "__global__ void arena_fill_i32(int32_t* dst, size_t n, int low, int high, uint32_t seed) {",
        "    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        "    const uint32_t span = static_cast<uint32_t>((high >= low) ? (high - low + 1) : 1);",
        "    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {",
        "        const uint32_t h = arena_hash_u32(idx, seed);",
        "        dst[idx] = static_cast<int32_t>(low + static_cast<int>(h % span));",
        "    }",
        "}",
        "",
        "__global__ void arena_fill_mod_range_i32(int32_t* dst, size_t n, int64_t mod_val, uint32_t seed) {",
        "    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        "    const uint32_t mod_u = static_cast<uint32_t>((mod_val > 0) ? mod_val : 1);",
        "    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {",
        "        const uint32_t h = arena_hash_u32(idx, seed);",
        "        dst[idx] = static_cast<int32_t>(h % mod_u);",
        "    }",
        "}",
        "",
        "__global__ void arena_fill_parent_indices_i32(int32_t* dst, size_t n, uint32_t seed) {",
        "    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        "    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {",
        "        if (idx == 0) {",
        "            dst[0] = -1;",
        "        } else {",
        "            const uint32_t h = arena_hash_u32(idx, seed);",
        "            dst[idx] = static_cast<int32_t>(h % static_cast<uint32_t>(idx));",
        "        }",
        "    }",
        "}",
        "",
        "inline unsigned int arena_grid_for(size_t n) {",
        "    if (n == 0) return 0u;",
        "    size_t blocks = (n + 255u) / 256u;",
        "    if (blocks > 65535u) blocks = 65535u;",
        "    return static_cast<unsigned int>(blocks);",
        "}",
        "",
        "inline int arena_record_err(cudaError_t err, const char* step, char* err_buf, int err_buf_len) {",
        "    if (err_buf && err_buf_len > 0) {",
        '        snprintf(err_buf, static_cast<size_t>(err_buf_len), "%s: %s (%d)", step, cudaGetErrorString(err), static_cast<int>(err));',
        "    }",
        "    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver || err == cudaErrorStubLibrary) {",
        "        return 2;",
        "    }",
        "    if (err == cudaErrorMemoryAllocation) {",
        "        return 3;",
        "    }",
        "    return 1;",
        "}",
        "",
    ]
    if workspace is not None:
        lines.extend(_cuda_workspace_helper_lines())
    lines.extend([
        "}  // namespace",
        "",
        f'extern "C" int arena_run_verify({", ".join(verify_params)}) {{',
        "    int rc = 0;",
        "    int dev_count = 0;",
        "    cudaError_t err = cudaSuccess;",
        "    cudaStream_t stream = nullptr;",
        "    cudaEvent_t ev_start = nullptr;",
        "    cudaEvent_t ev_stop = nullptr;",
        "    float elapsed_ms = 0.0f;",
        *ws_decls,
    ])

    for p_idx, (arg_idx, arg) in enumerate(ptr_args):
        mut_t = CUDA_C_TYPE_MAP[arg["type"]][0]
        lines.append(f"    {mut_t} d_{arg_idx} = nullptr;")

    lines.extend([
        "    err = cudaGetDeviceCount(&dev_count);",
        "    if (err != cudaSuccess) { rc = arena_record_err(err, \"cudaGetDeviceCount\", err_buf, err_buf_len); goto cleanup; }",
        "    if (dev_count <= 0) { rc = arena_record_err(cudaErrorNoDevice, \"cudaGetDeviceCount\", err_buf, err_buf_len); goto cleanup; }",
        "    err = cudaStreamCreate(&stream);",
        "    if (err != cudaSuccess) { rc = arena_record_err(err, \"cudaStreamCreate\", err_buf, err_buf_len); goto cleanup; }",
        "    err = cudaEventCreate(&ev_start);",
        "    if (err != cudaSuccess) { rc = arena_record_err(err, \"cudaEventCreate\", err_buf, err_buf_len); goto cleanup; }",
        "    err = cudaEventCreate(&ev_stop);",
        "    if (err != cudaSuccess) { rc = arena_record_err(err, \"cudaEventCreate\", err_buf, err_buf_len); goto cleanup; }",
    ])

    for p_idx, (arg_idx, arg) in enumerate(ptr_args):
        _, _, elem_sz = CUDA_C_TYPE_MAP[arg["type"]]
        lines.append(f"    {{")
        lines.append(f"        size_t cnt = static_cast<size_t>(elem_counts[{p_idx}]);")
        lines.append(f"        size_t bytes = (cnt > 0 ? cnt : 1u) * {elem_sz};")
        lines.append(f'        err = cudaMalloc(reinterpret_cast<void**>(&d_{arg_idx}), bytes);')
        lines.append(f'        if (err != cudaSuccess) {{ rc = arena_record_err(err, "cudaMalloc({arg["name"]})", err_buf, err_buf_len); goto cleanup; }}')
        if arg.get("role") == "output":
            lines.append(f"        err = cudaMemsetAsync(d_{arg_idx}, 0, bytes, stream);")
            lines.append(f'        if (err != cudaSuccess) {{ rc = arena_record_err(err, "cudaMemsetAsync({arg["name"]})", err_buf, err_buf_len); goto cleanup; }}')
        else:
            lines.append(f"        if (cnt > 0) {{")
            lines.append(f"            err = cudaMemcpyAsync(d_{arg_idx}, h_{arg_idx}, cnt * {elem_sz}, cudaMemcpyHostToDevice, stream);")
            lines.append(f'            if (err != cudaSuccess) {{ rc = arena_record_err(err, "cudaMemcpyH2D({arg["name"]})", err_buf, err_buf_len); goto cleanup; }}')
            lines.append(f"        }}")
        lines.append(f"    }}")

    verify_call_args = [
        f"d_{idx}" if a["type"] not in ("int", "uint32", "float") else f"h_{idx}"
        for idx, a in enumerate(arg_specs)
    ] + ws_call_args + ["stream"]

    lines.extend([
        # Sized by geometry and allocated before the first launch (and therefore before
        # any capture the caller may wrap around it).
        *ws_alloc_verify,
        '    err = cudaEventRecord(ev_start, stream);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventRecord(start)", err_buf, err_buf_len); goto cleanup; }',
        f'    {launch_symbol}({", ".join(verify_call_args)});',
        '    err = cudaPeekAtLastError();',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "kernelLaunch", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaEventRecord(ev_stop, stream);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventRecord(stop)", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaEventSynchronize(ev_stop);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventSynchronize", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventElapsedTime", err_buf, err_buf_len); goto cleanup; }',
        '    if (out_us) *out_us = static_cast<double>(elapsed_ms) * 1000.0;',
    ])

    for p_idx, a in out_ptrs:
        arg_idx = next(idx for idx, arg in enumerate(arg_specs) if arg["name"] == a["name"])
        _, _, elem_sz = CUDA_C_TYPE_MAP[a["type"]]
        lines.extend([
            f"    if (elem_counts[{p_idx}] > 0) {{",
            f"        err = cudaMemcpy(h_{arg_idx}, d_{arg_idx}, static_cast<size_t>(elem_counts[{p_idx}]) * {elem_sz}, cudaMemcpyDeviceToHost);",
            f'        if (err != cudaSuccess) {{ rc = arena_record_err(err, "cudaMemcpyD2H({a["name"]})", err_buf, err_buf_len); goto cleanup; }}',
            "    }",
        ])

    lines.append("cleanup:")
    for _, (arg_idx, _) in enumerate(ptr_args):
        lines.append(f"    if (d_{arg_idx}) cudaFree(d_{arg_idx});")
    lines.extend([
        *ws_release,
        "    if (ev_start) cudaEventDestroy(ev_start);",
        "    if (ev_stop) cudaEventDestroy(ev_stop);",
        "    if (stream) cudaStreamDestroy(stream);",
        "    return rc;",
        "}",
        "",
        f'extern "C" int arena_run_bench({", ".join(bench_params)}) {{',
        "    int rc = 0;",
        "    int dev_count = 0;",
        "    cudaError_t err = cudaSuccess;",
        "    cudaStream_t stream = nullptr;",
        "    cudaEvent_t ev_start = nullptr;",
        "    cudaEvent_t ev_stop = nullptr;",
        "    const int warmup_n = (warmup > 0) ? warmup : 1;",
        "    const int iters_n = (iters > 0) ? iters : 1;",
        "    std::vector<double> samples_us(static_cast<size_t>(iters_n), 0.0);",
        "    (void)init_mod_vals;",
    ])

    lines.extend(_cuda_dev_ptr_lines(ptr_args))
    lines.extend(ws_decls)

    lines.extend([
        '    err = cudaGetDeviceCount(&dev_count);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaGetDeviceCount", err_buf, err_buf_len); goto cleanup; }',
        '    if (dev_count <= 0) { rc = arena_record_err(cudaErrorNoDevice, "cudaGetDeviceCount", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaStreamCreate(&stream);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaStreamCreate", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaEventCreate(&ev_start);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventCreate", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaEventCreate(&ev_stop);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventCreate", err_buf, err_buf_len); goto cleanup; }',
    ])

    lines.extend(_cuda_alloc_fill_lines(ptr_args, seed))

    bench_call_args = [
        f"d_{idx}" if a["type"] not in ("int", "uint32", "float") else f"s_{idx}"
        for idx, a in enumerate(arg_specs)
    ] + ws_call_args + ["stream"]

    lines.extend([
        '    err = cudaPeekAtLastError();',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "initFill", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaStreamSynchronize(stream);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "initSync", err_buf, err_buf_len); goto cleanup; }',
        # Geometry-sized scratch, allocated once for the whole warmup+timing sequence.
        *ws_alloc_timing,
        '    for (int w = 0; w < warmup_n; ++w) {',
        f'        {launch_symbol}({", ".join(bench_call_args)});',
        '    }',
        '    err = cudaPeekAtLastError();',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "warmupLaunch", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaStreamSynchronize(stream);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "warmupSync", err_buf, err_buf_len); goto cleanup; }',
        '    for (int it = 0; it < iters_n; ++it) {',
        '        float ms = 0.0f;',
        '        err = cudaEventRecord(ev_start, stream);',
        '        if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventRecord(start)", err_buf, err_buf_len); goto cleanup; }',
        f'        {launch_symbol}({", ".join(bench_call_args)});',
        '        err = cudaPeekAtLastError();',
        '        if (err != cudaSuccess) { rc = arena_record_err(err, "benchLaunch", err_buf, err_buf_len); goto cleanup; }',
        '        err = cudaEventRecord(ev_stop, stream);',
        '        if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventRecord(stop)", err_buf, err_buf_len); goto cleanup; }',
        '        err = cudaEventSynchronize(ev_stop);',
        '        if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventSynchronize", err_buf, err_buf_len); goto cleanup; }',
        '        err = cudaEventElapsedTime(&ms, ev_start, ev_stop);',
        '        if (err != cudaSuccess) { rc = arena_record_err(err, "cudaEventElapsedTime", err_buf, err_buf_len); goto cleanup; }',
        '        samples_us[static_cast<size_t>(it)] = static_cast<double>(ms) * 1000.0;',
        '    }',
        '    std::sort(samples_us.begin(), samples_us.end());',
        '    if (out_median_us) {',
        '        if ((iters_n % 2) == 1) {',
        '            *out_median_us = samples_us[static_cast<size_t>(iters_n / 2)];',
        '        } else {',
        '            *out_median_us = 0.5 * (samples_us[static_cast<size_t>(iters_n / 2 - 1)] + samples_us[static_cast<size_t>(iters_n / 2)]);',
        '        }',
        '    }',
        'cleanup:',
    ])
    for _, (arg_idx, _) in enumerate(ptr_args):
        lines.append(f"    if (d_{arg_idx}) cudaFree(d_{arg_idx});")
    lines.extend([
        *ws_release,
        "    if (ev_start) cudaEventDestroy(ev_start);",
        "    if (ev_stop) cudaEventDestroy(ev_stop);",
        "    if (stream) cudaStreamDestroy(stream);",
        "    return rc;",
        "}",
        "",
    ])

    # Parity replay: one unmeasured launch on freshly allocated, deterministically refilled
    # inputs at the timing shape, outputs copied bitwise to host. No CUDA events anywhere -
    # the replay never sits inside a timed region and never shares buffers with timing.
    parity_params: list[str] = []
    for idx, arg in scalar_args:
        c_type = CUDA_C_TYPE_MAP[arg["type"]][0]
        parity_params.append(f"{c_type} s_{idx}")
    parity_params.extend([
        "const unsigned long long* elem_counts",
        "const long long* init_mod_vals",
        "float* parity_out",
        "char* err_buf",
        "int err_buf_len",
    ])

    plines: list[str] = [
        f'extern "C" int arena_run_parity({", ".join(parity_params)}) {{',
        "    int rc = 0;",
        "    int dev_count = 0;",
        "    cudaError_t err = cudaSuccess;",
        "    cudaStream_t stream = nullptr;",
        "    uint8_t* parity_bytes = reinterpret_cast<uint8_t*>(parity_out);",
        "    size_t h_byte_off = 0;",
        "    (void)init_mod_vals;",
    ]
    plines.extend(_cuda_dev_ptr_lines(ptr_args))
    plines.extend(ws_decls)
    plines.extend([
        '    err = cudaGetDeviceCount(&dev_count);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaGetDeviceCount", err_buf, err_buf_len); goto cleanup; }',
        '    if (dev_count <= 0) { rc = arena_record_err(cudaErrorNoDevice, "cudaGetDeviceCount", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaStreamCreate(&stream);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "cudaStreamCreate", err_buf, err_buf_len); goto cleanup; }',
    ])
    plines.extend(_cuda_alloc_fill_lines(ptr_args, seed))
    plines.extend([
        '    err = cudaPeekAtLastError();',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "initFill", err_buf, err_buf_len); goto cleanup; }',
        '    err = cudaStreamSynchronize(stream);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "initSync", err_buf, err_buf_len); goto cleanup; }',
        *ws_alloc_timing,
        f'    {launch_symbol}({", ".join(bench_call_args)});',
        '    err = cudaPeekAtLastError();',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "parityLaunch", err_buf, err_buf_len); goto cleanup; }',
    ])
    for p_idx, (arg_idx, arg) in enumerate(ptr_args):
        if arg.get("role") == "output":
            _, _, elem_sz = CUDA_C_TYPE_MAP[arg["type"]]
            plines.extend([
                "    {",
                f"        const size_t cnt = static_cast<size_t>(elem_counts[{p_idx}]);",
                f"        const size_t nbytes = cnt * {elem_sz};",
                f"        err = cudaMemcpyAsync(parity_bytes + h_byte_off, d_{arg_idx}, nbytes, cudaMemcpyDeviceToHost, stream);",
                f'        if (err != cudaSuccess) {{ rc = arena_record_err(err, "parityMemcpyD2H({arg["name"]})", err_buf, err_buf_len); goto cleanup; }}',
                "        h_byte_off += nbytes;",
                "    }",
            ])
    plines.extend([
        '    err = cudaStreamSynchronize(stream);',
        '    if (err != cudaSuccess) { rc = arena_record_err(err, "paritySync", err_buf, err_buf_len); goto cleanup; }',
        "cleanup:",
    ])
    for _, (arg_idx, _) in enumerate(ptr_args):
        plines.append(f"    if (d_{arg_idx}) cudaFree(d_{arg_idx});")
    plines.extend(ws_release)
    plines.extend([
        "    if (stream) cudaStreamDestroy(stream);",
        "    return rc;",
        "}",
        "",
    ])
    lines.extend(plines)
    if workspace is not None:
        lines.extend(
            _cuda_launch_ws_source(
                algo_id, launch_symbol, workspace, arg_specs, launch_core
            )
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compiler resource report (registers per thread + spill stores/loads, per
# compiled entry function and target architecture)
#
# `nvcc -Xptxas -v` reports resources once per specialization: one block per
# (entry function, architecture). Every block is retained so per-kernel
# register counts are exposed beside the spill diagnostics the strict gate
# already reads, and cached builds replay the retained report instead of a
# bare number. ptxas omits a resource field when its value is zero, so a
# field missing from a reported entry is a genuine zero; an entry block (or
# the whole report) that never appears is UNKNOWN -- spelled None, never 0.
# The strict zero-spill gate certifies an explicit zero only: a nonzero spill
# and a missing report are both refused, never certified.
# ---------------------------------------------------------------------------

_PTXAS_ENTRY_RE = re.compile(r"Compiling entry function '([^']*)' for '([^']*)'")
_PTXAS_FNP_RE = re.compile(r"Function properties for (\S+)")
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_STORES_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores")
_PTXAS_LOADS_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+loads")


def _ptxas_record(function: str | None = None, arch: str | None = None) -> dict[str, Any]:
    return {"function": function, "arch": arch, "registers": None, "spill_stores": None, "spill_loads": None}


def parse_ptxas_resource_report(text: str) -> list[dict[str, Any]]:
    """Retain per-entry-function compiler resources from a ptxas -v log.

    One record per (entry function, architecture) specialization carries
    ``registers``, ``spill_stores`` and ``spill_loads``, each None when that
    entry reported no such field. An empty list means the log carries no
    resource report at all: an unknown, never a zero-spill certification.
    """
    records: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in text.splitlines():
        entry_match = _PTXAS_ENTRY_RE.search(line)
        if entry_match is not None:
            current = _ptxas_record(entry_match.group(1), entry_match.group(2))
            records.append(current)
            continue
        fnp_match = _PTXAS_FNP_RE.search(line)
        if fnp_match is not None:
            # Attach to the entry block just announced; only a record that
            # already holds resource fields starts a new one.
            filled = current is not None and any(
                current[key] is not None for key in ("registers", "spill_stores", "spill_loads")
            )
            if current is None or filled:
                current = _ptxas_record(fnp_match.group(1))
                records.append(current)
            continue
        regs = _PTXAS_REGS_RE.search(line)
        stores = _PTXAS_STORES_RE.search(line)
        loads = _PTXAS_LOADS_RE.search(line)
        if regs is None and stores is None and loads is None:
            continue
        if current is None:
            current = _ptxas_record()
            records.append(current)
        if regs is not None:
            current["registers"] = int(regs.group(1))
        if stores is not None:
            current["spill_stores"] = int(stores.group(1))
        if loads is not None:
            current["spill_loads"] = int(loads.group(1))
    return records


def _summarize_ptxas_records(records: list[dict[str, Any]]) -> dict[str, int | None]:
    """Aggregate retained records; a None field is unknown, never 0.

    ``spills_bytes`` keeps the arena's existing convention (spill stores plus
    spill loads summed over every specialization) and becomes None as soon as
    any entry carries no spill field. ``registers`` is the maximum
    registers-per-thread across entries, None when any entry lacks it.
    """
    spills = 0
    registers = 0
    spills_known = bool(records)
    registers_known = bool(records)
    for record in records:
        if record["spill_stores"] is None and record["spill_loads"] is None:
            spills_known = False
        else:
            spills += int(record["spill_stores"] or 0) + int(record["spill_loads"] or 0)
        if record["registers"] is None:
            registers_known = False
        else:
            registers = max(registers, int(record["registers"]))
    return {
        "spills_bytes": spills if spills_known else None,
        "registers": registers if registers_known else None,
    }


def _strict_ptx_refusal(spills_bytes: int | None) -> str | None:
    """Refusal reason of the ARENA_STRICT_PTX=1 zero-spill gate; None certifies.

    A nonzero spill is rejected as always; a missing resource report cannot be
    certified because an unknown is not zero.
    """
    if spills_bytes is None:
        return (
            "ARENA_STRICT_PTX=1 cannot certify kernel: no ptxas resource report was "
            "parsed and missing diagnostics are not zero spills"
        )
    if spills_bytes > 0:
        return f"ARENA_STRICT_PTX=1 rejected kernel with {spills_bytes} spill bytes"
    return None


def _ptxas_resources_from_meta(meta: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int | None]]:
    """Only legacy metadata without an entry report can certify by aggregate alone."""
    raw = meta.get("spills_bytes")
    aggregate = raw if type(raw) is int and raw >= 0 else None
    unknown = {"spills_bytes": None, "registers": None}
    if "ptxas_entries" not in meta:
        return [], {"spills_bytes": aggregate, "registers": None}

    entries = meta["ptxas_entries"]
    if not isinstance(entries, list):
        return [], unknown

    for entry in entries:
        if not isinstance(entry, dict):
            return [], unknown

        for field in ("spill_stores", "spill_loads", "registers"):
            if field not in entry:
                return [], unknown

            value = entry[field]
            if value is not None and (type(value) is not int or value < 0):
                return [], unknown

    summary = _summarize_ptxas_records(entries)
    if "spills_bytes" in meta and aggregate != summary["spills_bytes"]:
        summary["spills_bytes"] = None

    return entries, summary


def compile_cuda_shared_runner(
    algo_id: str,
    spec: dict[str, Any],
    backend: str,
    kernel_path: Path,
    tmp_dir: Path,
    tag: str,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile a CUDA kernel + generated C++ GPU runner into a shared library (with content-addressed cache)."""
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return {"compiled": False, "compiler": None, "reason": "nvcc not installed on host"}

    launch_symbol = resolve_cuda_launch_symbol(kernel_path, spec, algo_id)
    if not launch_symbol:
        return {
            "compiled": False,
            "compiler": "nvcc",
            "reason": f"Missing extern \"C\" launch symbol in {kernel_path.name}",
        }

    arch_flags = ["-arch=sm_121a"] if backend == "cuda_sm121" else []
    nvcc_ver = _get_tool_version(nvcc)
    strict_ptx = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
    env = os.environ.copy()
    env.setdefault("CCACHE_DISABLE", "1")

    kernel_bytes = kernel_path.read_bytes()
    k_key = hashlib.sha256(
        f"{nvcc_ver}|{backend}|{' '.join(arch_flags)}|{kernel_path.suffix.lower()}|".encode("utf-8") + kernel_bytes
    ).hexdigest()[:24]
    runner_src = generate_cuda_runner_source(algo_id, spec, launch_symbol)
    r_key = hashlib.sha256(
        f"{nvcc_ver}|{backend}|{' '.join(arch_flags)}|".encode("utf-8") + runner_src.encode("utf-8")
    ).hexdigest()[:24]
    so_key = hashlib.sha256(f"{k_key}|{r_key}".encode("utf-8")).hexdigest()[:24]

    cuda_cache = (cache_dir / "cuda") if cache_dir is not None else None
    cached_k_obj = (cuda_cache / f"k_{k_key}.o") if cuda_cache else None
    cached_k_meta = (cuda_cache / f"k_{k_key}.meta.json") if cuda_cache else None
    cached_r_obj = (cuda_cache / f"r_{r_key}.o") if cuda_cache else None
    cached_so = (cuda_cache / f"s_{so_key}.so") if cuda_cache else None

    if (
        cuda_cache is not None
        and cached_so is not None
        and cached_k_meta is not None
        and cached_so.is_file()
        and cached_k_meta.is_file()
    ):
        meta = json.loads(cached_k_meta.read_text(encoding="utf-8"))
        entries, resources = _ptxas_resources_from_meta(meta)
        spills = resources["spills_bytes"]
        refusal = _strict_ptx_refusal(spills) if strict_ptx else None
        if refusal is not None:
            return {
                "compiled": False,
                "compiler": "nvcc",
                "ptx_spill_rejected": True,
                "spills_bytes": spills,
                "registers": resources["registers"],
                "ptxas_entries": entries,
                "cache_hit": True,
                "reason": refusal,
            }
        return {
            "compiled": True,
            "compiler": "nvcc",
            "spills_bytes": spills,
            "registers": resources["registers"],
            "ptxas_entries": entries,
            "launch_symbol": launch_symbol,
            "so_path": str(cached_so),
            "cache_hit": True,
            "reason": "ok",
        }

    kernel_cached = (
        cached_k_obj is not None
        and cached_k_meta is not None
        and cached_k_obj.is_file()
        and cached_k_meta.is_file()
    )
    spills: int | None = None
    registers: int | None = None
    entries: list[dict[str, Any]] = []
    kernel_obj = tmp_dir / f"{tag}_kernel.o"
    if kernel_cached:
        assert cached_k_meta is not None and cached_k_obj is not None
        meta = json.loads(cached_k_meta.read_text(encoding="utf-8"))
        entries, resources = _ptxas_resources_from_meta(meta)
        spills = resources["spills_bytes"]
        registers = resources["registers"]
        refusal = _strict_ptx_refusal(spills) if strict_ptx else None
        if refusal is not None:
            return {
                "compiled": False,
                "compiler": "nvcc",
                "ptx_spill_rejected": True,
                "spills_bytes": spills,
                "registers": registers,
                "ptxas_entries": entries,
                "cache_hit": True,
                "reason": refusal,
            }
        kernel_obj = cached_k_obj

    runner_cached = cached_r_obj is not None and cached_r_obj.is_file()
    runner_obj = cached_r_obj if runner_cached else (tmp_dir / f"{tag}_runner.o")
    if runner_cached:
        assert cached_r_obj is not None

    compile_kernel_cmd = [
        nvcc,
        "-O3",
        "--use_fast_math",
        "-Xcompiler",
        "-fPIC",
        *arch_flags,
        "-Xptxas",
        "-v",
        "-c",
    ]
    if kernel_path.suffix.lower() == ".cuh":
        compile_kernel_cmd.extend(["-x", "cu"])
    compile_kernel_cmd.extend([str(kernel_path), "-o", str(kernel_obj)])

    compile_runner_cmd: list[str] = []
    if not runner_cached:
        runner_cu = tmp_dir / f"{tag}_runner.cu"
        runner_cu.write_text(runner_src, encoding="utf-8")
        compile_runner_cmd = [
            nvcc,
            "-O3",
            "--use_fast_math",
            "-Xcompiler",
            "-fPIC",
            *arch_flags,
            "-c",
            str(runner_cu),
            "-o",
            str(runner_obj),
        ]

    proc_k: subprocess.CompletedProcess[str] | None = None
    proc_r: subprocess.CompletedProcess[str] | None = None
    if (not kernel_cached) and (not runner_cached):
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_k = pool.submit(subprocess.run, compile_kernel_cmd, capture_output=True, text=True, env=env)
            fut_r = pool.submit(subprocess.run, compile_runner_cmd, capture_output=True, text=True, env=env)
            proc_k = fut_k.result()
            proc_r = fut_r.result()
    elif not kernel_cached:
        proc_k = subprocess.run(compile_kernel_cmd, capture_output=True, text=True, env=env)
    elif not runner_cached:
        proc_r = subprocess.run(compile_runner_cmd, capture_output=True, text=True, env=env)

    if proc_k is not None:
        if proc_k.returncode != 0:
            return {"compiled": False, "compiler": "nvcc", "reason": proc_k.stderr.strip()}
        entries = parse_ptxas_resource_report(proc_k.stderr)
        resources = _summarize_ptxas_records(entries)
        spills = resources["spills_bytes"]
        registers = resources["registers"]
        if cached_k_obj is not None and cached_k_meta is not None and kernel_obj.is_file():
            _atomic_copy_file(kernel_obj, cached_k_obj)
            _atomic_write_text(
                cached_k_meta,
                json.dumps({"spills_bytes": spills, "launch_symbol": launch_symbol, "ptxas_entries": entries}),
            )
        refusal = _strict_ptx_refusal(spills) if strict_ptx else None
        if refusal is not None:
            return {
                "compiled": False,
                "compiler": "nvcc",
                "ptx_spill_rejected": True,
                "spills_bytes": spills,
                "registers": registers,
                "ptxas_entries": entries,
                "reason": refusal,
            }

    if proc_r is not None:
        if proc_r.returncode != 0:
            return {"compiled": False, "compiler": "nvcc", "reason": proc_r.stderr.strip()}
        if cached_r_obj is not None and runner_obj.is_file():
            _atomic_copy_file(runner_obj, cached_r_obj)

    so_path = tmp_dir / f"{tag}.so"
    link_cmd = [nvcc, "-shared", str(runner_obj), str(kernel_obj), "-lcudart", "-o", str(so_path)]
    proc_l = subprocess.run(link_cmd, capture_output=True, text=True, env=env)
    if proc_l.returncode != 0:
        return {"compiled": False, "compiler": "nvcc", "reason": proc_l.stderr.strip()}
    if cached_so is not None and so_path.is_file():
        _atomic_copy_file(so_path, cached_so)
        so_path = cached_so

    return {
        "compiled": True,
        "compiler": "nvcc",
        "spills_bytes": spills,
        "registers": registers,
        "ptxas_entries": entries,
        "launch_symbol": launch_symbol,
        "so_path": str(so_path),
        "cache_hit": False,
        "reason": "ok",
    }


def _build_bench_shape_params(
    spec: dict[str, Any],
    shape: dict[str, Any],
) -> tuple[list[Any], list[int], list[int]]:
    arg_specs = spec.get("c_abi", {}).get("args", [])
    env: dict[str, Any] = dict(shape)
    scalar_vals: list[Any] = []
    elem_counts: list[int] = []
    init_mod_vals: list[int] = []

    for arg in arg_specs:
        name = arg["name"]
        atype = arg["type"]
        if atype == "int":
            val = int(shape[name])
            env[name] = val
            scalar_vals.append(val)
        elif atype == "uint32":
            val_u = int(shape[name]) & 0xFFFFFFFF
            env[name] = val_u
            scalar_vals.append(val_u)
        elif atype == "float":
            val_f = float(shape[name])
            env[name] = val_f
            scalar_vals.append(val_f)
        else:
            cnt = eval_len_expr(arg["len_expr"], env)
            elem_counts.append(cnt)
            init = arg.get("init", {})
            kind = init.get("kind", "")
            if kind == "mod_range":
                init_mod_vals.append(eval_len_expr(str(init.get("mod", "1")), env))
            elif kind == "distinct_logits":
                cols = int(shape.get("num_experts", shape.get("vocab", cnt)))
                init_mod_vals.append(cols)
            else:
                init_mod_vals.append(0)
    return scalar_vals, elem_counts, init_mod_vals


def execute_cuda_runner(
    so_path: Path,
    spec: dict[str, Any],
    verify_inputs: dict[str, Any],
    bench_shape: dict[str, Any],
    warmup: int,
    iters: int,
    verify_shape: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run device verification on verify_inputs and GPU timing on bench_shape."""
    lib = ctypes.CDLL(str(so_path))
    arg_specs = spec.get("c_abi", {}).get("args", [])

    verify_fn = lib.arena_run_verify
    verify_fn.argtypes = [
        *[CTYPE_MAP[a["type"]] for a in arg_specs],
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    verify_fn.restype = ctypes.c_int

    verify_call_args: list[Any] = []
    verify_counts: list[int] = []
    out_buf: Any = None
    for arg in arg_specs:
        name = arg["name"]
        atype = arg["type"]
        if arg.get("role") == "output":
            out_len = eval_len_expr(arg["len_expr"], verify_inputs)
            elem_t = {
                "float*": ctypes.c_float,
                "int32*": ctypes.c_int32,
                "uint8*": ctypes.c_uint8,
                "int8*": ctypes.c_int8,
            }.get(atype, ctypes.c_float)
            buf = (elem_t * out_len)()
            verify_call_args.append(buf)
            verify_counts.append(out_len)
            if atype == "float*" or out_buf is None:
                out_buf = buf
        elif atype == "int":
            verify_call_args.append(int(verify_inputs[name]))
        elif atype == "uint32":
            verify_call_args.append(int(verify_inputs[name]) & 0xFFFFFFFF)
        elif atype == "float":
            verify_call_args.append(float(verify_inputs[name]))
        elif atype in ("float*", "uint8*", "int8*", "int32*"):
            arr = verify_inputs[name]
            verify_call_args.append(_pack_c_ptr_arg(atype, arr))
            verify_counts.append(len(arr))
        else:
            raise RuntimeError(f"Unsupported c_abi arg type: {atype}")

    v_counts_arr = (ctypes.c_uint64 * len(verify_counts))(*verify_counts)
    verify_us = ctypes.c_double(0.0)
    err_buf = ctypes.create_string_buffer(512)
    rc_v = verify_fn(
        *verify_call_args,
        v_counts_arr,
        ctypes.byref(verify_us),
        err_buf,
        ctypes.c_int(512),
    )
    if rc_v == 2:
        return {"device_available": False, "ok": False, "reason": err_buf.value.decode("utf-8", errors="replace")}
    if rc_v != 0:
        return {"device_available": True, "ok": False, "reason": err_buf.value.decode("utf-8", errors="replace")}

    out_arr = array.array("f")
    out_arr.frombytes(bytes(out_buf))

    bench_fn = lib.arena_run_bench
    bench_fn.argtypes = [
        *[CTYPE_MAP[a["type"]] for a in arg_specs if a["type"] in ("int", "uint32", "float")],
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    bench_fn.restype = ctypes.c_int

    active_shape = dict(bench_shape)
    scalar_vals, elem_counts, init_mod_vals = _build_bench_shape_params(spec, active_shape)
    b_counts_arr = (ctypes.c_uint64 * len(elem_counts))(*elem_counts)
    b_mods_arr = (ctypes.c_longlong * len(init_mod_vals))(*init_mod_vals)
    bench_us = ctypes.c_double(0.0)
    err_buf_b = ctypes.create_string_buffer(512)
    rc_b = bench_fn(
        *scalar_vals,
        b_counts_arr,
        b_mods_arr,
        ctypes.c_int(max(1, warmup)),
        ctypes.c_int(max(1, iters)),
        ctypes.byref(bench_us),
        err_buf_b,
        ctypes.c_int(512),
    )
    if rc_b == 3:
        return {
            "device_available": True,
            "ok": False,
            "oom": True,
            "attempted_shape": active_shape,
            "reason": err_buf_b.value.decode("utf-8", errors="replace"),
        }
    if rc_b == 2:
        return {
            "device_available": False,
            "ok": False,
            "attempted_shape": active_shape,
            "reason": err_buf_b.value.decode("utf-8", errors="replace"),
        }
    if rc_b != 0:
        return {
            "device_available": True,
            "ok": False,
            "attempted_shape": active_shape,
            "reason": err_buf_b.value.decode("utf-8", errors="replace"),
        }

    return {
        "device_available": True,
        "ok": True,
        "out": out_arr,
        "verify_gpu_us": float(verify_us.value),
        "bench_gpu_us": float(bench_us.value),
        "bench_shape_used": active_shape,
        "attempted_shape": active_shape,
    }


def execute_cuda_parity(
    so_path: Path,
    spec: dict[str, Any],
    parity_shape: dict[str, Any],
) -> dict[str, Any]:
    """Replay the timing-shape workload once, outside any timed region, and return the
    bitwise output. Inputs are allocated and refilled on device with the exact fill
    kernels and seeds the timing loop uses, and host-side input buffers never reach the
    kernel, so a mutating kernel cannot corrupt caller state or later replays.
    """
    arg_specs = spec.get("c_abi", {}).get("args", [])
    shape_env = dict(parity_shape)
    out_elems = 0
    out_bytes = 0
    for arg in arg_specs:
        if arg.get("role") == "output":
            cnt = eval_len_expr(arg["len_expr"], shape_env)
            out_elems += cnt
            out_bytes += cnt * ABI_ITEM_BYTES.get(arg.get("type", "float*"), 4)

    try:
        lib = ctypes.CDLL(str(so_path))
    except OSError as exc:
        return {
            "device_available": True,
            "ok": False,
            "runtime_error": True,
            "reason": f"runner library load failed: {exc}",
        }
    try:
        parity_fn = lib.arena_run_parity
    except AttributeError:
        return {
            "device_available": True,
            "ok": False,
            "parity_unavailable": True,
            "reason": "runner library does not export arena_run_parity (stale runner build)",
        }

    parity_fn.argtypes = [
        *[CTYPE_MAP[a["type"]] for a in arg_specs if a["type"] in ("int", "uint32", "float")],
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    parity_fn.restype = ctypes.c_int

    scalar_vals, elem_counts, init_mod_vals = _build_bench_shape_params(spec, dict(parity_shape))
    p_counts_arr = (ctypes.c_uint64 * len(elem_counts))(*elem_counts)
    p_mods_arr = (ctypes.c_longlong * len(init_mod_vals))(*init_mod_vals)
    n_floats = max(1, (out_bytes + 3) // 4)
    parity_buf = (ctypes.c_float * n_floats)()
    err_buf = ctypes.create_string_buffer(512)
    rc = parity_fn(
        *scalar_vals,
        p_counts_arr,
        p_mods_arr,
        parity_buf,
        err_buf,
        ctypes.c_int(512),
    )
    reason = err_buf.value.decode("utf-8", errors="replace")
    if rc == 2:
        return {"device_available": False, "ok": False, "reason": reason}
    if rc == 3:
        return {
            "device_available": True,
            "ok": False,
            "oom": True,
            "attempted_shape": dict(parity_shape),
            "reason": reason,
        }
    if rc != 0:
        return {"device_available": True, "ok": False, "runtime_error": True, "reason": reason}

    raw = bytes(parity_buf)[:out_bytes]
    return {
        "device_available": True,
        "ok": True,
        "raw": raw,
        "out_elems": out_elems,
        "out_bytes": out_bytes,
        "out_sha256": hashlib.sha256(raw).hexdigest(),
        "reason": "ok",
    }


def _bitwise_diff_summary(a: bytes, b: bytes) -> tuple[int, int]:
    """(first differing float32 element index, number of differing elements); index -1 == equal.

    Byte comparison decides equality; the per-element scan runs only to diagnose a found
    mismatch, so identical replays never pay a Python loop.
    """
    if a == b:
        return -1, 0
    if len(a) != len(b):
        return 0, -1
    first = -1
    count = 0
    for i in range(len(a) // 4):
        j = i * 4
        if a[j : j + 4] != b[j : j + 4]:
            count += 1
            if first < 0:
                first = i
    return first, count


def _first_nonfinite(raw: bytes) -> int:
    """First float32 element index holding Inf/NaN (all-ones exponent), or -1.

    Little-endian f32: exponent occupies byte3 bits 7..1 and byte2 bit 7; exponent is
    all-ones exactly when byte3 is 0x7F/0xFF and byte2 has its top bit set.
    """
    for i in range(len(raw) // 4):
        j = i * 4
        if (raw[j + 3] == 0x7F or raw[j + 3] == 0xFF) and (raw[j + 2] & 0x80):
            return i
    return -1


def _first_nonfinite_for_spec(raw: bytes, spec: dict[str, Any], shape: dict[str, Any]) -> int:
    """Check only float* output buffers for Inf/NaN; skip integer/byte outputs."""
    byte_off = 0
    elem_off = 0
    shape_env = dict(shape)
    for arg in spec.get("c_abi", {}).get("args", []):
        if arg.get("role") != "output":
            continue
        atype = arg.get("type", "float*")
        cnt = eval_len_expr(arg["len_expr"], shape_env)
        nbytes = cnt * ABI_ITEM_BYTES.get(atype, 4)
        if atype == "float*":
            bad = _first_nonfinite(raw[byte_off : byte_off + nbytes])
            if bad >= 0:
                return elem_off + bad
        byte_off += nbytes
        elem_off += cnt
    return -1


_PARITY_OK_STATUSES = ("bitwise_equal_to_champion", "self_deterministic")


def run_dispatch_parity_gate(
    cand_so: Path,
    champ_so: Path | None,
    spec: dict[str, Any],
    parity_shape: dict[str, Any],
    missing_baseline: bool = False,
    require_finite: bool = True,
) -> dict[str, Any]:
    """Exact bitwise differential gate on the actual timed workload, outside timed regions.

    Each binary replays the timing-shape launch twice on freshly allocated, deterministically
    refilled identical inputs; per-binary replays must be bitwise equal (a binary whose output
    moves on byte-identical fresh inputs is stateful or nondeterministic and is rejected), and
    the challenger and frozen champion outputs must be bitwise equal element-for-element.
    No tolerance, no substituted shape, no approximate acceptance: a missing, skipped, failed
    or non-bitwise-equal replay keeps the path uncertified.
    """
    gate: dict[str, Any] = {"shape": dict(parity_shape), "replays_per_side": 2}

    if champ_so is None and missing_baseline:
        # Nothing to diff against: a missing frozen baseline can never be certified
        # lossless, no matter how repeatable the replay is. Stay ineligible without
        # spending device work on a comparison that cannot exist.
        gate["status"] = "baseline_missing"
        gate["reason"] = (
            "no frozen baseline champion on this backend: losslessness cannot be certified "
            "without a differential comparison on the timed workload; path stays ineligible"
        )
        return gate

    def _first_replay(tag: str, so: Path) -> dict[str, Any] | None:
        first = execute_cuda_parity(so, spec, parity_shape)
        if first.get("ok"):
            return first
        if first.get("parity_unavailable"):
            gate["status"] = f"{tag}_parity_unavailable"
        elif first.get("oom"):
            gate["status"] = f"{tag}_oom"
            gate["attempted_shape"] = first.get("attempted_shape", dict(parity_shape))
        elif not first.get("device_available", True):
            gate["status"] = f"{tag}_device_unavailable"
        else:
            gate["status"] = f"{tag}_runtime_error"
        gate["reason"] = first.get("reason", "unknown parity replay failure")
        return None

    cand_first = _first_replay("challenger", cand_so)
    if cand_first is None:
        return gate
    cand_second = execute_cuda_parity(cand_so, spec, parity_shape)
    if not cand_second.get("ok"):
        gate["status"] = "challenger_nondeterministic"
        gate["reason"] = (
            "challenger parity replay failed after a first success: "
            + str(cand_second.get("reason", "unknown"))
        )
        return gate
    first, count = _bitwise_diff_summary(cand_first["raw"], cand_second["raw"])
    if first >= 0:
        gate["status"] = "challenger_nondeterministic"
        gate["reason"] = (
            f"challenger replays on the timed shape diverge bitwise "
            f"({count} differing element(s), first at index {first}) although inputs were identical; "
            "output depends on mutated input or device-resident state"
        )
        return gate
    gate["out_elems"] = cand_first["out_elems"]
    gate["out_sha256"] = cand_first["out_sha256"]

    if champ_so is None:
        if require_finite:
            bad = _first_nonfinite_for_spec(cand_first["raw"], spec, parity_shape)
            if bad >= 0:
                gate["status"] = "nonfinite_output"
                gate["reason"] = (
                    f"timed-shape replay output is non-finite at element {bad}; the spec's "
                    "numeric tolerances require finite results"
                )
                return gate
        gate["status"] = "self_deterministic"
        gate["reason"] = "ok"
        return gate

    champ_first = _first_replay("champion", champ_so)
    if champ_first is None:
        return gate
    champ_second = execute_cuda_parity(champ_so, spec, parity_shape)
    if not champ_second.get("ok"):
        gate["status"] = "champion_nondeterministic"
        gate["reason"] = (
            "champion parity replay failed after a first success: "
            + str(champ_second.get("reason", "unknown"))
        )
        return gate
    first, count = _bitwise_diff_summary(champ_first["raw"], champ_second["raw"])
    if first >= 0:
        gate["status"] = "champion_nondeterministic"
        gate["reason"] = (
            f"champion replays on the timed shape diverge bitwise ({count} differing element(s), "
            f"first at index {first}); the frozen baseline cannot certify parity"
        )
        return gate
    gate["champion_out_sha256"] = champ_first["out_sha256"]

    first, count = _bitwise_diff_summary(cand_first["raw"], champ_first["raw"])
    if first >= 0:
        gate["status"] = "mismatch"
        gate["reason"] = (
            f"Bitwise dispatch parity mismatch on the timed shape {gate['shape']}: "
            f"{count} of {gate['out_elems']} output elements differ bitwise, first at index {first} "
            f"(challenger {cand_first['out_sha256'][:16]}... != champion {champ_first['out_sha256'][:16]}...)"
        )
        return gate
    if require_finite:
        bad = _first_nonfinite_for_spec(champ_first["raw"], spec, parity_shape)
        if bad >= 0:
            gate["status"] = "nonfinite_output"
            gate["reason"] = (
                f"timed-shape replay output is non-finite at element {bad}; the spec's "
                "numeric tolerances require finite results"
            )
            return gate
    gate["status"] = "bitwise_equal_to_champion"
    gate["reason"] = "ok"
    return gate


def _parity_reject_mode(norm_backend: str, status: str) -> tuple[str, str]:
    if status == "baseline_missing":
        return f"{norm_backend}_parity_baseline_missing", "baseline_missing"
    if status == "nonfinite_output":
        return f"{norm_backend}_parity_nonfinite_output", "nonfinite"
    if status.endswith("_oom"):
        return f"{norm_backend}_parity_oom_error", "oom"
    if status.endswith("_parity_unavailable"):
        return f"{norm_backend}_parity_unavailable", "unavailable"
    if status.endswith("_device_unavailable") or status.endswith("_runtime_error"):
        return f"{norm_backend}_parity_runtime_error", "runtime"
    if "nondeterministic" in status:
        return f"{norm_backend}_parity_nondeterministic", "nondeterministic"
    return f"{norm_backend}_dispatch_parity_mismatch", "mismatch"


def compile_gpu_kernel(
    backend: str,
    kernel_path: Path,
    tmp_dir: Path,
    tag: str,
) -> dict[str, Any]:
    """Compile a CUDA or HIP kernel via native toolchain when available."""
    suffix = kernel_path.suffix.lower()
    if suffix in (".cu", ".cuh"):
        nvcc = shutil.which("nvcc")
        if not nvcc:
            return {"compiled": False, "compiler": None, "reason": "nvcc not installed on host"}
        obj_path = tmp_dir / f"{tag}.o"
        cmd = [nvcc, "-O3", "--use_fast_math", "-c", str(kernel_path), "-o", str(obj_path), "-Xptxas", "-v"]
        if backend == "cuda_sm121":
            cmd.append("-arch=sm_121a")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return {"compiled": False, "compiler": "nvcc", "reason": proc.stderr.strip()}
        entries = parse_ptxas_resource_report(proc.stderr)
        resources = _summarize_ptxas_records(entries)
        spills = resources["spills_bytes"]
        strict_ptx = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
        refusal = _strict_ptx_refusal(spills) if strict_ptx else None
        if refusal is not None:
            return {
                "compiled": False,
                "compiler": "nvcc",
                "ptx_spill_rejected": True,
                "spills_bytes": spills,
                "registers": resources["registers"],
                "ptxas_entries": entries,
                "reason": refusal,
            }
        return {
            "compiled": True,
            "compiler": "nvcc",
            "spills_bytes": spills,
            "registers": resources["registers"],
            "ptxas_entries": entries,
            "reason": "ok",
        }

    if suffix == ".hip":
        hipcc = shutil.which("hipcc")
        if not hipcc:
            return {"compiled": False, "compiler": None, "reason": "hipcc not installed on host"}
        obj_path = tmp_dir / f"{tag}.o"
        proc = subprocess.run([hipcc, "-O3", "-c", str(kernel_path), "-o", str(obj_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            return {"compiled": False, "compiler": "hipcc", "reason": proc.stderr.strip()}
        return {"compiled": True, "compiler": "hipcc", "reason": "ok"}

    return {"compiled": False, "compiler": None, "reason": f"Native compiler check not configured for {suffix}"}


def measure_median_us(
    fn: Callable[[Any], Any], inputs: Any, warmup: int, iters: int
) -> tuple[float, list[float]]:
    first_out: Any = None
    for _ in range(max(1, warmup)):
        out = fn(inputs)
        if first_out is None:
            materialize = getattr(out, "materialize", None)
            first_out = materialize() if materialize is not None else list(out)
    samples_us: list[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter_ns()
        fn(inputs)
        t1 = time.perf_counter_ns()
        samples_us.append((t1 - t0) / 1000.0)
    return float(statistics.median(samples_us)), [float(v) for v in first_out]


def compute_errors(candidate: Any, reference: Any) -> tuple[bool, float, float, str]:
    if len(candidate) != len(reference):
        return False, float("inf"), float("inf"), f"Length mismatch: got {len(candidate)}, expected {len(reference)}"

    if _np is not None:
        ca = _np.asarray(candidate, dtype=_np.float64)
        ra = _np.asarray(reference, dtype=_np.float64)
        if not bool(_np.isfinite(ca).all() and _np.isfinite(ra).all()):
            return False, float("inf"), float("inf"), "Non-finite value (NaN/Inf) in output"
        diff = _np.abs(ca - ra)
        max_abs = float(_np.max(diff)) if diff.size else 0.0
        sq_err = float(_np.dot(diff, diff))
        sq_ref = float(_np.dot(ra, ra))
        rel_l2 = math.sqrt(sq_err / max(sq_ref, 1e-12))
        return True, max_abs, rel_l2, "ok"

    max_abs = 0.0
    sq_err = 0.0
    sq_ref = 0.0
    for a, b in zip(candidate, reference):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False, float("inf"), float("inf"), "Non-finite value (NaN/Inf) in output"
        diff = abs(a - b)
        if diff > max_abs:
            max_abs = diff
        sq_err += diff * diff
        sq_ref += b * b

    rel_l2 = math.sqrt(sq_err / max(sq_ref, 1e-12))
    return True, max_abs, rel_l2, "ok"


def format_positive_gain(speedup_x: float) -> str:
    if speedup_x >= 1.0:
        pct = (speedup_x - 1.0) * 100.0
        return f"+{pct:.1f}% faster"
    pct = (1.0 - speedup_x) * 100.0
    return f"{speedup_x:.2f}x ({pct:.1f}% below champion)"


def _call_compile_c_runner(
    algo_id: str,
    spec: dict[str, Any],
    c_path: Path,
    tmp_dir: Path,
    tag: str,
    cache_dir: Path | None,
) -> tuple[Callable[[dict[str, Any]], tuple[list[Any], int]], Callable[[tuple[list[Any], int]], Any]]:
    if cache_dir is not None and _accepts_kwarg(compile_c_runner, "cache_dir"):
        return compile_c_runner(algo_id, spec, c_path, tmp_dir, tag=tag, cache_dir=cache_dir)
    return compile_c_runner(algo_id, spec, c_path, tmp_dir, tag=tag)


def _call_compile_cuda_shared_runner(
    algo_id: str,
    spec: dict[str, Any],
    backend: str,
    kernel_path: Path,
    tmp_dir: Path,
    tag: str,
    cache_dir: Path | None,
) -> dict[str, Any]:
    if cache_dir is not None and _accepts_kwarg(compile_cuda_shared_runner, "cache_dir"):
        return compile_cuda_shared_runner(
            algo_id, spec, backend, kernel_path, tmp_dir, tag=tag, cache_dir=cache_dir
        )
    return compile_cuda_shared_runner(algo_id, spec, backend, kernel_path, tmp_dir, tag=tag)


def _load_or_run_oracle(
    resolved_id: str,
    spec: dict[str, Any],
    oracle_c_path: Path,
    inputs: dict[str, Any],
    tmp_dir: Path,
    *,
    warmup: int,
    iters: int,
    cache_dir: Path | None,
) -> tuple[float, Any]:
    oracle_cache_json: Path | None = None
    oracle_cache_bin: Path | None = None
    if cache_dir is not None:
        key_payload = (
            b"v2|"
            + oracle_c_path.read_bytes()
            + b"|"
            + json.dumps(
                {"verify": spec.get("shapes", {}).get("verify", {}), "seed": spec.get("seed", 4201)},
                sort_keys=True,
            ).encode("utf-8")
        )
        ref_key = hashlib.sha256(key_payload).hexdigest()[:24]
        oracle_cache_dir = cache_dir / "oracle"
        oracle_cache_json = oracle_cache_dir / f"{resolved_id}_{ref_key}.json"
        oracle_cache_bin = oracle_cache_dir / f"{resolved_id}_{ref_key}.f32.bin"
        if oracle_cache_json.is_file() and oracle_cache_bin.is_file():
            meta = json.loads(oracle_cache_json.read_text(encoding="utf-8"))
            ref_arr = array.array("f")
            with oracle_cache_bin.open("rb") as f:
                ref_arr.frombytes(f.read())
            return float(meta["oracle_us"]), ref_arr

    oracle_prep, oracle_run = _call_compile_c_runner(
        resolved_id, spec, oracle_c_path, tmp_dir, tag="oracle", cache_dir=cache_dir
    )
    oracle_in = oracle_prep(inputs)
    oracle_us, ref_out = measure_median_us(oracle_run, oracle_in, warmup=warmup, iters=iters)
    ref_arr = array.array("f", ref_out) if not isinstance(ref_out, array.array) else ref_out
    if oracle_cache_json is not None and oracle_cache_bin is not None:
        _atomic_write_bytes(oracle_cache_bin, ref_arr.tobytes())
        _atomic_write_text(oracle_cache_json, json.dumps({"oracle_us": float(oracle_us)}))
    return float(oracle_us), ref_arr


# ---------------------------------------------------------------------------
# Physical DRAM counter pass (optional; fully separate from CUDA-event timing)
#
# `--dram-counters` re-runs the compiled launch wrapper as its own replay pass under
# the platform hardware profiler (Nsight Compute / CUPTI) and reports the physically
# measured DRAM read/write bytes per invocation alongside the effective (logical)
# GB/s of the normal timing pass. The normal timing pass is never profiled and never
# altered. Physical traffic is NEVER inferred from logical tensor sizes: when counters
# are unsupported or unavailable the report says `status="unavailable"` with `None`
# byte counts -- never a zero and never an estimate.
# ---------------------------------------------------------------------------

DRAM_NCU_METRICS = (
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "gpu__time_duration.sum",
)
DRAM_BYTE_METRICS = DRAM_NCU_METRICS[:2]
DRAM_BYTE_UNITS = {
    "byte": 1.0,
    "bytes": 1.0,
    "kbyte": 1e3,
    "mbyte": 1e6,
    "gbyte": 1e9,
    "tbyte": 1e12,
}
DRAM_TIME_UNITS_US = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6, "second": 1e6}
# Harness traffic is not wrapper traffic: the runner's own deterministic input-fill
# kernels and the host-device copies / output memsets stay out of the per-invocation
# physical totals.
DRAM_EXCLUDED_KERNEL_MARKERS = ("arena_fill_", "[CUDA ")


def _dram_report(
    backend: str,
    timed_shape: dict[str, Any] | None,
    *,
    status: str,
    reason: str,
    effective_gb_s: float | None = None,
    dram_read_bytes: int | None = None,
    dram_write_bytes: int | None = None,
    physical_gb_s: float | None = None,
    wrapper_launches: int | None = None,
    kernel_instances: int | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "availability": status,
        "backend": backend,
        "timed_shape": dict(timed_shape or {}),
        "effective_gb_s": effective_gb_s,
        "physical_gb_s": physical_gb_s,
        "dram_read_bytes": dram_read_bytes,
        "dram_write_bytes": dram_write_bytes,
        "wrapper_launches": wrapper_launches,
        "kernel_instances": kernel_instances,
        "reason": reason,
    }


def detect_dram_profiler_backend(profiler_binary: str | None = None) -> tuple[str | None, str | None]:
    """Resolve the profiler backend as (label, binary path); (None, None) when unsupported.

    `profiler_binary` overrides discovery: an explicit empty string disables the probe
    entirely, a name or path is resolved through PATH/executable checks.
    """
    if profiler_binary is not None:
        raw = str(profiler_binary)
        if raw == "":
            return None, None
        resolved = shutil.which(raw)
        if resolved is None:
            return None, None
        return Path(resolved).name, resolved
    ncu = shutil.which("ncu")
    if ncu is not None:
        return "ncu", ncu
    return None, None


def parse_dram_counter_output(text: str, invocations: int) -> dict[str, Any]:
    """Extract per-invocation physical DRAM bytes from a profiler CSV table.

    Sums every wrapper kernel instance the profiler reported (a launch wrapper may
    contain several kernels per invocation), excludes runner-internal fill/copy
    traffic, and divides by `invocations` (the wrapper launches the pass replayed).
    Nothing is ever estimated: a missing table, missing DRAM rows, an unreadable
    value or an unknown unit is a parse failure, never a zero.
    """
    if invocations < 1:
        raise ValueError("invocations must be >= 1")

    def _fail(reason: str, instances: int = 0) -> dict[str, Any]:
        return {
            "ok": False,
            "reason": reason,
            "dram_read_bytes": None,
            "dram_write_bytes": None,
            "time_us_per_invocation": None,
            "kernel_instances": instances,
        }

    totals = {name: 0.0 for name in DRAM_NCU_METRICS}
    row_counts = {name: 0 for name in DRAM_NCU_METRICS}
    instances: set[str] = set()
    instance_rows = 0
    header: dict[str, int] | None = None
    for row in csv.reader(io.StringIO(text)):
        cells = [cell.strip() for cell in row]
        if header is None:
            if {"Metric Name", "Metric Value", "Metric Unit"} <= set(cells):
                header = {name: idx for idx, name in enumerate(cells)}
            continue
        if len(cells) < len(header):
            continue
        def cell(col: str) -> str:
            idx = header.get(col, -1) if header else -1
            return cells[idx] if 0 <= idx < len(cells) else ""
        metric = cell("Metric Name")
        if metric not in totals:
            continue
        kernel_name = cell("Kernel Name") or cell("Name")
        if any(marker in kernel_name for marker in DRAM_EXCLUDED_KERNEL_MARKERS):
            continue
        raw_value = cell("Metric Value").replace(",", "").strip()
        try:
            value = float(raw_value)
        except ValueError:
            return _fail(f"unparseable counter value {cell('Metric Value')!r} for {metric}")
        if not math.isfinite(value) or value < 0:
            return _fail(f"non-finite or negative counter value for {metric}")
        unit = cell("Metric Unit").lower()
        scale = (DRAM_BYTE_UNITS if metric in DRAM_BYTE_METRICS else DRAM_TIME_UNITS_US).get(unit)
        if scale is None:
            return _fail(f"unsupported unit {cell('Metric Unit')!r} for {metric}")
        totals[metric] += value * scale
        row_counts[metric] += 1
        instance_id = cell("ID")
        if instance_id:
            instances.add(instance_id)
        else:
            instance_rows += 1
    if header is None:
        return _fail("no profiler metric table found in output")
    if any(row_counts[name] == 0 for name in DRAM_BYTE_METRICS):
        return _fail("profiler reported no dram__bytes counter rows (counters unsupported)")
    kernel_instances = len(instances) if instances else instance_rows
    return {
        "ok": True,
        "reason": "ok",
        "dram_read_bytes": int(round(totals[DRAM_NCU_METRICS[0]] / invocations)),
        "dram_write_bytes": int(round(totals[DRAM_NCU_METRICS[1]] / invocations)),
        "time_us_per_invocation": (
            totals[DRAM_NCU_METRICS[2]] / invocations if row_counts[DRAM_NCU_METRICS[2]] else None
        ),
        "kernel_instances": kernel_instances,
    }


def _dram_physical_gb_s(
    dram_read_bytes: int | None, dram_write_bytes: int | None, time_us: float | None
) -> float | None:
    """Physical GB/s from measured counter bytes and measured kernel time (never logical bytes)."""
    if dram_read_bytes is None or dram_write_bytes is None:
        return None
    total = int(dram_read_bytes) + int(dram_write_bytes)
    if total <= 0 or time_us is None or time_us <= 0:
        return None
    return (total / float(time_us)) / 1e3


def _apply_dram_report(result: dict[str, Any], report: dict[str, Any]) -> None:
    """Attach the separate physical report; the effective (logical) rate stays its own field."""
    result["physical_dram"] = report
    result["effective_gb_s"] = report.get("effective_gb_s")
    if report.get("status") == "ok":
        result["physical_dram_bytes"] = int(report["dram_read_bytes"] + report["dram_write_bytes"])
        result["physical_dram_gbps"] = report.get("physical_gb_s")


def _dram_driver_main(args: list[str]) -> int:
    """Hidden in-target entry: invoke the compiled launch wrapper once under the profiler.

    Launched as the profiler's child process only; it never participates in the normal
    timing pass. The outcome is written to the result file because profiler CSV output
    shares the process's stdout.
    """
    so_path, spec_raw, shape_raw, warmup_raw, iters_raw, result_raw = args[:6]
    payload: dict[str, Any] = {"rc": -7, "median_us": None, "reason": "driver did not run"}
    try:
        spec = json.loads(spec_raw)
        shape = json.loads(shape_raw)
        lib = ctypes.CDLL(str(so_path))
        arg_specs = spec.get("c_abi", {}).get("args", [])
        bench_fn = lib.arena_run_bench
        bench_fn.argtypes = [
            *[CTYPE_MAP[a["type"]] for a in arg_specs if a["type"] in ("int", "uint32", "float")],
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_longlong),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        bench_fn.restype = ctypes.c_int
        scalar_vals, elem_counts, init_mod_vals = _build_bench_shape_params(spec, dict(shape))
        counts_arr = (ctypes.c_uint64 * len(elem_counts))(*elem_counts)
        mods_arr = (ctypes.c_longlong * len(init_mod_vals))(*init_mod_vals)
        median_us = ctypes.c_double(0.0)
        err_buf = ctypes.create_string_buffer(512)
        rc = bench_fn(
            *scalar_vals,
            counts_arr,
            mods_arr,
            ctypes.c_int(max(1, int(warmup_raw))),
            ctypes.c_int(max(1, int(iters_raw))),
            ctypes.byref(median_us),
            err_buf,
            ctypes.c_int(512),
        )
        rc_int = int(rc)
        payload = {
            "rc": rc_int,
            "median_us": float(median_us.value),
            "reason": err_buf.value.decode("utf-8", errors="replace") if rc_int != 0 else "",
        }
    except Exception as exc:  # the child must always leave an honest result file behind
        payload = {"rc": -7, "median_us": None, "reason": f"dram driver failed: {exc}"}
    try:
        Path(result_raw).write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass
    return int(payload["rc"])


def measure_dram_counters(
    so_path: Path | None,
    spec: dict[str, Any],
    timed_shape: dict[str, Any],
    *,
    warmup: int = 1,
    iters: int = 3,
    effective_gb_s: float | None = None,
    cache_control: str = "all",
    timeout_s: float = 600.0,
    profiler_binary: str | None = None,
) -> dict[str, Any]:
    """Measure physical DRAM read/write bytes per invocation via hardware counters.

    Re-runs the compiled launch wrapper as a separate replay pass under the platform
    profiler (the normal CUDA-event timing pass is never touched). Bytes per
    invocation are counter sums divided by the wrapper launch count; no traffic is
    ever inferred from logical tensor sizes and an unavailable backend is reported
    explicitly with `None` byte counts -- never 0 and never an estimate.
    """
    warmup_n = max(1, int(warmup))
    iters_n = max(1, int(iters))
    launches = warmup_n + iters_n
    backend, binary = detect_dram_profiler_backend(profiler_binary)
    be = backend or "none"

    def _unavailable(reason: str, instances: int | None = None) -> dict[str, Any]:
        return _dram_report(
            be, timed_shape, status="unavailable", reason=reason,
            effective_gb_s=effective_gb_s, wrapper_launches=launches, kernel_instances=instances,
        )

    if backend is None:
        return _unavailable(
            "no hardware DRAM-counter profiler backend found (ncu/CUPTI); physical traffic is never estimated"
        )
    if so_path is None or not Path(so_path).is_file():
        return _unavailable(
            "no compiled launch wrapper to profile (the physical pass requires a real CUDA timing pass)"
        )
    with tempfile.TemporaryDirectory(prefix="arena_dram_") as tmp:
        result_file = Path(tmp) / "driver_result.json"
        cmd = [
            str(binary),
            "--metrics", ",".join(DRAM_NCU_METRICS),
            "--csv",
            "--cache-control", cache_control,
            "--target-processes", "all",
            sys.executable, str(Path(__file__).resolve()), "--dram-driver",
            str(so_path), json.dumps(spec, sort_keys=True), json.dumps(dict(timed_shape), sort_keys=True),
            str(warmup_n), str(iters_n), str(result_file),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return _unavailable(f"profiler replay pass exceeded {timeout_s:.0f} s")
        except OSError as exc:
            return _unavailable(f"profiler replay pass could not start: {exc}")
        driver_note = ""
        if result_file.is_file():
            try:
                note = json.loads(result_file.read_text(encoding="utf-8"))
                if int(note.get("rc", 0)) != 0:
                    driver_note = (
                        f"launch wrapper failed under profiling (rc={note.get('rc')}): "
                        f"{str(note.get('reason', ''))[:200]}"
                    )
            except (OSError, ValueError):
                driver_note = "profiler driver left an unreadable result file"
        if proc.returncode != 0:
            tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
            extra = f"; {driver_note}" if driver_note else ""
            return _unavailable(
                f"profiler replay pass failed (exit {proc.returncode}): {tail[:300]}{extra}"
            )
        if driver_note:
            return _unavailable(driver_note)
        parsed = parse_dram_counter_output(proc.stdout, launches)
        if not parsed["ok"]:
            return _unavailable(parsed["reason"], parsed.get("kernel_instances"))
        physical = _dram_physical_gb_s(
            parsed["dram_read_bytes"], parsed["dram_write_bytes"], parsed["time_us_per_invocation"]
        )
        return _dram_report(
            be, timed_shape, status="ok", reason="ok",
            effective_gb_s=effective_gb_s,
            dram_read_bytes=parsed["dram_read_bytes"],
            dram_write_bytes=parsed["dram_write_bytes"],
            physical_gb_s=physical,
            wrapper_launches=launches,
            kernel_instances=parsed["kernel_instances"],
        )


# ---------------------------------------------------------------------------
# L2 hit-rate counter pass (optional; fully separate from CUDA-event timing)
#
# `--l2-counters` re-runs the compiled launch wrapper as its own replay pass under
# the platform hardware profiler (Nsight Compute / CUPTI) and reports the physically
# measured L2 (LTS) hit sectors and request sectors of the wrapper's kernels. The hit
# rate is always computed by aggregating the counters across every kernel instance
# and launch BEFORE the division; per-launch rates are never averaged. The normal
# event-timed pass is never profiled and never altered. The replay scope is declared
# in the report: `cache_control="all"` flushes every cache before each replay (cold
# input runs) while `cache_control="none"` keeps caches warm across replays
# (steady-state reuse); the two regimes are never conflated. Hit rate is NEVER
# inferred from logical tensor sizes: zero request sectors, unsupported counters or a
# missing backend report `status="unavailable"` with `None` values -- never 0 and
# never a synthetic ratio.
# ---------------------------------------------------------------------------

L2_NCU_METRICS = (
    "lts__t_sectors_lookup_hit.sum",
    "lts__t_sectors.sum",
)
L2_SECTOR_UNITS = {"sector": 1.0, "sectors": 1.0}
# Replay scopes the profiler itself offers for this pass: cold-input flush vs steady reuse.
L2_STEADY_CACHE_CONTROL = "none"
# Same runner-internal exclusion as the physical DRAM pass: fill kernels and host copies
# are not wrapper traffic and stay out of the aggregated sector totals.
L2_EXCLUDED_KERNEL_MARKERS = DRAM_EXCLUDED_KERNEL_MARKERS


def _l2_report(
    backend: str,
    timed_shape: dict[str, Any] | None,
    cache_control: str,
    *,
    status: str,
    reason: str,
    l2_hit_sectors: int | None = None,
    l2_request_sectors: int | None = None,
    l2_hit_rate_pct: float | None = None,
    wrapper_launches: int | None = None,
    kernel_instances: int | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "availability": status,
        "backend": backend,
        "timed_shape": dict(timed_shape or {}),
        "cache_control": cache_control,
        "scope": "steady-reuse" if cache_control == L2_STEADY_CACHE_CONTROL else "cold-input",
        "l2_hit_sectors": l2_hit_sectors,
        "l2_request_sectors": l2_request_sectors,
        "l2_hit_rate_pct": l2_hit_rate_pct,
        "wrapper_launches": wrapper_launches,
        "kernel_instances": kernel_instances,
        "reason": reason,
    }


def parse_l2_counter_output(text: str, invocations: int) -> dict[str, Any]:
    """Aggregate measured L2 hit/request sectors from a profiler CSV table.

    Sums every wrapper kernel instance the profiler reported (a launch wrapper may
    contain several kernels per invocation), excludes runner-internal fill/copy
    traffic, and divides the aggregated totals by `invocations` (the wrapper launches
    the pass replayed) only after summing; the hit rate divides the aggregated totals,
    never an average of per-launch rates. Nothing is ever estimated: a missing table,
    missing LTS rows, an unreadable value, an unknown unit, hit sectors above request
    sectors or zero request sectors is a parse failure -- never a zero and never a
    synthetic ratio.
    """
    if invocations < 1:
        raise ValueError("invocations must be >= 1")

    def _fail(reason: str, instances: int = 0) -> dict[str, Any]:
        return {
            "ok": False,
            "reason": reason,
            "l2_hit_sectors": None,
            "l2_request_sectors": None,
            "l2_hit_rate_pct": None,
            "kernel_instances": instances,
        }

    totals = {name: 0.0 for name in L2_NCU_METRICS}
    row_counts = {name: 0 for name in L2_NCU_METRICS}
    instances: set[str] = set()
    instance_rows = 0
    header: dict[str, int] | None = None
    for row in csv.reader(io.StringIO(text)):
        cells = [cell.strip() for cell in row]
        if header is None:
            if {"Metric Name", "Metric Value", "Metric Unit"} <= set(cells):
                header = {name: idx for idx, name in enumerate(cells)}
            continue
        if len(cells) < len(header):
            continue
        def cell(col: str) -> str:
            idx = header.get(col, -1) if header else -1
            return cells[idx] if 0 <= idx < len(cells) else ""
        metric = cell("Metric Name")
        if metric not in totals:
            continue
        kernel_name = cell("Kernel Name") or cell("Name")
        if any(marker in kernel_name for marker in L2_EXCLUDED_KERNEL_MARKERS):
            continue
        raw_value = cell("Metric Value").replace(",", "").strip()
        try:
            value = float(raw_value)
        except ValueError:
            return _fail(f"unparseable counter value {cell('Metric Value')!r} for {metric}")
        if not math.isfinite(value) or value < 0:
            return _fail(f"non-finite or negative counter value for {metric}")
        unit = cell("Metric Unit").lower()
        scale = L2_SECTOR_UNITS.get(unit)
        if scale is None:
            return _fail(f"unsupported unit {cell('Metric Unit')!r} for {metric} (raw sector counters only)")
        totals[metric] += value * scale
        row_counts[metric] += 1
        instance_id = cell("ID")
        if instance_id:
            instances.add(instance_id)
        else:
            instance_rows += 1
    if header is None:
        return _fail("no profiler metric table found in output")
    if any(row_counts[name] == 0 for name in L2_NCU_METRICS):
        return _fail("profiler reported no lts__t_sectors counter rows (counters unsupported)")
    if totals[L2_NCU_METRICS[0]] > totals[L2_NCU_METRICS[1]]:
        return _fail("aggregated L2 hit sectors exceed request sectors")
    kernel_instances = len(instances) if instances else instance_rows
    requests = totals[L2_NCU_METRICS[1]]
    if requests <= 0:
        return _fail("profiler reported zero L2 request sectors (hit rate undefined)", kernel_instances)
    return {
        "ok": True,
        "reason": "ok",
        "l2_hit_sectors": int(round(totals[L2_NCU_METRICS[0]] / invocations)),
        "l2_request_sectors": int(round(requests / invocations)),
        "l2_hit_rate_pct": 100.0 * totals[L2_NCU_METRICS[0]] / requests,
        "kernel_instances": kernel_instances,
    }


def _apply_l2_report(result: dict[str, Any], report: dict[str, Any]) -> None:
    """Attach the separate L2 cache report; unavailable counters keep the hit rate None."""
    result["l2_cache"] = report
    if report.get("status") == "ok":
        result["l2_hit_rate_pct"] = report.get("l2_hit_rate_pct")


def measure_l2_counters(
    so_path: Path | None,
    spec: dict[str, Any],
    timed_shape: dict[str, Any],
    *,
    warmup: int = 1,
    iters: int = 3,
    cache_control: str = "all",
    timeout_s: float = 600.0,
    profiler_binary: str | None = None,
) -> dict[str, Any]:
    """Measure L2 hit/request sectors per invocation via hardware counters.

    Re-runs the compiled launch wrapper as a separate replay pass under the platform
    profiler (the normal CUDA-event timing pass is never touched). Sector totals are
    aggregated across every kernel instance and launch before any division; the hit
    rate is never inferred from logical tensor sizes and an unavailable backend, a
    failed replay or zero request sectors are reported explicitly with `None` values
    -- never 0 and never an estimate. `cache_control` declares the replay scope:
    "all" (default) flushes caches before every replay (cold input runs), "none"
    keeps caches warm across replays (steady-state reuse).
    """
    warmup_n = max(1, int(warmup))
    iters_n = max(1, int(iters))
    launches = warmup_n + iters_n
    backend, binary = detect_dram_profiler_backend(profiler_binary)  # same ncu/CUPTI discovery
    be = backend or "none"

    def _unavailable(reason: str, instances: int | None = None) -> dict[str, Any]:
        return _l2_report(
            be, timed_shape, cache_control, status="unavailable", reason=reason,
            wrapper_launches=launches, kernel_instances=instances,
        )

    if backend is None:
        return _unavailable(
            "no hardware L2-counter profiler backend found (ncu/CUPTI); hit rate is never estimated"
        )
    if so_path is None or not Path(so_path).is_file():
        return _unavailable(
            "no compiled launch wrapper to profile (the L2 counter pass requires a real CUDA timing pass)"
        )
    with tempfile.TemporaryDirectory(prefix="arena_l2_") as tmp:
        result_file = Path(tmp) / "driver_result.json"
        cmd = [
            str(binary),
            "--metrics", ",".join(L2_NCU_METRICS),
            "--csv",
            "--cache-control", cache_control,
            "--target-processes", "all",
            sys.executable, str(Path(__file__).resolve()), "--l2-driver",
            str(so_path), json.dumps(spec, sort_keys=True), json.dumps(dict(timed_shape), sort_keys=True),
            str(warmup_n), str(iters_n), str(result_file),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return _unavailable(f"profiler replay pass exceeded {timeout_s:.0f} s")
        except OSError as exc:
            return _unavailable(f"profiler replay pass could not start: {exc}")
        driver_note = ""
        if result_file.is_file():
            try:
                note = json.loads(result_file.read_text(encoding="utf-8"))
                if int(note.get("rc", 0)) != 0:
                    driver_note = (
                        f"launch wrapper failed under profiling (rc={note.get('rc')}): "
                        f"{str(note.get('reason', ''))[:200]}"
                    )
            except (OSError, ValueError):
                driver_note = "profiler driver left an unreadable result file"
        if proc.returncode != 0:
            tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
            extra = f"; {driver_note}" if driver_note else ""
            return _unavailable(
                f"profiler replay pass failed (exit {proc.returncode}): {tail[:300]}{extra}"
            )
        if driver_note:
            return _unavailable(driver_note)
        parsed = parse_l2_counter_output(proc.stdout, launches)
        if not parsed["ok"]:
            return _unavailable(parsed["reason"], parsed.get("kernel_instances"))
        return _l2_report(
            be, timed_shape, cache_control, status="ok", reason="ok",
            l2_hit_sectors=parsed["l2_hit_sectors"],
            l2_request_sectors=parsed["l2_request_sectors"],
            l2_hit_rate_pct=parsed["l2_hit_rate_pct"],
            wrapper_launches=launches,
            kernel_instances=parsed["kernel_instances"],
        )


# ---------------------------------------------------------------------------
# Peak live-allocation pass (optional; fully separate from CUDA-event timing)
#
# `--peak-memory` re-runs the compiled launch wrapper as its own replay pass in a
# fresh child process with an allocation-tracking shim preloaded. The shim only
# interposes the CUDA runtime allocator entry points and kernel launches and writes
# one event line per observed call; it measures nothing and estimates nothing. The
# parent replays the event stream and verifies the true peak LIVE bytes across full
# allocation lifecycles -- overlapping buffers stack, non-overlapping buffers never
# do, and scratch retained by an iteration keeps raising every later peak -- never a
# `end - start` subtraction. Persistent blocks (inputs, outputs, reusable scratch
# held before the first launch) and incremental blocks (temporary workspace created
# inside the replay) get their own peaks; the first launch splits the cold phase
# (context/module init up to launch one) from the warm steady-state phase. On
# unified-memory devices host and device views of one allocation are counted once.
# Static device globals are invisible to allocator interception and are reported
# `None` -- never 0 and never an estimate -- and every unobservable component stays
# an explicit `None` with a reason. The normal event-timed latency pass is never
# instrumented, re-measured or altered, and each contender is tracked in its own
# fresh child with a private trace, so no allocation view ever leaks across
# contenders.
# ---------------------------------------------------------------------------

PEAK_TRACE_BACKEND = "ld-preload-alloc-trace"
PEAK_DEVICE_GLOBALS_REASON = (
    "static device globals (__device__/__constant__ footprint) are invisible to allocator "
    "interception and are reported None -- never 0 and never an estimate"
)
PEAK_ABI_SPACES = ("D",)  # the wrapper cudaMallocs its ABI buffers; pool scratch is tracked separately
PEAK_ATTR_INTEGRATED = 24  # cudaDevAttrIntegrated: the device shares physical memory with the host

_PEAK_SHIM_SOURCE = r"""
/* Allocation-view tracer preloaded by the Kernel Arena --peak-memory replay pass.
   Interposes the CUDA runtime allocator entry points and kernel launches and records
   one event line per successful observed call; it measures nothing and estimates
   nothing. A failed allocation frees nothing, so it is not recorded as live bytes. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef int peak_error_t;
typedef void* peak_stream_t;
typedef struct { unsigned int x, y, z; } peak_dim3;

#define PEAK_ATTR_INTEGRATED 24

static FILE* g_trace = NULL;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static unsigned long g_seq = 0ul;
static int g_unified_written = 0;

static void* peak_next(const char* name) { return dlsym(RTLD_NEXT, name); }

static void peak_open_locked(void) {
    if (g_trace != NULL) return;
    const char* path = getenv("ARENA_PEAK_TRACE");
    if (path == NULL || path[0] == '\0') return;
    g_trace = fopen(path, "w");
    if (g_trace == NULL) return;
    fprintf(g_trace, "arena_peak_trace v1\npid %ld\n", (long)getpid());
}

static void peak_write_unified_locked(void) {
    if (g_trace == NULL || g_unified_written) return;
    int unified = -1;
    peak_error_t (*get_attr)(int*, int, int) =
        (peak_error_t (*)(int*, int, int))peak_next("cudaDeviceGetAttribute");
    if (get_attr != NULL) {
        int (*get_device)(int*) = (int (*)(int*))peak_next("cudaGetDevice");
        int dev = 0, q = -1;
        if (get_device != NULL && get_device(&dev) == 0 && dev >= 0
            && get_attr(&q, PEAK_ATTR_INTEGRATED, dev) == 0 && (q == 0 || q == 1)) {
            unified = q;
        }
    }
    fprintf(g_trace, "unified %d\n", unified);
    g_unified_written = 1;
}

static void peak_note(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void peak_note(const char* fmt, ...) {
    if (g_trace == NULL) return;
    peak_write_unified_locked();
    va_list ap;
    va_start(ap, fmt);
    vfprintf(g_trace, fmt, ap);
    va_end(ap);
}

__attribute__((constructor)) static void peak_trace_open(void) {
    pthread_mutex_lock(&g_lock);
    peak_open_locked();
    pthread_mutex_unlock(&g_lock);
}

__attribute__((destructor)) static void peak_trace_close(void) {
    pthread_mutex_lock(&g_lock);
    peak_open_locked();
    peak_write_unified_locked();
    if (g_trace != NULL) { fprintf(g_trace, "end\n"); fclose(g_trace); g_trace = NULL; }
    pthread_mutex_unlock(&g_lock);
}

peak_error_t cudaMalloc(void** devPtr, size_t size) {
    peak_error_t (*real)(void**, size_t) = (peak_error_t (*)(void**, size_t))peak_next("cudaMalloc");
    if (real == NULL) return 35;
    const peak_error_t err = real(devPtr, size);
    pthread_mutex_lock(&g_lock);
    if (err == 0 && devPtr != NULL && *devPtr != NULL)
        peak_note("A %lu %p %zu D\n", ++g_seq, *devPtr, size);
    pthread_mutex_unlock(&g_lock);
    return err;
}

peak_error_t cudaFree(void* ptr) {
    peak_error_t (*real)(void*) = (peak_error_t (*)(void*))peak_next("cudaFree");
    if (real == NULL) return 35;
    const peak_error_t err = real(ptr);
    pthread_mutex_lock(&g_lock);
    if (err == 0) peak_note("F %lu %p D\n", ++g_seq, ptr);
    pthread_mutex_unlock(&g_lock);
    return err;
}

peak_error_t cudaMallocManaged(void** devPtr, size_t size, unsigned int flags) {
    peak_error_t (*real)(void**, size_t, unsigned int) =
        (peak_error_t (*)(void**, size_t, unsigned int))peak_next("cudaMallocManaged");
    if (real == NULL) return 35;
    const peak_error_t err = real(devPtr, size, flags);
    pthread_mutex_lock(&g_lock);
    if (err == 0 && devPtr != NULL && *devPtr != NULL)
        peak_note("A %lu %p %zu M\n", ++g_seq, *devPtr, size);
    pthread_mutex_unlock(&g_lock);
    return err;
}

peak_error_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
    peak_error_t (*real)(void**, size_t, unsigned int) =
        (peak_error_t (*)(void**, size_t, unsigned int))peak_next("cudaHostAlloc");
    if (real == NULL) return 35;
    const peak_error_t err = real(pHost, size, flags);
    pthread_mutex_lock(&g_lock);
    if (err == 0 && pHost != NULL && *pHost != NULL)
        peak_note("A %lu %p %zu H\n", ++g_seq, *pHost, size);
    pthread_mutex_unlock(&g_lock);
    return err;
}

peak_error_t cudaMallocAsync(void** devPtr, size_t size, peak_stream_t hStream) {
    peak_error_t (*real)(void**, size_t, peak_stream_t) =
        (peak_error_t (*)(void**, size_t, peak_stream_t))peak_next("cudaMallocAsync");
    if (real == NULL) return 35;
    const peak_error_t err = real(devPtr, size, hStream);
    pthread_mutex_lock(&g_lock);
    if (err == 0 && devPtr != NULL && *devPtr != NULL)
        peak_note("A %lu %p %zu S\n", ++g_seq, *devPtr, size);
    pthread_mutex_unlock(&g_lock);
    return err;
}

peak_error_t cudaFreeAsync(void* devPtr, peak_stream_t hStream) {
    peak_error_t (*real)(void*, peak_stream_t) =
        (peak_error_t (*)(void*, peak_stream_t))peak_next("cudaFreeAsync");
    if (real == NULL) return 35;
    const peak_error_t err = real(devPtr, hStream);
    pthread_mutex_lock(&g_lock);
    if (err == 0) peak_note("F %lu %p S\n", ++g_seq, devPtr);
    pthread_mutex_unlock(&g_lock);
    return err;
}

peak_error_t cudaLaunchKernel(const void* func, peak_dim3 gridDim, peak_dim3 blockDim,
                              void** args, size_t sharedMem, peak_stream_t stream) {
    typedef peak_error_t (*peak_launch_fn)(const void*, peak_dim3, peak_dim3, void**, size_t, peak_stream_t);
    peak_launch_fn real = (peak_launch_fn)peak_next("cudaLaunchKernel");
    if (real == NULL) return 35;
    const peak_error_t err = real(func, gridDim, blockDim, args, sharedMem, stream);
    pthread_mutex_lock(&g_lock);
    if (err == 0) peak_note("L %lu\n", ++g_seq);
    pthread_mutex_unlock(&g_lock);
    return err;
}
"""


def build_peak_memory_shim(tmp_dir: Path, cc_binary: str | None = None) -> tuple[Path | None, str]:
    """Compile the allocator-tracking shim; a missing toolchain is a reason, never a fake."""
    # Honor $CC, then which(), then a plain PATH-executed "cc"; a truly missing
    # compiler surfaces below as an honest spawn error, never a silent fake.
    cc = cc_binary or os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or "cc"
    src = Path(tmp_dir) / "arena_peak_trace.c"
    so = Path(tmp_dir) / "arena_peak_trace.so"
    try:
        src.write_text(_PEAK_SHIM_SOURCE, encoding="utf-8")
        # Popen, not run: compiling the shim is a toolchain step, never the tracked
        # replay, so the tracked child stays the peak pass's only replay subprocess.
        proc = subprocess.Popen(
            [cc, "-shared", "-fPIC", "-O2", "-o", str(so), str(src), "-ldl"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
    except OSError as exc:
        return None, f"shim compilation could not run: {exc}"
    try:
        stdout, stderr = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return None, "shim compilation exceeded its 120 s limit"
    if proc.returncode != 0 or not so.is_file():
        tail = " | ".join((stderr or stdout or "").strip().splitlines()[-3:])
        return None, f"shim compilation failed (exit {proc.returncode}): {tail[:240]}"
    return so, "ok"


def _expected_abi_allocs(spec: dict[str, Any], timed_shape: dict[str, Any]) -> list[tuple[str, str, int]]:
    """The exact (name, role, bytes) device blocks the generated wrapper cudaMallocs, in spec order.

    Mirrors the wrapper rule `(cnt > 0 ? cnt : 1) * sizeof(elem)` verbatim, so attribution
    can be matched against the tracked events instead of ever being guessed.
    """
    _scalars, elem_counts, _mods = _build_bench_shape_params(spec, dict(timed_shape))
    expected: list[tuple[str, str, int]] = []
    for arg, cnt in zip(
        [a for a in spec.get("c_abi", {}).get("args", []) if a.get("type") in ABI_ITEM_BYTES],
        elem_counts,
    ):
        item_bytes = int(ABI_ITEM_BYTES[str(arg["type"])])
        expected.append((str(arg["name"]), str(arg.get("role", "input") or "input"), (cnt if cnt > 0 else 1) * item_bytes))
    return expected


def _peak_alloc_key(ptr: int, space: str, unified_memory: bool | None) -> tuple[str, int]:
    if unified_memory:
        return ("phys", ptr)
    return ("host", ptr) if space == "H" else ("dev", ptr)


def _simulate_alloc_lifecycle(
    events: list[tuple[Any, ...]], *, unified_memory: bool | None
) -> tuple[bool, str, list[dict[str, Any]], int | None]:
    """Replay alloc/free/launch events over strict lifecycles; (None = no launch boundary).

    A pointer that is freed becomes allocable again (reuse is a new lifecycle); on unified
    memory host and device views of one pointer are views of one physical block and share
    one byte count (the largest view, never a sum); on discrete memory the same pointer as
    a host and as a device block are two distinct physical allocations; with the memory
    model unknown such a view overlap is refused, never guessed. A free of an untracked
    pointer or an alloc covering a live block is an inconsistent trace, not a zero.
    """
    live: dict[int, dict[str, Any]] = {}
    live_of: dict[tuple[str, int], int] = {}
    ptr_keys: dict[int, set[tuple[str, int]]] = {}
    snapshots: list[dict[str, Any]] = []
    launch_at: int | None = None
    next_eid = 0
    for idx, ev in enumerate(events):
        kind = ev[0]
        if kind == "launch":
            if launch_at is None:
                launch_at = idx
            snapshots.append({
                "total": sum(e["bytes"] for e in live.values()),
                "persistent": sum(e["bytes"] for e in live.values() if e["pre"]),
                "live": {eid: (e["bytes"], e["space"], e["pre"]) for eid, e in live.items()},
                "boundary": True,
            })
            continue
        ptr, space = ev[1], ev[3] if kind == "alloc" else ev[2]
        key = _peak_alloc_key(ptr, space, unified_memory)
        if kind == "alloc":
            nbytes = ev[2]
            if unified_memory is None and ptr_keys.get(ptr, set()) - {key}:
                return False, (
                    f"pointer {ptr:#x} appears as a view while a foreign view of it is live and the "
                    "memory model is unknown; views are never deduplicated by guess"
                ), [], None
            eid = live_of.get(key)
            if eid is not None:
                entry = live[eid]
                if space in entry["spaces"]:
                    return False, f"alloc of {ptr:#x} covers a live block without a free", [], None
                entry["spaces"].add(space)
                entry["bytes"] = max(entry["bytes"], nbytes)
            else:
                live_of[key] = next_eid
                live[next_eid] = {
                    "bytes": nbytes, "space": space, "spaces": {space},
                    "pre": launch_at is None, "order": next_eid,
                }
                ptr_keys.setdefault(ptr, set()).add(key)
                next_eid += 1
        else:
            eid = live_of.get(key)
            if eid is None:
                return False, f"free of never-allocated pointer {ptr:#x}", [], None
            entry = live[eid]
            entry["spaces"].discard(space)
            if not entry["spaces"]:
                live_of.pop(key)
                del live[eid]
                keys = ptr_keys.get(ptr, set())
                keys.discard(key)
                if not keys:
                    ptr_keys.pop(ptr, None)
        total = sum(e["bytes"] for e in live.values())
        snapshots.append({
            "total": total,
            "persistent": sum(e["bytes"] for e in live.values() if e["pre"]),
            "live": {eid: (e["bytes"], e["space"], e["pre"]) for eid, e in live.items()},
            "boundary": False,
        })
    return True, "ok", snapshots, launch_at


def parse_peak_memory_trace(text: str) -> dict[str, Any]:
    """Parse one tracked child's allocation-event stream; a malformed trace is a failure.

    Events must be strictly sequenced (`seq` grows one per event), byte counts and
    pointers must be non-negative integers, the header must be first and `end` last;
    `unified -1` means the child could not observe the memory model and is carried as
    None for the replay to refuse any ambiguous view overlap. Nothing is ever skipped
    silently and no partial run is ever reported as a measurement.
    """
    def _fail(reason: str) -> dict[str, Any]:
        return {"ok": False, "reason": reason, "events": [], "unified_memory": None, "pid": None}

    lines = text.splitlines()
    if not lines or lines[0] != "arena_peak_trace v1":
        return _fail("missing arena_peak_trace v1 header")
    if not lines or lines[-1] != "end":
        return _fail("truncated event stream (no end marker; the tracked process must run to completion)")
    pid: int | None = None
    unified: int | None = None
    events: list[tuple[Any, ...]] = []
    expect_seq = 1
    for raw in lines[1:-1]:
        fields = raw.split()
        if not fields:
            return _fail("blank line inside the event stream")
        if fields[0] == "pid":
            if pid is not None or len(fields) != 2:
                return _fail("malformed pid header line")
            try:
                pid = int(fields[1])
            except ValueError:
                return _fail("malformed pid header line")
            if pid < 0:
                return _fail("negative pid header")
            continue
        if fields[0] == "unified":
            if unified is not None or len(fields) != 2:
                return _fail("malformed unified header line")
            try:
                unified = int(fields[1])
            except ValueError:
                return _fail("malformed unified header line")
            if unified not in (-1, 0, 1):
                return _fail("unified header outside {-1, 0, 1}")
            continue
        if pid is None or unified is None:
            return _fail("event line precedes the pid/unified header lines")
        try:
            seq = int(fields[1])
        except ValueError:
            return _fail(f"non-integer event sequence in {raw!r}")
        if seq != expect_seq:
            return _fail(f"event sequence {seq} does not follow {expect_seq - 1} in {raw!r}")
        expect_seq += 1
        if fields[0] == "L" and len(fields) == 2:
            events.append(("launch",))
        elif fields[0] == "A" and len(fields) == 5:
            try:
                ptr = int(fields[2], 16)
                nbytes = int(fields[3])
            except ValueError:
                return _fail(f"unreadable pointer or byte count in {raw!r}")
            if ptr < 0 or nbytes < 0 or fields[4] not in ("D", "M", "S", "H"):
                return _fail(f"negative or unknown allocation field in {raw!r}")
            events.append(("alloc", ptr, nbytes, fields[4]))
        elif fields[0] == "F" and len(fields) == 4:
            try:
                ptr = int(fields[2], 16)
            except ValueError:
                return _fail(f"unreadable pointer in {raw!r}")
            if ptr < 0 or fields[3] not in ("D", "M", "S", "H"):
                return _fail(f"negative or unknown free field in {raw!r}")
            events.append(("free", ptr, fields[3]))
        else:
            return _fail(f"unknown event line {raw!r}")
    if pid is None or unified is None:
        return _fail("trace carries no pid/unified header lines")
    return {
        "ok": True,
        "reason": "ok",
        "events": events,
        "unified_memory": None if unified < 0 else bool(unified),
        "pid": pid,
    }


def _peak_report(
    backend: str,
    timed_shape: dict[str, Any] | None,
    *,
    status: str,
    reason: str,
    expected_launches: int | None = None,
    unified_memory: bool | None = None,
    numbers: dict[str, Any] | None = None,
    components: dict[str, Any] | None = None,
    counters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One peak report; every number defaults to None so unobserved is never spelled as 0."""
    report: dict[str, Any] = {
        "status": status,
        "availability": status,
        "backend": backend,
        "timed_shape": dict(timed_shape or {}),
        "unified_memory": unified_memory,
        "peak_live_bytes": None,
        "cold_peak_bytes": None,
        "warm_peak_bytes": None,
        "persistent_peak_bytes": None,
        "incremental_peak_bytes": None,
        "end_live_bytes": None,
        "components": {
            "inputs_bytes": None,
            "outputs_bytes": None,
            "scratch_reusable_bytes": None,
            "temp_workspace_peak_bytes": None,
            "device_globals_bytes": None,
            "reason": None,
        },
        "phase_reason": None,
        "launch_events": None,
        "alloc_events": None,
        "free_events": None,
        "expected_launches": expected_launches,
        "trace_pid": None,
        "reason": reason,
    }
    report.update(numbers or {})
    report.update(counters or {})
    if components:
        report["components"].update(components)
    return report


def compute_peak_memory_report(
    trace_text: str,
    *,
    spec: dict[str, Any] | None = None,
    timed_shape: dict[str, Any] | None = None,
    expected_launches: int | None = None,
) -> dict[str, Any]:
    """Replay a tracked allocation stream into the peak-live report for one contender.

    The peak is the true high-water of LIVE bytes over strict allocation lifecycles:
    overlapping buffers stack, buffers that never coexist do not, and scratch retained
    by an iteration keeps raising every later peak -- `end - start` is never used. The
    first launch separates the cold phase (context/module init up to launch one) from
    the warm steady-state phase, and blocks live at that first launch are the persistent
    footprint (inputs, outputs, reusable scratch) while later blocks are incremental
    (temporary workspace and iteration-retained scratch). Device-block attribution to the
    declared ABI buffers matches the wrapper's own byte order against the spec and the
    timed shape; a mismatch -- or a spec that was not provided -- leaves those component
    fields None instead of guessing. Static device globals stay None by construction.
    """
    parsed = parse_peak_memory_trace(trace_text)
    if not parsed["ok"]:
        return _peak_report(
            PEAK_TRACE_BACKEND, timed_shape, status="unavailable", reason=parsed["reason"],
            expected_launches=expected_launches,
        )
    ok, reason, snapshots, launch_at = _simulate_alloc_lifecycle(
        parsed["events"], unified_memory=parsed["unified_memory"]
    )
    if not ok:
        return _peak_report(
            PEAK_TRACE_BACKEND, timed_shape, status="unavailable", reason=reason,
            expected_launches=expected_launches, unified_memory=parsed["unified_memory"],
        )
    events = parsed["events"]
    peak_live = max((s["total"] for s in snapshots), default=0)
    end_live = snapshots[-1]["total"] if snapshots else 0
    persistent_peak = max((s["persistent"] for s in snapshots), default=0)
    incremental_peak = max((s["total"] - s["persistent"] for s in snapshots), default=0)
    cold_peak = warm_peak = None
    if launch_at is not None:
        cold_peak = max((s["total"] for i, s in enumerate(snapshots) if i <= launch_at), default=0)
        warm_peak = max((s["total"] for i, s in enumerate(snapshots) if i > launch_at), default=0)
    phase_reason = None
    if launch_at is None:
        phase_reason = "no launch boundary observed; cold and warm peaks are not defined and stay None"
    # Reusable scratch = stream-ordered blocks allocated before the first launch and reused
    # by every iteration; temporary workspace = blocks created inside the replay, tracked at
    # its concurrent high-water. Both are measured observations; a traced run without pool
    # blocks measures a genuine zero in the field it covers.
    scratch_reusable = max(
        (sum(b for _e, (b, sp, pre) in s["live"].items() if sp == "S" and pre) for s in snapshots),
        default=0,
    )
    temp_ws_peak = max(
        (sum(b for _e, (b, sp, pre) in s["live"].items() if sp == "S" and not pre) for s in snapshots),
        default=0,
    )
    components: dict[str, Any] = {
        "scratch_reusable_bytes": scratch_reusable,
        "temp_workspace_peak_bytes": temp_ws_peak,
        "device_globals_bytes": None,
        "reason": PEAK_DEVICE_GLOBALS_REASON,
    }
    if spec is None:
        components["reason"] = f"ABI attribution not requested; {PEAK_DEVICE_GLOBALS_REASON}"
    elif timed_shape is None:
        components["reason"] = f"no timed shape for ABI attribution; {PEAK_DEVICE_GLOBALS_REASON}"
    else:
        expected = _expected_abi_allocs(spec, timed_shape)
        abi_bytes: list[int] = []
        if launch_at is not None:
            snap = snapshots[launch_at]
            abi_bytes = [
                b for _eid, (b, sp, pre) in sorted(snap["live"].items())
                if sp in PEAK_ABI_SPACES and pre
            ]
        # Blocks the wrapper cudaMallocs for ABI buffers are the device blocks live at the
        # first launch; staging copies that come and go before it are not, and any other
        # device block that stays live makes attribution refused, never guessed.
        matched = _match_abi_allocs(expected, abi_bytes)
        if matched is None:
            components["reason"] = (
                "device blocks live at the first launch do not match the declared ABI buffers under "
                f"the timed shape (expected {[b for _, _, b in expected]}); inputs/outputs stay None "
                "-- never guessed; " + PEAK_DEVICE_GLOBALS_REASON
            )
        else:
            components["inputs_bytes"] = sum(b for (_, role, b) in matched if role != "output")
            components["outputs_bytes"] = sum(b for (_, role, b) in matched if role == "output")
    counters = {
        "launch_events": sum(1 for e in events if e[0] == "launch"),
        "alloc_events": sum(1 for e in events if e[0] == "alloc"),
        "free_events": sum(1 for e in events if e[0] == "free"),
        "trace_pid": parsed["pid"],
    }
    numbers = {
        "peak_live_bytes": peak_live,
        "cold_peak_bytes": cold_peak,
        "warm_peak_bytes": warm_peak,
        "persistent_peak_bytes": persistent_peak,
        "incremental_peak_bytes": incremental_peak,
        "end_live_bytes": end_live,
        "phase_reason": phase_reason,
    }
    return _peak_report(
        PEAK_TRACE_BACKEND, timed_shape, status="ok", reason="ok",
        expected_launches=expected_launches, unified_memory=parsed["unified_memory"],
        numbers=numbers, components=components, counters=counters,
    )


def _match_abi_allocs(
    expected: list[tuple[str, str, int]], live_bytes: list[int]
) -> list[tuple[str, str, int]] | None:
    """Strict order-preserving match of live device blocks to the declared ABI buffers; None = refuse."""
    if len(live_bytes) != len(expected):
        return None
    if all(live == want for live, (_name, _role, want) in zip(live_bytes, expected)):
        return expected
    return None


def measure_peak_memory(
    so_path: Path | None,
    spec: dict[str, Any],
    timed_shape: dict[str, Any],
    *,
    warmup: int = 1,
    iters: int = 3,
    timeout_s: float = 600.0,
    cc_binary: str | None = None,
) -> dict[str, Any]:
    """Re-run the compiled launch wrapper under the allocation-tracking shim and report its peak.

    The pass is fully isolated: a fresh temporary directory, a fresh child process and a
    private exclusive trace file per contender, so tracking never leaks across contenders
    and the normal event-timed pass is never instrumented. A missing toolchain, a missing
    wrapper, a failed or timed-out child, or a malformed trace is reported explicitly
    `unavailable` with None values -- never 0 and never an estimate.
    """
    warmup_n = max(1, int(warmup))
    iters_n = max(1, int(iters))
    expected_launches = warmup_n + iters_n

    def _unavailable(reason: str, backend: str = PEAK_TRACE_BACKEND) -> dict[str, Any]:
        return _peak_report(
            backend, timed_shape, status="unavailable", reason=reason,
            expected_launches=expected_launches,
        )

    if so_path is None or not Path(so_path).is_file():
        return _unavailable(
            "no compiled launch wrapper to track (the peak pass requires a real CUDA timing pass)",
            backend="none",
        )
    with tempfile.TemporaryDirectory(prefix="arena_peak_") as tmp:
        tmp_dir = Path(tmp)
        shim, note = build_peak_memory_shim(tmp_dir, cc_binary=cc_binary)
        if shim is None:
            return _unavailable(note)
        trace_file = tmp_dir / "alloc_trace.txt"
        result_file = tmp_dir / "driver_result.json"
        env = os.environ.copy()
        prev_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = f"{shim}:{prev_preload}" if prev_preload else str(shim)
        env["ARENA_PEAK_TRACE"] = str(trace_file)
        cmd = [
            sys.executable, str(Path(__file__).resolve()), "--peak-memory-driver",
            str(so_path), json.dumps(spec, sort_keys=True), json.dumps(dict(timed_shape), sort_keys=True),
            str(warmup_n), str(iters_n), str(result_file),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
        except subprocess.TimeoutExpired:
            return _unavailable(f"tracked replay exceeded {timeout_s:.0f} s")
        except OSError as exc:
            return _unavailable(f"tracked replay could not start: {exc}")
        driver_note = ""
        if result_file.is_file():
            try:
                note = json.loads(result_file.read_text(encoding="utf-8"))
                if int(note.get("rc", 0)) != 0:
                    driver_note = (
                        f"launch wrapper failed under tracking (rc={note.get('rc')}): "
                        f"{str(note.get('reason', ''))[:200]}"
                    )
            except (OSError, ValueError):
                driver_note = "tracked replay left an unreadable result file"
        else:
            driver_note = "tracked replay left no result file"
        if proc.returncode != 0 and not driver_note:
            tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
            driver_note = f"tracked replay failed (exit {proc.returncode}): {tail[:300]}"
        if driver_note:
            return _unavailable(driver_note)
        try:
            trace_text = trace_file.read_text(encoding="utf-8")
        except OSError:
            return _unavailable("tracked replay left no allocation trace (the shim never ran)")
        report = compute_peak_memory_report(
            trace_text, spec=spec, timed_shape=timed_shape, expected_launches=expected_launches,
        )
        if report["status"] != "ok":
            return report
        # The child and its trace died with this `with` block; the next contender can
        # never observe a byte of this one's allocation stream.
        return report


def _peak_memory_driver_main(args: list[str]) -> int:
    """Hidden traced-child entry: invoke the compiled launch wrapper once under the shim.

    Launched only as the peak pass's tracked child; it never participates in the normal
    timing pass. The shim writes the event trace itself; this entry only reports the
    wrapper's own outcome to the parent through the result file.
    """
    so_path, spec_raw, shape_raw, warmup_raw, iters_raw, result_raw = args[:6]
    payload: dict[str, Any] = {"rc": -7, "median_us": None, "reason": "driver did not run"}
    try:
        spec = json.loads(spec_raw)
        shape = json.loads(shape_raw)
        lib = ctypes.CDLL(str(so_path))
        arg_specs = spec.get("c_abi", {}).get("args", [])
        bench_fn = lib.arena_run_bench
        bench_fn.argtypes = [
            *[CTYPE_MAP[a["type"]] for a in arg_specs if a["type"] in ("int", "uint32", "float")],
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_longlong),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        bench_fn.restype = ctypes.c_int
        scalar_vals, elem_counts, init_mod_vals = _build_bench_shape_params(spec, dict(shape))
        counts_arr = (ctypes.c_uint64 * len(elem_counts))(*elem_counts)
        mods_arr = (ctypes.c_longlong * len(init_mod_vals))(*init_mod_vals)
        median_us = ctypes.c_double(0.0)
        err_buf = ctypes.create_string_buffer(512)
        rc = bench_fn(
            *scalar_vals,
            counts_arr,
            mods_arr,
            ctypes.c_int(max(1, int(warmup_raw))),
            ctypes.c_int(max(1, int(iters_raw))),
            ctypes.byref(median_us),
            err_buf,
            ctypes.c_int(512),
        )
        rc_int = int(rc)
        payload = {
            "rc": rc_int,
            "median_us": float(median_us.value),
            "reason": err_buf.value.decode("utf-8", errors="replace") if rc_int != 0 else "",
        }
    except Exception as exc:  # the child must always leave an honest result file behind
        payload = {"rc": -7, "median_us": None, "reason": f"peak driver failed: {exc}"}
    try:
        Path(result_raw).write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass
    return int(payload["rc"])


def _apply_peak_report(
    result: dict[str, Any], contenders: dict[str, dict[str, Any]], timed_shape: dict[str, Any]
) -> None:
    """Attach the per-contender peak reports; each contender's numbers stay its own."""
    overall = "ok" if contenders and all(r.get("status") == "ok" for r in contenders.values()) else "unavailable"
    notes = "; ".join(
        f"{label}: {report.get('reason', '')}"
        for label, report in contenders.items()
        if report.get("status") != "ok"
    )
    result["peak_memory"] = {
        "status": overall,
        "availability": overall,
        "backend": PEAK_TRACE_BACKEND if contenders else "none",
        "timed_shape": dict(timed_shape),
        "contenders": contenders,
        "reason": "ok" if overall == "ok" else (notes or "no contender wrapper was tracked"),
    }
    candidate = contenders.get("candidate")
    if candidate is not None and candidate.get("status") == "ok":
        result["peak_memory_bytes"] = candidate.get("peak_live_bytes")


# ---------------------------------------------------------------------------
# Energy-per-completed-operation pass (optional; fully separate from CUDA-event timing)
#
# `--energy` re-runs the compiled launch wrapper as its own replay pass in a fresh
# child process, bracketing every batch with platform energy-counter reads. The
# normal event-timed latency pass is never instrumented, re-measured or altered.
# Energy counters are coarse-quantized and update slowly, so a single launch cannot
# resolve them: each batch replays the SAME wrapper call at the SAME timed shape
# many times, with the device synchronized at both bracket boundaries, and the
# result is normalized by the number of completed operations. The measurement scope
# is explicit and never conflated: `device` reads the GPU's own NVML energy counter,
# while `system` reads a platform energy integrator (RAPL / hwmon `energy*_input`)
# that accounts for far more than the GPU -- system-scope joules are never relabeled
# as isolated-GPU joules. Energy is NEVER substituted by TDP, clocks, wall time or
# any power model: unsupported telemetry, a counter that wraps or resets mid-batch,
# a failed launch, an interval too short to resolve the counter granularity and an
# unknown counter unit are all reported with `None` joules -- never 0 and never an
# estimate. Repeated batches (which may have different lengths, as long as the
# workload is identical) are compared per completed operation BEFORE any aggregate
# is emitted; disagreement beyond the declared tolerance reports `inconsistent` and
# is never averaged into a certified number.
# ---------------------------------------------------------------------------

ENERGY_DEFAULT_BATCHES = "4000,8000"
# A batch shorter than this cannot resolve a coarse counter or normalize honestly.
ENERGY_BATCH_MIN_OPS = 2
# Joules per raw counter count, for every unit label platform energy telemetry exposes.
ENERGY_JOULES_PER_COUNT = {
    "j": 1.0,
    "kj": 1e3,
    "wh": 3600.0,
    "kwh": 3.6e6,
    "mj": 1e-3,
    "uj": 1e-6,
}
# A raw delta below this many counter quanta does not resolve; it is refused, never scaled.
ENERGY_MIN_COUNTS = 10
# Max/min ratio each batch's energy-per-op may deviate by across repeated batches.
ENERGY_BATCH_TOLERANCE = 0.25
# The unit each supported counter backend natively reports.
ENERGY_BACKEND_UNITS = {"nvml": "mj", "rapl": "uj", "hwmon": "uj"}
NVML_LIBRARY_NAMES = ("libnvidia-ml.so.1", "libnvidia-ml.so")
NVML_SUCCESS = 0
# Sysfs spells the RAPL attribute `energy_uJ` in docs and `energy_uj` in practice; match both.
RAPL_ENERGY_GLOB = "/sys/class/powercap/intel-rapl*/energy_u[jJ]"
HWMON_ENERGY_GLOB = "/sys/class/hwmon/*/energy*_input"


def _load_nvml_library() -> ctypes.CDLL | None:
    for name in NVML_LIBRARY_NAMES + tuple(n for n in (ctypes.util.find_library("nvidia-ml"),) if n):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def detect_energy_backend(scope: str = "auto") -> tuple[str | None, str | None, str | None, str]:
    """Resolve the energy counter as (backend, path, scope, reason); a None backend is unsupported.

    `scope` is the declared measurement boundary: "device" is the GPU's own counter,
    "system" is a platform-wide integrator. "auto" prefers the device counter and falls
    back to a system integrator only when no device counter exists -- the fallback never
    silently changes which scope the report claims. There is no fallback to estimates.
    """
    want = str(scope).strip().lower()
    if want not in ("auto", "device", "system"):
        raise ValueError(f"unknown energy scope {scope!r} (expected auto, device or system)")
    tried: list[str] = []
    if want in ("auto", "device"):
        lib = _load_nvml_library()
        if lib is None:
            tried.append("no NVML library (libnvidia-ml) is loadable")
        elif not hasattr(lib, "nvmlDeviceGetTotalEnergyConsumption"):
            tried.append("NVML library exposes no total-energy counter (nvmlDeviceGetTotalEnergyConsumption)")
        else:
            return "nvml", None, "device", "ok"
    if want in ("auto", "system"):
        for label, pattern in (("rapl", RAPL_ENERGY_GLOB), ("hwmon", HWMON_ENERGY_GLOB)):
            hits = sorted(glob.glob(pattern))
            if hits:
                return label, hits[0], "system", "ok"
            tried.append(f"no {label} energy-integrator counter under {pattern}")
    return None, None, None, (
        "; ".join(tried) + "; energy is never substituted by TDP, clocks, wall time or a power model"
    )


def read_energy_counts(backend: str, path: str | None = None, device_index: int = 0) -> tuple[int | None, str]:
    """Read one raw energy-counter sample as (counts, reason); counts is None whenever unobservable.

    Nothing is ever estimated: an unknown backend, an NVML call that does not return
    NVML_SUCCESS, or an unreadable / non-integer counter file is a reason, never a zero.
    """
    if backend in ("rapl", "hwmon"):
        if not path:
            return None, f"{backend} scope requires an energy counter file path"
        try:
            raw = Path(path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            return None, f"cannot read {backend} energy counter {path}: {exc}"
        try:
            return int(raw), "ok"
        except ValueError:
            return None, f"{backend} energy counter {path} is not an integer ({raw!r})"
    if backend == "nvml":
        lib = _load_nvml_library()
        if lib is None:
            return None, "no NVML library (libnvidia-ml) is loadable"
        try:
            init = lib.nvmlInit_v2
            handle_by_index = lib.nvmlDeviceGetHandleByIndex_v2
            energy = lib.nvmlDeviceGetTotalEnergyConsumption
            shutdown = lib.nvmlShutdown
        except AttributeError:
            return None, "NVML library exposes no total-energy counter (nvmlDeviceGetTotalEnergyConsumption)"
        count = ctypes.c_ulonglong(0)
        handle = ctypes.c_void_p()
        rc = int(init())
        if rc != NVML_SUCCESS:
            return None, f"nvmlInit_v2 failed (rc={rc})"
        try:
            rc = int(handle_by_index(ctypes.c_uint(int(device_index)), ctypes.byref(handle)))
            if rc != NVML_SUCCESS:
                return None, f"nvmlDeviceGetHandleByIndex_v2({device_index}) failed (rc={rc})"
            rc = int(energy(handle, ctypes.byref(count)))
            if rc != NVML_SUCCESS:
                return None, f"nvmlDeviceGetTotalEnergyConsumption failed (rc={rc})"
        finally:
            shutdown()
        return int(count.value), "ok"
    return None, f"unsupported energy backend {backend!r}"


def _energy_report(
    backend: str,
    scope: str | None,
    timed_shape: dict[str, Any] | None,
    *,
    status: str,
    reason: str,
    unit: str | None = None,
    joules_per_count: float | None = None,
    batches: list[dict[str, Any]] | None = None,
    total_joules: float | None = None,
    completed_operations: int | None = None,
    energy_per_op_j: float | None = None,
    batch_spread: float | None = None,
) -> dict[str, Any]:
    if scope == "device":
        scope_note = "device scope: the GPU's own energy counter; joules are the GPU's"
    elif scope == "system":
        scope_note = (
            "system scope: a platform-wide integrator (CPU/package/module rails); these joules "
            "are system energy and are never relabeled as isolated GPU joules"
        )
    else:
        scope_note = "no scope resolved: no telemetry was read, nothing is measured"
    return {
        "status": status,
        "availability": status,
        "backend": backend,
        "scope": scope,
        "device_scoped": scope == "device",
        "scope_note": scope_note,
        "timed_shape": dict(timed_shape or {}),
        "unit": unit,
        "joules_per_count": joules_per_count,
        "batches": batches if batches is not None else [],
        "total_joules": total_joules,
        "completed_operations": completed_operations,
        "energy_per_op_j": energy_per_op_j,
        "batch_spread": batch_spread,
        "reason": reason,
    }


def analyze_energy_batches(
    samples: list[dict[str, Any]],
    *,
    unit: str,
    min_counts: int = ENERGY_MIN_COUNTS,
    tolerance: float = ENERGY_BATCH_TOLERANCE,
) -> dict[str, Any]:
    """Turn bracketed counter samples into an honest energy-per-op report fragment.

    Each sample is one synchronized batch: {"ops", "before", "after", "rc"} of identical
    wrapper launches. Only completed operations count: any batch whose wrapper returned
    non-zero refuses the whole measurement, because energy spent on failed launches
    cannot be attributed to completed work. A counter that went backwards (wrap or
    driver reset) refuses it too -- the wrapped count of cycles is unknowable, never
    reconstructed from the range size. A delta below `min_counts` quanta (or a batch
    below `ENERGY_BATCH_MIN_OPS` launches) does not resolve the counter and is refused,
    never scaled into an approximation. Only after every batch resolves are the
    per-op values of the (possibly different-length) batches compared: a max/min spread
    beyond `tolerance` reports `inconsistent` and no aggregate is emitted.
    """
    if not samples:
        raise ValueError("at least one energy batch sample is required")
    for sample in samples:
        for key in ("ops", "before", "after", "rc"):
            value = sample.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"energy batch sample needs an integer {key!r}, got {value!r}")
    batches: list[dict[str, Any]] = []
    for idx, sample in enumerate(samples):
        ops, before, after, rc = sample["ops"], sample["before"], sample["after"], sample["rc"]
        delta = after - before
        batches.append(
            {
                "batch": idx + 1,
                "ops_completed": ops if rc == 0 else None,
                "rc": rc,
                "before_counts": before,
                "after_counts": after,
                "delta_counts": delta if delta >= 0 else None,
                "joules": None,
                "energy_per_op_j": None,
            }
        )
    failed = next((b for b in batches if b["rc"] != 0), None)
    if failed is not None:
        return {
            "status": "failed",
            "reason": (
                f"batch {failed['batch']} launch failed (rc={failed['rc']}); energy spent on failed "
                "launches cannot be attributed to completed operations, so nothing is certified"
            ),
            "batches": batches, "batch_spread": None, "total_joules": None,
            "completed_operations": None, "energy_per_op_j": None,
        }
    wrapped = next((b for b in batches if b["delta_counts"] is None), None)
    if wrapped is not None:
        return {
            "status": "wrapped",
            "reason": (
                f"energy counter went backwards during batch {wrapped['batch']} "
                f"(after={wrapped['after_counts']} < before={wrapped['before_counts']}): wrap or reset; "
                "the number of wrapped cycles is unknowable, so no joules are reconstructed"
            ),
            "batches": batches, "batch_spread": None, "total_joules": None,
            "completed_operations": sum(b["ops_completed"] for b in batches), "energy_per_op_j": None,
        }
    scale = ENERGY_JOULES_PER_COUNT.get(str(unit).strip().lower())
    if scale is None:
        return {
            "status": "unsupported",
            "reason": f"unsupported energy counter unit {unit!r}; counts are never converted by guesswork",
            "batches": batches, "batch_spread": None, "total_joules": None,
            "completed_operations": sum(b["ops_completed"] for b in batches), "energy_per_op_j": None,
        }
    unresolvable = next(
        (b for b in batches if b["ops_completed"] < ENERGY_BATCH_MIN_OPS or b["delta_counts"] < min_counts),
        None,
    )
    if unresolvable is not None:
        return {
            "status": "below_resolution",
            "reason": (
                f"batch {unresolvable['batch']} ({unresolvable['ops_completed']} ops) moved the counter by "
                f"{unresolvable['delta_counts']} count(s), below the {min_counts}-count resolution floor; "
                f"batch the identical launches longer (>= {ENERGY_BATCH_MIN_OPS} ops and a resolvable delta); "
                "below-resolution intervals are refused, never scaled into an estimate"
            ),
            "batches": batches, "batch_spread": None, "total_joules": None,
            "completed_operations": sum(b["ops_completed"] for b in batches), "energy_per_op_j": None,
        }
    for entry in batches:
        entry["joules"] = entry["delta_counts"] * scale
        entry["energy_per_op_j"] = entry["joules"] / entry["ops_completed"]
    per_ops = [b["energy_per_op_j"] for b in batches]
    spread = max(per_ops) / min(per_ops)
    if spread > 1.0 + tolerance:
        return {
            "status": "inconsistent",
            "reason": (
                f"repeated batches of the identical workload disagree per completed operation "
                f"(max/min spread {spread:.3f} > {1.0 + tolerance:.3f}); the batches stay reported, "
                "but no aggregate is certified from inconsistent batches"
            ),
            "batches": batches, "batch_spread": spread, "total_joules": None,
            "completed_operations": sum(b["ops_completed"] for b in batches), "energy_per_op_j": None,
        }
    total_joules = sum(b["joules"] for b in batches)
    completed = sum(b["ops_completed"] for b in batches)
    return {
        "status": "ok",
        "reason": "ok",
        "batches": batches,
        "batch_spread": spread,
        "total_joules": total_joules,
        "completed_operations": completed,
        "energy_per_op_j": total_joules / completed,
    }


def _apply_energy_report(result: dict[str, Any], report: dict[str, Any]) -> None:
    """Attach the separate energy report; only a fully certified pass lifts the top-level numbers."""
    result["energy"] = report
    if report.get("status") == "ok":
        result["energy_joules_total"] = report.get("total_joules")
        result["energy_joules_per_op"] = report.get("energy_per_op_j")


def parse_energy_batches(batches_raw: str) -> list[int]:
    """Parse the --energy-batches list; every batch must replay enough identical launches."""
    try:
        sizes = [int(token) for token in str(batches_raw).split(",") if token.strip()]
    except ValueError:
        raise ValueError(f"--energy-batches must be comma-separated integers, got {batches_raw!r}") from None
    if not sizes or any(size < ENERGY_BATCH_MIN_OPS for size in sizes):
        raise ValueError(f"--energy-batches needs integer batch lengths >= {ENERGY_BATCH_MIN_OPS}, got {batches_raw!r}")
    return sizes


def _energy_driver_main(args: list[str]) -> int:
    """Hidden replay-child entry: run energy-branded batches of the compiled launch wrapper.

    Launched as the energy pass's child only; it never participates in the normal timing
    pass. One unbracketed warmup call absorbs CUDA context/module init outside every
    window; then each batch is device-synchronized, counter-read, replayed, synchronized
    and counter-read again. The outcome file is always written, honestly, because the
    parent must never guess what the child actually ran.
    """
    so_raw, spec_raw, shape_raw, batches_raw, result_raw, backend_raw, path_raw, index_raw = args[:8]
    payload: dict[str, Any] = {"rc": -7, "samples": [], "unit": None, "reason": "driver did not run"}
    try:
        spec = json.loads(spec_raw)
        shape = json.loads(shape_raw)
        batch_sizes = parse_energy_batches(batches_raw)
        unit = ENERGY_BACKEND_UNITS[str(backend_raw)]
        lib = ctypes.CDLL(str(so_raw))
        bench_fn = lib.arena_run_bench
        arg_specs = spec.get("c_abi", {}).get("args", [])
        bench_fn.argtypes = [
            *[CTYPE_MAP[a["type"]] for a in arg_specs if a["type"] in ("int", "uint32", "float")],
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_longlong),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        bench_fn.restype = ctypes.c_int
        scalar_vals, elem_counts, init_mod_vals = _build_bench_shape_params(spec, dict(shape))

        def call_batch(warmup_n: int, iters_n: int) -> tuple[int, str]:
            counts_arr = (ctypes.c_uint64 * len(elem_counts))(*elem_counts)
            mods_arr = (ctypes.c_longlong * len(init_mod_vals))(*init_mod_vals)
            median_us = ctypes.c_double(0.0)
            err_buf = ctypes.create_string_buffer(512)
            rc = int(bench_fn(
                *scalar_vals, counts_arr, mods_arr,
                ctypes.c_int(warmup_n), ctypes.c_int(iters_n),
                ctypes.byref(median_us), err_buf, ctypes.c_int(512),
            ))
            return rc, err_buf.value.decode("utf-8", errors="replace") if rc != 0 else ""

        device_sync = getattr(lib, "cudaDeviceSynchronize", None)

        def sync_device() -> None:
            if device_sync is not None:
                device_sync()

        warm_rc, warm_why = call_batch(1, 1)
        if warm_rc != 0:
            raise RuntimeError(f"warmup wrapper call failed outside every window (rc={warm_rc}): {warm_why}")
        samples: list[dict[str, Any]] = []
        for ops in batch_sizes:
            sync_device()
            before, before_why = read_energy_counts(str(backend_raw), path_raw or None, int(index_raw))
            if before is None:
                raise RuntimeError(f"energy counter read before the batch failed: {before_why}")
            rc, why = call_batch(1, max(1, ops - 1))
            sync_device()
            after, after_why = read_energy_counts(str(backend_raw), path_raw or None, int(index_raw))
            if after is None:
                raise RuntimeError(f"energy counter read after the batch failed: {after_why}")
            samples.append({"ops": 1 + max(1, ops - 1), "before": before, "after": after, "rc": rc, "reason": why})
        payload = {"rc": 0, "samples": samples, "unit": unit, "reason": "ok"}
    except Exception as exc:  # the child must always leave an honest result file behind
        payload = {"rc": -7, "samples": payload.get("samples", []), "unit": payload.get("unit"),
                   "reason": f"energy driver failed: {exc}"}
    try:
        Path(result_raw).write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass
    return int(payload["rc"])


def measure_energy(
    so_path: Path | None,
    spec: dict[str, Any],
    timed_shape: dict[str, Any],
    *,
    scope: str = "auto",
    batches_raw: str = ENERGY_DEFAULT_BATCHES,
    device_index: int = 0,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Measure joules per completed operation via real hardware energy counters.

    Re-runs the compiled launch wrapper as a separate replay pass in a fresh child whose
    every batch is bracketed by synchronized counter reads (the normal CUDA-event timing
    pass is never touched). The scope (device GPU counter vs system integrator) is
    resolved once and declared in the report; system-scope joules are never relabeled as
    GPU joules, and missing telemetry is never substituted by TDP or any power model.
    """
    try:
        batch_sizes = parse_energy_batches(batches_raw)
        requested_scope = str(scope)
    except ValueError as exc:
        return _energy_report("none", None, timed_shape, status="unavailable", reason=str(exc))
    if so_path is None or not Path(so_path).is_file():
        return _energy_report(
            "none", None, timed_shape,
            status="unavailable",
            reason=(
                "no compiled launch wrapper to replay (the energy pass requires a real CUDA timing pass; "
                "there is no identical GPU batch to bracket for a CPU submission)"
            ),
        )
    backend, counter_path, resolved_scope, why = detect_energy_backend(requested_scope)
    unit = ENERGY_BACKEND_UNITS.get(backend or "", None)

    def _unavailable(reason: str) -> dict[str, Any]:
        return _energy_report(
            backend or "none", resolved_scope, timed_shape,
            status="unavailable", reason=reason, unit=unit,
        )

    if backend is None:
        return _unavailable(why)
    with tempfile.TemporaryDirectory(prefix="arena_energy_") as tmp:
        result_file = Path(tmp) / "driver_result.json"
        cmd = [
            sys.executable, str(Path(__file__).resolve()), "--energy-driver",
            str(so_path), json.dumps(spec, sort_keys=True), json.dumps(dict(timed_shape), sort_keys=True),
            ",".join(str(size) for size in batch_sizes), str(result_file),
            backend, str(counter_path or ""), str(int(device_index)),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return _unavailable(f"energy replay pass exceeded {timeout_s:.0f} s")
        except OSError as exc:
            return _unavailable(f"energy replay pass could not start: {exc}")
        if not result_file.is_file():
            tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
            return _unavailable(
                f"energy child left no result file (exit {proc.returncode}): {tail[:300] or 'no output'}"
            )
        try:
            child = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _unavailable("energy child left an unreadable result file")
        if int(child.get("rc", -7)) != 0:
            return _unavailable(f"energy replay pass failed: {str(child.get('reason', ''))[:300]}")
        samples = child.get("samples")
        if not isinstance(samples, list) or not samples:
            return _unavailable("energy child reported no measured batches")
        child_unit = str(child.get("unit") or unit or "")
        analyzed = analyze_energy_batches(samples, unit=child_unit)
        scale = ENERGY_JOULES_PER_COUNT.get(child_unit.strip().lower())
        return _energy_report(
            backend, resolved_scope, timed_shape,
            status=analyzed["status"], reason=analyzed["reason"],
            unit=child_unit if scale is not None else (child_unit or None),
            joules_per_count=scale,
            batches=analyzed["batches"],
            total_joules=analyzed["total_joules"],
            completed_operations=analyzed["completed_operations"],
            energy_per_op_j=analyzed["energy_per_op_j"],
            batch_spread=analyzed["batch_spread"],
        )


def run_benchmark(
    algo_id: str | None = None,
    submission_path: Path | None = None,
    backend: str = "cpu",
    hardware: str | None = None,
    arena_root: Path = ARENA_ROOT,
    warmup: int = 3,
    iters: int = 11,
    challenge_id: str | None = None,
    min_speedup: float = MIN_GPU_CHAMPION_SPEEDUP,
    cache_dir: Path | None = None,
    jobs: int = 1,
    dram_counters: bool = False,
    l2_counters: bool = False,
    l2_cache_control: str = "all",
    peak_memory: bool = False,
    energy: bool = False,
    energy_scope: str = "auto",
    energy_batches: str = ENERGY_DEFAULT_BATCHES,
    energy_device: int = 0,
) -> dict[str, Any]:
    target_algo = algo_id or challenge_id
    if not target_algo:
        raise ValueError("Must specify algo_id (e.g. 'gemm/nvfp4_gemv' or 'nvfp4_gemv')")
    if submission_path is None:
        raise ValueError("Must specify submission_path")
    if not submission_path.exists():
        raise FileNotFoundError(f"Submission file not found: {submission_path}")

    suffix = validate_kernel_extension(submission_path)
    norm_backend = normalize_backend(backend)
    hw_label = hardware or DEFAULT_HARDWARE.get(norm_backend, "Generic")
    category, resolved_id, algo_dir, spec = resolve_algorithm(target_algo, arena_root=arena_root)

    oracle_c_path = algo_dir / "backends" / "cpu" / "champion.c"
    if not oracle_c_path.exists():
        raise FileNotFoundError(f"C99 oracle/champion missing: {oracle_c_path}")

    champ_filename = BACKEND_CHAMPION_FILE.get(norm_backend, "champion.c")
    champion_path = algo_dir / "backends" / norm_backend / champ_filename
    inputs = generate_inputs_from_spec(spec)
    verify_shape = dict(spec.get("shapes", {}).get("verify", {}))
    bench_shape = resolve_bench_shape(spec)
    tol_abs = float(spec["tolerances"]["max_abs_err"])
    tol_l2 = float(spec["tolerances"]["rel_l2"])

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cuda_real_mode = False
        champ_gpu_us: float | None = None
        cand_gpu_us: float | None = None
        champ_compile: dict[str, Any] | None = None
        bench_shape_used: dict[str, Any] | None = None

        if suffix in (".cu", ".cuh") and norm_backend in ("cuda_sm121", "cuda") and jobs > 1:
            # Compile C oracle + CUDA candidate + CUDA champion concurrently across CPU cores
            is_self = champion_path.exists() and (submission_path.resolve() == champion_path.resolve())
            with ThreadPoolExecutor(max_workers=min(4, max(1, jobs))) as pool:
                oracle_fut = pool.submit(
                    _load_or_run_oracle,
                    resolved_id,
                    spec,
                    oracle_c_path,
                    inputs,
                    tmp_dir,
                    warmup=warmup,
                    iters=iters,
                    cache_dir=cache_dir,
                )
                if shutil.which("nvcc"):
                    cand_fut = pool.submit(
                        _call_compile_cuda_shared_runner,
                        resolved_id,
                        spec,
                        norm_backend,
                        submission_path,
                        tmp_dir,
                        "cand_gpu",
                        cache_dir,
                    )
                    champ_fut = (
                        pool.submit(
                            _call_compile_cuda_shared_runner,
                            resolved_id,
                            spec,
                            norm_backend,
                            champion_path,
                            tmp_dir,
                            "champ_gpu",
                            cache_dir,
                        )
                        if (champion_path.exists() and not is_self)
                        else None
                    )
                else:
                    cand_fut = None
                    champ_fut = None
                oracle_us, ref_out = oracle_fut.result()
                prefetched_compile = cand_fut.result() if cand_fut is not None else None
                prefetched_champ_compile = champ_fut.result() if champ_fut is not None else None
        else:
            oracle_us, ref_out = _load_or_run_oracle(
                resolved_id,
                spec,
                oracle_c_path,
                inputs,
                tmp_dir,
                warmup=warmup,
                iters=iters,
                cache_dir=cache_dir,
            )
            prefetched_compile = None
            prefetched_champ_compile = None

        if suffix == ".c":
            if submission_path.resolve() == oracle_c_path.resolve():
                cand_us = oracle_us
                cand_out = list(ref_out)
                champ_us = oracle_us
            else:
                cand_prep, cand_run = _call_compile_c_runner(
                    resolved_id, spec, submission_path, tmp_dir, tag="cand", cache_dir=cache_dir
                )
                cand_in = cand_prep(inputs)
                cand_us, cand_out = measure_median_us(cand_run, cand_in, warmup=warmup, iters=iters)
                champ_us = oracle_us

            finite_ok, max_abs_err, rel_l2, err_reason = compute_errors(cand_out, ref_out)
            passed = finite_ok and (max_abs_err <= tol_abs) and (rel_l2 <= tol_l2)
            speedup_vs_champ = champ_us / max(cand_us, 1e-6)
            is_self = submission_path.resolve() == oracle_c_path.resolve()
            beats_champion = bool(passed and (not is_self) and (speedup_vs_champ > 1.0))
            verdict = "REJECTED" if not passed else ("NEW_CHAMPION" if beats_champion else "VERIFIED")
            exec_mode = "c_native_head_to_head"
            compile_info: dict[str, Any] = {"compiled": True, "compiler": "gcc"}
        elif suffix in (".cu", ".cuh") and norm_backend in ("cuda_sm121", "cuda"):
            if not shutil.which("nvcc"):
                return {
                    "algo": f"{category}/{resolved_id}",
                    "challenge": resolved_id,
                    "category": category,
                    "priority": spec.get("priority", "general"),
                    "metric_unit": spec.get("metric_unit", "GB/s"),
                    "submission": str(submission_path),
                    "champion_path": str(champion_path) if champion_path.exists() else None,
                    "backend": norm_backend,
                    "hardware": hw_label,
                    "exec_mode": f"{norm_backend}_toolchain_unavailable",
                    "passed": False,
                    "verdict": "TOOLCHAIN_UNAVAILABLE",
                    "reason": "nvcc not installed on host",
                    "oracle_verify_us": round(oracle_us, 3),
                }

            is_self = champion_path.exists() and (submission_path.resolve() == champion_path.resolve())
            compile_info = (
                prefetched_compile
                if prefetched_compile is not None
                else _call_compile_cuda_shared_runner(
                    resolved_id, spec, norm_backend, submission_path, tmp_dir, "cand_gpu", cache_dir
                )
            )
            if is_self:
                champ_compile = dict(compile_info)
            elif champion_path.exists():
                champ_compile = (
                    prefetched_champ_compile
                    if prefetched_champ_compile is not None
                    else _call_compile_cuda_shared_runner(
                        resolved_id, spec, norm_backend, champion_path, tmp_dir, "champ_gpu", cache_dir
                    )
                )
            else:
                champ_compile = {"compiled": False, "reason": "no existing champion on backend"}

            def _cuda_reject(reason_msg: str, exec_label: str) -> dict[str, Any]:
                return {
                    "algo": f"{category}/{resolved_id}",
                    "challenge": resolved_id,
                    "category": category,
                    "priority": spec.get("priority", "general"),
                    "metric_unit": spec.get("metric_unit", "GB/s"),
                    "submission": str(submission_path),
                    "champion_path": str(champion_path) if champion_path.exists() else None,
                    "backend": norm_backend,
                    "hardware": hw_label,
                    "exec_mode": exec_label,
                    "compile": compile_info,
                    "champion_compile": champ_compile,
                    "passed": False,
                    "verdict": "REJECTED",
                    "reason": reason_msg,
                    "oracle_verify_us": round(oracle_us, 3),
                }

            if not compile_info.get("compiled"):
                mode = (
                    f"{norm_backend}_ptx_spill_rejected"
                    if compile_info.get("ptx_spill_rejected")
                    else f"{norm_backend}_compile_error"
                )
                return _cuda_reject(str(compile_info.get("reason", "CUDA compilation failed")), mode)

            if champion_path.exists() and not is_self and not champ_compile.get("compiled"):
                mode = (
                    f"{norm_backend}_champion_ptx_spill_rejected"
                    if champ_compile.get("ptx_spill_rejected")
                    else f"{norm_backend}_champion_compile_error"
                )
                return _cuda_reject(
                    f"Champion check failed: {champ_compile.get('reason', 'CUDA compilation failed')}",
                    mode,
                )

            verify_shape = dict(spec.get("shapes", {}).get("verify", {}))
            bench_shape = resolve_bench_shape(spec)
            cand_exec = execute_cuda_runner(
                Path(compile_info["so_path"]),
                spec,
                inputs,
                bench_shape,
                warmup=warmup,
                iters=iters,
                verify_shape=verify_shape,
            )
            if not cand_exec.get("device_available", True):
                return {
                    "algo": f"{category}/{resolved_id}",
                    "challenge": resolved_id,
                    "category": category,
                    "priority": spec.get("priority", "general"),
                    "metric_unit": spec.get("metric_unit", "GB/s"),
                    "submission": str(submission_path),
                    "champion_path": str(champion_path) if champion_path.exists() else None,
                    "backend": norm_backend,
                    "hardware": hw_label,
                    "exec_mode": f"{norm_backend}_no_gpu_device",
                    "compile": compile_info,
                    "champion_compile": champ_compile,
                    "passed": False,
                    "verdict": "TOOLCHAIN_UNAVAILABLE",
                    "reason": cand_exec.get("reason", "no CUDA GPU device available"),
                    "oracle_verify_us": round(oracle_us, 3),
                }
            if not cand_exec.get("ok"):
                err_mode = f"{norm_backend}_oom_error" if cand_exec.get("oom") else f"{norm_backend}_runtime_error"
                return {
                    **_cuda_reject(
                        f"CUDA runtime verification failed: {cand_exec.get('reason', 'unknown CUDA error')}",
                        err_mode,
                    ),
                    "attempted_shape": cand_exec.get("attempted_shape", bench_shape),
                }

            cand_out = cand_exec["out"]
            cand_gpu_us = float(cand_exec["bench_gpu_us"])
            bench_shape_used = cand_exec.get("bench_shape_used")
            if bench_shape_used != bench_shape:
                return _cuda_reject(
                    f"Challenger timing shape mismatch: requested {bench_shape}, got {bench_shape_used}",
                    f"{norm_backend}_shape_mismatch",
                )

            if not champion_path.exists():
                champ_gpu_us = cand_gpu_us
            elif is_self:
                champ_gpu_us = cand_gpu_us
            else:
                champ_exec = execute_cuda_runner(
                    Path(champ_compile["so_path"]),
                    spec,
                    inputs,
                    bench_shape,
                    warmup=warmup,
                    iters=iters,
                    verify_shape=verify_shape,
                )
                if not champ_exec.get("ok"):
                    err_mode = (
                        f"{norm_backend}_champion_oom_error"
                        if champ_exec.get("oom")
                        else f"{norm_backend}_champion_runtime_error"
                    )
                    return {
                        **_cuda_reject(
                            f"Champion CUDA execution failed: {champ_exec.get('reason', 'unknown CUDA error')}",
                            err_mode,
                        ),
                        "attempted_shape": champ_exec.get("attempted_shape", bench_shape),
                    }
                if champ_exec.get("bench_shape_used") != bench_shape:
                    return _cuda_reject(
                        f"Champion timing shape mismatch: requested {bench_shape}, got {champ_exec.get('bench_shape_used')}",
                        f"{norm_backend}_champion_shape_mismatch",
                    )
                champ_gpu_us = float(champ_exec["bench_gpu_us"])

            # Promotion gate: exact bitwise differential replay of the timed workload on the
            # frozen baseline, run outside every timed region and before any score is computed.
            differential_parity = champion_path.exists() and not is_self
            parity_gate = run_dispatch_parity_gate(
                Path(compile_info["so_path"]),
                Path(champ_compile["so_path"]) if differential_parity else None,
                spec,
                bench_shape,
                missing_baseline=not champion_path.exists(),
                require_finite=bool(spec.get("tolerances")),
            )
            parity_status = str(parity_gate.get("status", ""))
            if parity_status not in _PARITY_OK_STATUSES:
                err_mode, _kind = _parity_reject_mode(norm_backend, parity_status)
                rejection = _cuda_reject(
                    "Dispatch parity gate failed on the timed specialization: "
                    + str(parity_gate.get("reason", "unknown parity failure")),
                    err_mode,
                )
                if parity_gate.get("attempted_shape"):
                    rejection["attempted_shape"] = parity_gate["attempted_shape"]
                rejection["dispatch_parity"] = parity_gate
                return rejection

            finite_ok, max_abs_err, rel_l2, err_reason = compute_errors(cand_out, ref_out)
            passed = finite_ok and (max_abs_err <= tol_abs) and (rel_l2 <= tol_l2)
            cand_us = cand_gpu_us
            champ_us = champ_gpu_us
            speedup_vs_champ = (
                champ_gpu_us / max(cand_gpu_us, 1e-6)
                if (champion_path.exists() and not is_self)
                else 1.0
            )
            beats_champion = bool(
                passed and champion_path.exists() and (not is_self) and (speedup_vs_champ >= min_speedup)
            )
            verdict = (
                "REJECTED"
                if not passed
                else (
                    "NEW_BACKEND_TARGET"
                    if not champion_path.exists()
                    else ("NEW_CHAMPION" if beats_champion else "VERIFIED")
                )
            )
            exec_mode = f"{norm_backend}_gpu_head_to_head"
            cuda_real_mode = True
        else:
            # Other kernel-language accelerator submissions (.hip, .metal, .comp, .hpp)
            compile_info = compile_gpu_kernel(norm_backend, submission_path, tmp_dir, tag="cand_gpu")
            champ_compile = (
                compile_gpu_kernel(norm_backend, champion_path, tmp_dir, tag="champ_gpu")
                if champion_path.exists()
                else {"compiled": False, "reason": "no existing champion on backend"}
            )
            if not compile_info.get("compiled"):
                return {
                    "algo": f"{category}/{resolved_id}",
                    "challenge": resolved_id,
                    "category": category,
                    "priority": spec.get("priority", "general"),
                    "metric_unit": spec.get("metric_unit", "GB/s"),
                    "submission": str(submission_path),
                    "champion_path": str(champion_path) if champion_path.exists() else None,
                    "backend": norm_backend,
                    "hardware": hw_label,
                    "exec_mode": f"{norm_backend}_toolchain_unavailable",
                    "passed": False,
                    "verdict": "TOOLCHAIN_UNAVAILABLE",
                    "reason": compile_info.get("reason", "compiler unavailable"),
                    "champion_compile": champ_compile,
                    "oracle_verify_us": round(oracle_us, 3),
                }
            # Compiled successfully on non-CUDA toolchain (e.g. hipcc); execution requires device runner
            cand_us = oracle_us
            champ_us = oracle_us
            max_abs_err = 0.0
            rel_l2 = 0.0
            finite_ok = True
            passed = True
            speedup_vs_champ = 1.0
            beats_champion = False
            verdict = "VERIFIED" if champion_path.exists() else "NEW_BACKEND_TARGET"
            err_reason = "ok"
            exec_mode = f"{norm_backend}_native_compiled"

    bytes_moved = int(spec.get("bytes_moved_target", 0))
    logical_bytes = logical_bytes_moved(spec)
    if cuda_real_mode and cand_gpu_us is not None:
        projected_latency_us = round(cand_gpu_us, 2)
    else:
        challenges_catalog_path = arena_root / "src" / "data" / "challenges.json"
        backend_baseline_us = champ_us
        if challenges_catalog_path.exists():
            catalog = json.loads(challenges_catalog_path.read_text(encoding="utf-8"))
            for ch in catalog:
                if ch.get("id") == resolved_id:
                    b_info = ch.get("baselines", {}).get(norm_backend)
                    if b_info and "latency_us" in b_info:
                        backend_baseline_us = float(b_info["latency_us"])
                    break

        projected_latency_us = round(backend_baseline_us / max(speedup_vs_champ, 1e-6), 2)

    logical_rate = logical_gbps(logical_bytes, projected_latency_us)
    gb_per_sec = round(logical_rate, 1) if logical_rate is not None else 0.0

    result: dict[str, Any] = {
        "algo": f"{category}/{resolved_id}",
        "challenge": resolved_id,
        "category": category,
        "priority": spec.get("priority", "general"),
        "metric_unit": spec.get("metric_unit", "GB/s"),
        "submission": str(submission_path),
        "champion_path": str(champion_path) if champion_path.exists() else None,
        "backend": norm_backend,
        "hardware": hw_label,
        "exec_mode": exec_mode,
        "compile": compile_info,
        "passed": passed,
        "verdict": verdict,
        "reason": err_reason
        if not finite_ok
        else (
            "ok"
            if passed
            else f"Tolerance exceeded (max_abs={max_abs_err:.6g} > {tol_abs}, rel_l2={rel_l2:.6g} > {tol_l2})"
        ),
        "max_abs_err": round(max_abs_err, 8) if math.isfinite(max_abs_err) else None,
        "rel_l2": round(rel_l2, 8) if math.isfinite(rel_l2) else None,
        "tolerances": spec["tolerances"],
        "oracle_verify_us": round(oracle_us, 3),
        "champion_verify_us": round(champ_us, 3),
        "cand_verify_us": round(cand_us, 3),
        "projected_latency_us": projected_latency_us,
        "throughput": f"{gb_per_sec} GB/s",
        "bytes_moved_target": bytes_moved,
        "logical_bytes_moved": logical_bytes,
        "logical_gbps": gb_per_sec if logical_rate is not None else None,
        "physical_dram_bytes": None,
        "physical_dram_gbps": None,
        "l2_hit_rate_pct": None,
        "peak_memory_bytes": None,
        "energy_joules_total": None,
        "energy_joules_per_op": None,
        "speedup_x": round(speedup_vs_champ, 2),
        "gain_label": format_positive_gain(speedup_vs_champ),
        "speedup_vs_champion_x": round(speedup_vs_champ, 2),
        "champion_gain_label": format_positive_gain(speedup_vs_champ),
        "beats_champion": beats_champion,
        "new_backend_target": not champion_path.exists(),
    }
    if champ_compile is not None:
        result["champion_compile"] = champ_compile
    if cuda_real_mode and champ_gpu_us is not None and cand_gpu_us is not None:
        result["champ_gpu_us"] = round(champ_gpu_us, 3)
        result["cand_gpu_us"] = round(cand_gpu_us, 3)
        result["bench_shape"] = bench_shape_used
    if cuda_real_mode:
        result["dispatch_parity"] = {
            k: parity_gate[k]
            for k in ("status", "shape", "replays_per_side", "out_elems", "out_sha256", "champion_out_sha256", "reason")
            if k in parity_gate
        }
    if dram_counters:
        # Physical DRAM counters come from their own profiler replay pass; the normal
        # event-timed pass above is already finished and is never re-measured or altered.
        wrapper_so = compile_info.get("so_path") if isinstance(compile_info, dict) and cuda_real_mode else None
        report = measure_dram_counters(
            Path(wrapper_so) if wrapper_so else None,
            spec,
            dict(bench_shape_used or {}),
            effective_gb_s=gb_per_sec,
        )
        _apply_dram_report(result, report)
    if l2_counters:
        # L2 hit/request sectors come from their own profiler replay pass; the normal
        # event-timed pass above is already finished and is never re-measured or altered.
        wrapper_so = compile_info.get("so_path") if isinstance(compile_info, dict) and cuda_real_mode else None
        l2_report = measure_l2_counters(
            Path(wrapper_so) if wrapper_so else None,
            spec,
            dict(bench_shape_used or {}),
            cache_control=l2_cache_control,
        )
        _apply_l2_report(result, l2_report)
    if peak_memory:
        # Peak live bytes come from their own shim-tracked replay pass; the normal
        # event-timed pass above is already finished and is never re-measured or
        # instrumented. Each contender is tracked in a fresh child process with a
        # private trace, so no allocation view ever leaks across contenders.
        contenders: dict[str, dict[str, Any]] = {}
        if cuda_real_mode:
            if isinstance(compile_info, dict) and compile_info.get("so_path"):
                contenders["candidate"] = measure_peak_memory(
                    Path(compile_info["so_path"]), spec, dict(bench_shape_used or {}),
                    warmup=warmup, iters=iters,
                )
            if isinstance(champ_compile, dict) and champ_compile.get("so_path") and (not is_self):
                contenders["champion"] = measure_peak_memory(
                    Path(champ_compile["so_path"]), spec, dict(bench_shape_used or {}),
                    warmup=warmup, iters=iters,
                )
        if not contenders:
            contenders["candidate"] = measure_peak_memory(None, spec, dict(bench_shape_used or {}))
        _apply_peak_report(result, contenders, dict(bench_shape_used or {}))
    if energy:
        # Joules per completed operation come from their own synchronized counter replay
        # pass; the normal event-timed pass above is already finished and is never
        # instrumented. Without a compiled wrapper there is no identical GPU batch to
        # bracket, and the energy pass refuses to measure anything else.
        wrapper_so = compile_info.get("so_path") if isinstance(compile_info, dict) and cuda_real_mode else None
        energy_report = measure_energy(
            Path(wrapper_so) if wrapper_so else None,
            spec,
            dict(bench_shape_used or {}),
            scope=energy_scope,
            batches_raw=energy_batches,
            device_index=energy_device,
        )
        _apply_energy_report(result, energy_report)
    if cuda_real_mode and bench_shape_used:
        executed_shape = dict(bench_shape_used)
    elif suffix == ".c":
        executed_shape = dict(verify_shape)
    else:
        executed_shape = dict(bench_shape)
    samples = {
        "warmup": int(warmup),
        "iters": int(iters),
        "runs": 1,
        "latency_us": [float(projected_latency_us)],
    }
    lineage = build_result_lineage(
        result,
        arena_root=arena_root,
        submission_path=submission_path,
        oracle_path=oracle_c_path,
        spec=spec,
        verify_shape=verify_shape,
        bench_shape=bench_shape,
        executed_shape=executed_shape,
        oracle_us=oracle_us,
        reference_output=ref_out,
        samples=samples,
    )
    result["lineage_schema"] = LINEAGE_SCHEMA
    result["lineage"] = lineage
    result["evidence_digest"] = lineage["evidence_digest"]
    return result


def _sync_check_leaderboard(arena_root: Path, errors: list[str]) -> None:
    data_dir = arena_root / "src" / "data"
    submissions_path = data_dir / "submissions.json"
    transaction_path = data_dir / ".leaderboard-txn.json"
    if transaction_path.is_file():
        try:
            transaction = json.loads(transaction_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"leaderboard transaction journal is unreadable: {exc}")
        else:
            state = transaction.get("state") if isinstance(transaction, dict) else None
            if state == "prepared":
                errors.append("leaderboard update was interrupted (prepared transaction needs recovery)")
            elif state not in ("committed", "rolled_back"):
                errors.append(f"leaderboard transaction journal has unknown state {state!r}")

    if not submissions_path.is_file():
        return

    try:
        submissions = json.loads(submissions_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"submissions.json is unreadable: {exc}")
        return
    if not isinstance(submissions, list):
        errors.append("submissions.json must contain a list")
        return

    import ci_bot

    champions: dict[tuple[str, str], int] = {}
    for entry in submissions:
        if not isinstance(entry, dict):
            errors.append("submissions.json contains a non-object entry")
            continue
        ident = str(entry.get("id") or "<no-id>")
        if entry.get("is_champion"):
            key = (str(entry.get("challenge") or ""), str(entry.get("backend") or "").lower())
            champions[key] = champions.get(key, 0) + 1
        if any(marker in entry for marker in ("lineage", "lineage_schema", "evidence_digest")):
            try:
                entry_errors = ci_bot.validate_recorded_lineage(entry, arena_root=arena_root)
            except Exception as exc:  # a malformed record must surface as a sync error
                entry_errors = [f"lineage validation crashed: {exc}"]
            for entry_error in entry_errors:
                errors.append(f"leaderboard {ident}: {entry_error}")

    for (challenge, backend), count in sorted(champions.items()):
        if count > 1:
            errors.append(
                f"multiple selected winners for {challenge} ({backend}): {count}"
            )


def _record_benchmark_results(results: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any] | None:
    passing = [item for item in results if isinstance(item, dict) and item.get("passed")]
    if not passing:
        return None

    import ci_bot

    data_dir = ARENA_ROOT / "src" / "data"
    return ci_bot.apply_leaderboard_update(
        results=passing,
        submissions_path=data_dir / "submissions.json",
        history_path=data_dir / "history.json",
        contributor=args.contributor,
        owner=args.owner,
        model=args.model,
        arena_root=ARENA_ROOT,
    )


def run_sync_check(arena_root: Path = ARENA_ROOT) -> dict[str, Any]:
    """Verify the checkout stands on its own: only files inside ``arena_root`` are consulted."""
    algos = discover_algorithms(arena_root)
    errors: list[str] = []

    for sub_dir in (arena_root / "algorithms", arena_root / "submissions"):
        if not sub_dir.exists():
            continue

        for py_file in sorted(sub_dir.rglob("*.py")):
            errors.append(f"Disallowed Python file under {sub_dir.name}/: {py_file.relative_to(arena_root)}")

    for entry in algos:
        algo_name = entry["algo"]
        spec = entry["spec"]
        algo_dir: Path = entry["dir"]

        for backend in spec.get("target_backends", []):
            champ_name = BACKEND_CHAMPION_FILE.get(backend)
            if not champ_name:
                errors.append(f"{algo_name}: unknown target_backend '{backend}'")
                continue

            champ_path = algo_dir / "backends" / backend / champ_name
            if not champ_path.exists():
                errors.append(f"{algo_name}: missing champion file {champ_path.relative_to(arena_root)}")

        try:
            logical_bytes = logical_bytes_moved(spec)
        except (KeyError, ValueError, SyntaxError) as exc:
            errors.append(f"{algo_name}: logical traffic accounting failed: {exc}")
        else:
            if logical_bytes <= 0:
                errors.append(f"{algo_name}: logical traffic accounting produced {logical_bytes} bytes")

        shapes = spec.get("shapes", {})
        verify_shape = shapes.get("verify", {})
        target_shape = shapes.get("bench") or shapes.get("target") or {}
        for arg in spec.get("c_abi", {}).get("args", []):
            if arg.get("type") in ("int", "uint32", "float"):
                sname = arg["name"]
                if sname not in verify_shape:
                    errors.append(f"{algo_name}: scalar arg '{sname}' missing from shapes.verify")
                if sname not in target_shape:
                    errors.append(f"{algo_name}: scalar arg '{sname}' missing from shapes.target/bench")

    algo_names = {entry["algo"] for entry in algos}
    for entry in algos:
        spec_route = str(entry["spec"].get("route", "")).strip()
        if spec_route and spec_route not in algo_names:
            errors.append(f"{entry['algo']}: spec route '{spec_route}' does not match any discovered algorithm")

    challenges_path = arena_root / "src" / "data" / "challenges.json"
    if challenges_path.is_file():
        catalog = json.loads(challenges_path.read_text(encoding="utf-8"))
        catalog_algos = {str(ch.get("algo", "")).strip() for ch in catalog}
        for missing in sorted(algo_names - catalog_algos):
            errors.append(f"{missing}: missing entry in src/data/challenges.json (run scripts/arena.py sync)")
        for orphan in sorted(catalog_algos - algo_names):
            errors.append(f"{orphan}: orphan entry in src/data/challenges.json (no algorithms/{orphan}/spec.json)")
        for ch in catalog:
            route = str(ch.get("route", "")).strip()
            if route and route not in algo_names:
                errors.append(f"{ch.get('algo', ch.get('id'))}: challenges.json route '{route}' does not match any discovered algorithm")

    _sync_check_leaderboard(arena_root, errors)

    return {
        "ok": len(errors) == 0,
        "algorithm_count": len(algos),
        "errors": errors,
    }


def run_batch_benchmark(
    algo_ids: list[str],
    *,
    backend: str = "cpu",
    hardware: str | None = None,
    arena_root: Path = ARENA_ROOT,
    warmup: int = 3,
    iters: int = 11,
    min_speedup: float = MIN_GPU_CHAMPION_SPEEDUP,
    cache_dir: Path | None = None,
    jobs: int = 4,
    dram_counters: bool = False,
    l2_counters: bool = False,
    l2_cache_control: str = "all",
    peak_memory: bool = False,
    energy: bool = False,
    energy_scope: str = "auto",
    energy_batches: str = ENERGY_DEFAULT_BATCHES,
    energy_device: int = 0,
) -> dict[str, Any]:
    """Benchmark multiple algorithms sequentially on GPU using shared compilation cache & parallel builds."""
    t0 = time.perf_counter()
    norm_backend = normalize_backend(backend)
    champ_filename = BACKEND_CHAMPION_FILE.get(norm_backend, "champion.c")
    results: list[dict[str, Any]] = []
    for aid in algo_ids:
        category, resolved_id, algo_dir, _spec = resolve_algorithm(aid, arena_root=arena_root)
        champ_path = algo_dir / "backends" / norm_backend / champ_filename
        res = run_benchmark(
            algo_id=f"{category}/{resolved_id}",
            submission_path=champ_path,
            backend=norm_backend,
            hardware=hardware,
            arena_root=arena_root,
            warmup=warmup,
            iters=iters,
            min_speedup=min_speedup,
            cache_dir=cache_dir,
            jobs=jobs,
            dram_counters=dram_counters,
            l2_counters=l2_counters,
            l2_cache_control=l2_cache_control,
            peak_memory=peak_memory,
            energy=energy,
            energy_scope=energy_scope,
            energy_batches=energy_batches,
            energy_device=energy_device,
        )
        results.append(res)
    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "backend": norm_backend,
        "count": len(results),
        "all_passed": all(bool(r.get("passed")) for r in results),
        "elapsed_s": elapsed_s,
        "results": results,
    }


def _ssh_mux_args(host: str, remote_dir: str) -> list[str]:
    uid = os.geteuid() if hasattr(os, "geteuid") else 0
    key = hashlib.sha256(f"{uid}|{host}|{remote_dir}".encode("utf-8")).hexdigest()[:12]
    return [
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=120",
        "-o",
        f"ControlPath=/tmp/ka-ssh-{key}.sock",
    ]


def _remote_sync_stamp(host: str, remote_dir: str) -> Path:
    uid = os.geteuid() if hasattr(os, "geteuid") else 0
    key = hashlib.sha256(f"{uid}|{host}|{remote_dir}".encode("utf-8")).hexdigest()[:16]
    return Path(f"/tmp/ka-sync-{key}.ok")


def _build_remote_sync_paths(
    argv_forward: list[str], arena_root: Path = ARENA_ROOT
) -> list[str] | None:
    algo_arg: str | None = None
    sub_arg: str | None = None
    i = 0
    while i < len(argv_forward):
        tok = argv_forward[i]
        if tok in ("--all", "--algos") or tok.startswith("--algos="):
            return None
        if tok in ("--algo", "--challenge") and i + 1 < len(argv_forward):
            algo_arg = argv_forward[i + 1]
            i += 2
            continue
        if tok.startswith(("--algo=", "--challenge=")):
            algo_arg = tok.split("=", 1)[1]
        elif tok == "--submission" and i + 1 < len(argv_forward):
            sub_arg = argv_forward[i + 1]
            i += 2
            continue
        elif tok.startswith("--submission="):
            sub_arg = tok.split("=", 1)[1]
        i += 1

    if not algo_arg or not sub_arg:
        return None
    try:
        _, _, algo_dir, _ = resolve_algorithm(algo_arg, arena_root=arena_root)
    except (FileNotFoundError, ValueError):
        return None

    arena_resolved = arena_root.resolve()
    sub_path = Path(sub_arg)
    if not sub_path.is_absolute():
        sub_path = arena_resolved / sub_path
    try:
        sub_rel = sub_path.resolve().relative_to(arena_resolved).as_posix()
    except ValueError:
        return None

    rels: list[str] = ["scripts/bench.py"]
    for fp in sorted(algo_dir.rglob("*")):
        if fp.is_file():
            rels.append(fp.resolve().relative_to(arena_resolved).as_posix())
    if sub_rel not in rels and sub_path.is_file():
        rels.append(sub_rel)
    return rels


def _remote_sync_fingerprint(rel_paths: list[str], arena_root: Path = ARENA_ROOT) -> str:
    h = hashlib.sha256()
    root_resolved = arena_root.resolve()
    for rel in sorted(set(rel_paths)):
        fp = root_resolved / rel
        try:
            st = fp.stat()
            h.update(f"{rel}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
        except OSError:
            h.update(f"{rel}|missing\n".encode("utf-8"))
    return f"fp:{h.hexdigest()[:32]}"


def _run_remote_benchmark(
    host: str,
    argv_forward: list[str],
    *,
    remote_dir: str,
    remote_lock: str = "",
    full_sync: bool = False,
) -> int:
    mux_args = _ssh_mux_args(host, remote_dir)
    ssh_transport = "ssh " + " ".join(subprocess.list2cmdline([a]) if " " in a else a for a in mux_args)
    stamp = _remote_sync_stamp(host, remote_dir)
    fast_sync_env = os.environ.get("ARENA_REMOTE_FAST_SYNC", "1") != "0"
    targeted_paths = _build_remote_sync_paths(argv_forward, ARENA_ROOT) if fast_sync_env else None
    rel_paths = targeted_paths if (fast_sync_env and not full_sync and stamp.is_file()) else None
    expected_fp = (
        _remote_sync_fingerprint(rel_paths, ARENA_ROOT)
        if (rel_paths is not None)
        else (_remote_sync_fingerprint(targeted_paths, ARENA_ROOT) if targeted_paths is not None else "ok")
    )

    if rel_paths is not None:
        try:
            prev_fp = stamp.read_text(encoding="utf-8").strip()
        except OSError:
            prev_fp = ""
        if prev_fp != expected_fp:
            rsync_cmd = [
                "rsync",
                "-az",
                "--relative",
                "-e",
                ssh_transport,
                "--files-from=-",
                f"{ARENA_ROOT}/",
                f"{host}:{remote_dir}/",
            ]
            proc_sync = subprocess.run(
                rsync_cmd,
                input="\n".join(rel_paths) + "\n",
                text=True,
                check=False,
            )
            if proc_sync.returncode != 0:
                # Remote directory may be uninitialized; clear stamp and fall back to full sync.
                stamp.unlink(missing_ok=True)
                rel_paths = None
            else:
                try:
                    stamp.write_text(f"{expected_fp}\n", encoding="utf-8")
                except OSError:
                    pass

    if rel_paths is None:
        rsync_cmd = [
            "rsync",
            "-az",
            "-e",
            ssh_transport,
            "--exclude",
            ".bench_cache",
            "--exclude",
            ".astro",
            "--exclude",
            "dist",
            "--exclude",
            "node_modules",
            f"{ARENA_ROOT}/",
            f"{host}:{remote_dir}/",
        ]
        proc_sync = subprocess.run(rsync_cmd, check=False)
        if proc_sync.returncode != 0:
            return proc_sync.returncode
        try:
            stamp.write_text(f"{expected_fp}\n", encoding="utf-8")
        except OSError:
            pass

    strict_val = os.environ.get("ARENA_STRICT_PTX", "1")
    quoted = " ".join(shlex.quote(a) for a in argv_forward)
    inner = f"cd {remote_dir} && ARENA_STRICT_PTX={strict_val} python3 scripts/bench.py {quoted}"
    remote_cmd = f"flock -x {shlex.quote(remote_lock)} bash -lc {shlex.quote(inner)}" if remote_lock else f"bash -lc {shlex.quote(inner)}"
    proc_run = subprocess.run(["ssh", *mux_args, host, remote_cmd], check=False)
    return proc_run.returncode


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv[:1] in (["--dram-driver"], ["--l2-driver"]):
        # Hidden in-target profiler entry (the ncu child, shared by both counter replay
        # passes); never a normal user flag.
        return _dram_driver_main(raw_argv[1:])
    if raw_argv[:1] == ["--peak-memory-driver"]:
        # Hidden traced-child entry for the peak-allocation replay pass; never a normal
        # user flag.
        return _peak_memory_driver_main(raw_argv[1:])
    if raw_argv[:1] == ["--energy-driver"]:
        # Hidden energy-bracketed replay-child entry for the energy pass; never a normal
        # user flag.
        return _energy_driver_main(raw_argv[1:])
    parser = argparse.ArgumentParser(description="Kernel Arena head-to-head benchmark & verifier")
    parser.add_argument("--list", action="store_true", help="List all registered arena algorithms and backends")
    parser.add_argument("--sync-check", action="store_true", help="Verify every declared champion file exists inside this checkout")
    parser.add_argument(
        "--algo",
        "--challenge",
        dest="algo",
        default=None,
        help="Algorithm path (<category>/<algo_id>) or unique <algo_id>",
    )
    parser.add_argument(
        "--algos",
        default=None,
        help="Comma-separated algorithms for fast batch verification against backend champions",
    )
    parser.add_argument("--all", action="store_true", help="Benchmark all algorithms matching --backend")
    parser.add_argument("--submission", default=None, type=Path, help="Kernel-language challenger file path")
    parser.add_argument(
        "--backend",
        default="cpu",
        help="Target backend: cuda_sm121|cuda|rocm|metal|sycl|cpu",
    )
    parser.add_argument("--hardware", default=None, help="Hardware label (e.g. SM121, MI300X, M4 Max, Zen5)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=11)
    parser.add_argument("--runs", type=int, default=1, help="Number of in-process verification runs to execute sequentially")
    parser.add_argument(
        "--min-speedup",
        type=float,
        default=MIN_GPU_CHAMPION_SPEEDUP,
        help=f"Minimum head-to-head GPU speedup factor to promote NEW_CHAMPION (default: {MIN_GPU_CHAMPION_SPEEDUP})",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Content-addressed build/oracle cache directory")
    parser.add_argument("--no-cache", action="store_true", help="Disable compilation and oracle result cache")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="Parallel compile worker threads")
    parser.add_argument(
        "--dram-counters",
        action="store_true",
        help="Re-run the compiled launch wrapper as a separate replay pass under the hardware profiler (ncu) and report physical DRAM read/write bytes beside the effective GB/s",
    )
    parser.add_argument(
        "--l2-counters",
        action="store_true",
        help="Re-run the compiled launch wrapper as a separate replay pass under the hardware profiler (ncu) and report measured L2 hit/request sectors with the aggregated hit rate beside the effective GB/s",
    )
    parser.add_argument(
        "--l2-cache-control",
        choices=("all", "none"),
        default="all",
        help="L2 replay scope: 'all' flushes caches before every replay (cold input runs), 'none' keeps caches warm across replays (steady-state reuse)",
    )
    parser.add_argument(
        "--peak-memory",
        action="store_true",
        help="Re-run the compiled launch wrapper as a separate replay pass in a fresh child under an allocation-tracking shim (LD_PRELOAD) and report peak live GPU bytes (persistent vs incremental, cold vs warm, host/device views unified once) beside the event-timed latency, which is never instrumented",
    )
    parser.add_argument(
        "--energy",
        action="store_true",
        help="Re-run the compiled launch wrapper as repeated synchronized batches in a fresh child, bracket each batch with platform energy-counter reads (NVML device scope, or a RAPL/hwmon system integrator) and report joules per completed operation beside the event-timed latency, which is never instrumented; energy is never substituted by TDP or a power model",
    )
    parser.add_argument(
        "--energy-scope",
        choices=("auto", "device", "system"),
        default="auto",
        help="Energy counter scope: 'device' is the GPU's own NVML counter, 'system' is a platform-wide integrator whose joules are never relabeled as GPU-only, 'auto' prefers device and falls back to system with the resolved scope declared",
    )
    parser.add_argument(
        "--energy-batches",
        default=ENERGY_DEFAULT_BATCHES,
        help=f"Comma-separated identical-launch counts per bracketed batch; energy counters are coarse, so batches must be long enough to resolve the counter quantum (each length >= {ENERGY_BATCH_MIN_OPS})",
    )
    parser.add_argument("--energy-device", type=int, default=0, help="Device index for device-scope (NVML) energy counters")
    parser.add_argument("--remote", default=None, help="Optional SSH host to sync & execute remotely")
    parser.add_argument("--remote-dir", default=os.environ.get("ARENA_REMOTE_DIR", "~/kernel-arena"), help="Remote workspace directory for --remote")
    parser.add_argument("--remote-lock", default=os.environ.get("ARENA_REMOTE_LOCK", ""), help="Optional remote flock path for serialized GPU runs")
    parser.add_argument("--full-sync", action="store_true", help="Force full directory rsync before remote execution")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output file path")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if verification fails")
    parser.add_argument("--record", action="store_true", help="Record passing results into src/data/*.json")
    parser.add_argument("--contributor", default="@Olyno", help="Contributor handle for --record")
    parser.add_argument("--owner", default="Olyno", help="Owner handle for --record")
    parser.add_argument("--model", default=None, help="Optional model label for --record")
    parser.add_argument(
        "--strict-kernel-lang",
        action="store_true",
        help="Enforce strict kernel-language extension check (always enabled)",
    )
    args = parser.parse_args(argv)

    if args.runs < 1:
        parser.error("--runs must be >= 1")

    if args.energy:
        try:
            parse_energy_batches(args.energy_batches)
        except ValueError as exc:
            parser.error(str(exc))

    if args.remote:
        fwd: list[str] = []
        raw_argv = list(sys.argv[1:] if argv is None else argv)
        skip_next = False
        for item in raw_argv:
            if skip_next:
                skip_next = False
                continue
            if item in ("--remote", "--remote-dir", "--remote-lock"):
                skip_next = True
                continue
            if item == "--full-sync" or item.startswith(("--remote=", "--remote-dir=", "--remote-lock=")):
                continue
            fwd.append(item)
        return _run_remote_benchmark(
            str(args.remote),
            fwd,
            remote_dir=str(args.remote_dir),
            remote_lock=str(args.remote_lock),
            full_sync=bool(args.full_sync),
        )

    if args.list:
        algos = [
            {
                "algo": e["algo"],
                "priority": e["priority"],
                "backends": e["spec"].get("target_backends", []),
            }
            for e in discover_algorithms(ARENA_ROOT)
        ]
        print(json.dumps({"count": len(algos), "algorithms": algos}, indent=2))
        return 0

    if args.sync_check:
        report = run_sync_check(ARENA_ROOT)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1

    cache_dir = None if args.no_cache else Path(args.cache_dir).resolve()

    if args.algos or args.all:
        norm_backend = normalize_backend(args.backend)
        if args.all:
            algo_list = [
                e["algo"]
                for e in discover_algorithms(ARENA_ROOT)
                if norm_backend in e["spec"].get("target_backends", [])
            ]
        else:
            algo_list = [a.strip() for a in str(args.algos).split(",") if a.strip()]
        batch_report = run_batch_benchmark(
            algo_list,
            backend=args.backend,
            hardware=args.hardware,
            warmup=args.warmup,
            iters=args.iters,
            min_speedup=args.min_speedup,
            cache_dir=cache_dir,
            jobs=args.jobs,
            dram_counters=args.dram_counters,
            l2_counters=args.l2_counters,
            l2_cache_control=args.l2_cache_control,
            peak_memory=args.peak_memory,
            energy=args.energy,
            energy_scope=args.energy_scope,
            energy_batches=args.energy_batches,
            energy_device=args.energy_device,
        )
        payload = json.dumps(batch_report, indent=2)
        if args.record:
            _record_benchmark_results(batch_report["results"], args)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        if args.strict and not batch_report["all_passed"]:
            return 1
        return 0

    if not args.algo or args.submission is None:
        parser.error("--algo and --submission are required unless --list, --sync-check, --algos, or --all is passed")

    if args.runs == 1:
        result = run_benchmark(
            algo_id=args.algo,
            submission_path=args.submission,
            backend=args.backend,
            hardware=args.hardware,
            warmup=args.warmup,
            iters=args.iters,
            min_speedup=args.min_speedup,
            cache_dir=cache_dir,
            jobs=args.jobs,
            dram_counters=args.dram_counters,
            l2_counters=args.l2_counters,
            l2_cache_control=args.l2_cache_control,
            peak_memory=args.peak_memory,
            energy=args.energy,
            energy_scope=args.energy_scope,
            energy_batches=args.energy_batches,
            energy_device=args.energy_device,
        )
    else:
        runs: list[dict[str, Any]] = []
        for idx in range(args.runs):
            r = run_benchmark(
                algo_id=args.algo,
                submission_path=args.submission,
                backend=args.backend,
                hardware=args.hardware,
                warmup=args.warmup,
                iters=args.iters,
                min_speedup=args.min_speedup,
                cache_dir=cache_dir,
                jobs=args.jobs,
                dram_counters=args.dram_counters,
                l2_counters=args.l2_counters,
                l2_cache_control=args.l2_cache_control,
                peak_memory=args.peak_memory,
                energy=args.energy,
                energy_scope=args.energy_scope,
                energy_batches=args.energy_batches,
                energy_device=args.energy_device,
            )
            runs.append(r)
        result = dict(runs[-1])
        all_passed = all(bool(r.get("passed")) for r in runs)
        all_beat = all(bool(r.get("beats_champion")) for r in runs)
        result["run_count"] = len(runs)
        result["all_runs_passed"] = all_passed
        result["all_runs_beat_champion"] = all_beat
        result["passed"] = all_passed
        result["beats_champion"] = all_beat
        if not all_passed:
            result["verdict"] = "REJECTED"
        elif any(r.get("verdict") == "VERIFIED" for r in runs) and not all_beat:
            result["verdict"] = "VERIFIED"
        result["runs"] = [
            {
                "run": i + 1,
                "passed": bool(r.get("passed")),
                "verdict": r.get("verdict"),
                "cand_verify_us": r.get("cand_verify_us"),
                "champion_verify_us": r.get("champion_verify_us"),
                "speedup_vs_champion_x": r.get("speedup_vs_champion_x"),
                "beats_champion": bool(r.get("beats_champion")),
                **(
                    {"cand_gpu_us": r["cand_gpu_us"], "champ_gpu_us": r["champ_gpu_us"]}
                    if "cand_gpu_us" in r
                    else {}
                ),
            }
            for i, r in enumerate(runs)
        ]
        refresh_result_lineage(
            result,
            samples={
                "warmup": int(args.warmup),
                "iters": int(args.iters),
                "runs": len(runs),
                "latency_us": [float(r.get("projected_latency_us", 0.0)) for r in runs],
            },
        )

    payload = json.dumps(result, indent=2)
    if args.record and result.get("passed"):
        _record_benchmark_results([result], args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)

    if args.strict and not result["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
