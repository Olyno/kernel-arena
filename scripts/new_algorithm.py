#!/usr/bin/env python3
"""One-command scaffolder for new Kernel Arena algorithms (kernel-language only)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ARENA_ROOT = Path(__file__).resolve().parent.parent
IDENT_RE = re.compile(r"^[a-z][a-z0-9_]*$")

BACKEND_TEMPLATES = {
    "cuda_sm121": (
        "champion.cu",
        """// CUDA SM121 (Blackwell) champion kernel for {cat}/{aid}.
#include <cuda_runtime.h>

__global__ void {aid}_sm121_kernel(
    int total,
    const float* __restrict__ x,
    float* __restrict__ out
) {{
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < total) {{
        out[idx] = x[idx];
    }}
}}

extern "C" void {aid}_cuda_launch(int batch, int N, const float* x, float* out, cudaStream_t stream) {{
    const int total = batch * N;
    {aid}_sm121_kernel<<<(total + 255) / 256, 256, 0, stream>>>(total, x, out);
}}
""",
    ),
    "cuda": (
        "champion.cu",
        """// Portable CUDA champion kernel for {cat}/{aid}.
#include <cuda_runtime.h>

__global__ void {aid}_cuda_kernel(
    int total,
    const float* __restrict__ x,
    float* __restrict__ out
) {{
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < total) {{
        out[idx] = x[idx];
    }}
}}
""",
    ),
    "rocm": (
        "champion.hip",
        """// ROCm HIP champion kernel for {cat}/{aid}.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#define __global__
#endif

__global__ void {aid}_hip_kernel(
    int total,
    const float* __restrict__ x,
    float* __restrict__ out
) {{
#if defined(__HIPCC__)
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < total) {{
        out[idx] = x[idx];
    }}
#else
    (void)total; (void)x; (void)out;
#endif
}}
""",
    ),
    "metal": (
        "champion.metal",
        """// Metal champion kernel for {cat}/{aid}.
#include <metal_stdlib>
using namespace metal;

kernel void {aid}_metal_kernel(
    device const float* x [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint& total  [[buffer(2)]],
    uint idx              [[thread_position_in_grid]]
) {{
    if (idx < total) {{
        out[idx] = x[idx];
    }}
}}
""",
    ),
    "sycl": (
        "champion.hpp",
        """// SYCL champion kernel for {cat}/{aid}.
#pragma once
#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_DEVICE_ONLY__)
#include <sycl/sycl.hpp>
namespace nie_arena {{
inline void launch_{aid}_sycl(sycl::queue& q, int total, const float* x, float* out) {{
    q.parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> idx) {{
        const int i = static_cast<int>(idx[0]);
        out[i] = x[i];
    }});
}}
}}
#endif
""",
    ),
}


def _validate_ident(value: str, label: str) -> str:
    norm = value.strip().lower().replace("-", "_")
    if not IDENT_RE.match(norm):
        raise ValueError(f"Invalid {label} '{value}': must match ^[a-z][a-z0-9_]*$")
    return norm


def scaffold_algorithm(
    category: str,
    algo_id: str,
    title: str,
    priority: str = "general",
    summary: str = "",
    metric_unit: str = "GB/s",
    backends: list[str] | None = None,
    engine_sources: list[str] | None = None,
    arena_root: Path = ARENA_ROOT,
    route: str | None = None,
    register: bool = True,
) -> Path:
    cat = _validate_ident(category, "category")
    aid = _validate_ident(algo_id, "id")
    if priority not in ("sm121_priority", "general"):
        raise ValueError(f"Invalid priority '{priority}': expected 'sm121_priority' or 'general'")

    req_backends = [b.strip().lower() for b in (backends or ["cuda_sm121"]) if b.strip().lower() != "cpu"]
    for b in req_backends:
        if b not in BACKEND_TEMPLATES:
            raise ValueError(f"Unsupported kernel backend '{b}'. Choose from: {', '.join(BACKEND_TEMPLATES)}")

    algo_dir = arena_root / "algorithms" / cat / aid
    if algo_dir.exists():
        raise FileExistsError(f"Algorithm directory already exists: {algo_dir}")

    summary_text = summary.strip() or f"Geometry-generic {title} kernel across {cat} workloads."
    symbol = f"{aid}_run"
    target_backends = req_backends + ["cpu"]

    c_abi: dict[str, object] = {
        "symbol": symbol,
        "args": [
            {"name": "batch", "type": "int"},
            {"name": "N", "type": "int"},
            {"name": "x", "type": "float*", "len_expr": "batch*N", "init": {"kind": "uniform", "low": -1.0, "high": 1.0}},
            {"name": "out", "type": "float*", "role": "output", "len_expr": "batch*N"},
        ],
    }
    if any(b in ("cuda_sm121", "cuda") for b in req_backends):
        c_abi["cuda_symbol"] = f"{aid}_cuda_launch"

    spec = {
        "id": aid,
        "category": cat,
        "title": title,
        "priority": priority,
        "summary": summary_text,
        "engine_sources": engine_sources or [],
        "shapes": {
            "target": {"batch": 64, "N": 4096},
            "verify": {"batch": 4, "N": 256},
        },
        "seed": 4301,
        "bytes_moved_target": 2097152,
        "tolerances": {"max_abs_err": 0.0001, "rel_l2": 0.0001},
        "metric_unit": metric_unit,
        "target_backends": target_backends,
        "c_abi": c_abi,
    }
    if route:
        spec["route"] = route.strip()

    champion_c = f"""/* Geometry-generic C99 champion & oracle for {cat}/{aid} ({title}). */
void {symbol}(
    int batch,
    int N,
    const float* x,
    float* out
) {{
    const int total = batch * N;
    for (int i = 0; i < total; ++i) {{
        out[i] = x[i];
    }}
}}
"""

    files: dict[Path, str] = {
        algo_dir / "spec.json": json.dumps(spec, indent=2) + "\n",
        algo_dir / "backends" / "cpu" / "champion.c": champion_c,
    }

    for b in req_backends:
        filename, tmpl = BACKEND_TEMPLATES[b]
        files[algo_dir / "backends" / b / filename] = tmpl.format(cat=cat, aid=aid)

    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    if register and (arena_root / "src" / "data" / "challenges.json").is_file():
        import arena as arena_cli

        arena_cli.sync_catalog(arena_root)

    return algo_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scaffold a new Kernel Arena algorithm (kernel languages only)")
    parser.add_argument("--category", required=True, help="Category slug (e.g. gemm, attention, quantization)")
    parser.add_argument("--id", required=True, dest="algo_id", help="Algorithm identifier (e.g. zen_qsa)")
    parser.add_argument("--title", required=True, help="Human-readable algorithm title")
    parser.add_argument(
        "--priority",
        default="general",
        choices=["sm121_priority", "general"],
        help="Priority tier (default: general)",
    )
    parser.add_argument("--summary", default="", help="Short algorithm description")
    parser.add_argument("--metric-unit", default="GB/s", help="Primary metric unit (e.g. GB/s, us, TFLOP/s)")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["cuda_sm121"],
        help="Kernel backends to scaffold alongside cpu (e.g. cuda_sm121 rocm metal)",
    )
    parser.add_argument(
        "--engine-sources",
        nargs="*",
        default=[],
        help="Optional engine/ source file paths mapped to this algorithm",
    )
    parser.add_argument(
        "--route",
        default=None,
        help="Optional canonical route (<category>/<primary_id>) for grouping variants",
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="Skip auto-registering the algorithm in src/data/challenges.json",
    )
    parser.add_argument("--root", type=Path, default=ARENA_ROOT, help="Arena root directory")
    args = parser.parse_args(argv)

    algo_dir = scaffold_algorithm(
        category=args.category,
        algo_id=args.algo_id,
        title=args.title,
        priority=args.priority,
        summary=args.summary,
        metric_unit=args.metric_unit,
        backends=args.backends,
        engine_sources=args.engine_sources,
        arena_root=args.root,
        route=args.route,
        register=not args.no_register,
    )
    print(f"Scaffolded kernel-language algorithm at {algo_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
