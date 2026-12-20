#!/usr/bin/env python3
"""Benchmark SM121 arena champions across multi-context lengths (64 -> 256K)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402

DEFAULT_CTX_LENGTHS = [64, 4096, 9216, 32768, 65536, 131072, 262144]

# Context-scaling arena algorithms + how to build each context shape safely on GB10 UMA
CTX_ALGO_BUILDERS: dict[str, Any] = {
    "attention/qsa_decode": lambda ctx, base: {**base, "seq_len": ctx},
    "attention/qsa_prefill_fa2": lambda ctx, base: {**base, "seq_len": ctx},
    "attention/qsa_verify_sparse": lambda ctx, base: {
        **base,
        "page_tokens": 64,
        "n_pages": max(1, ctx // 64),
        "n_sel_pages": min(max(1, ctx // 64), 16),
    },
    "recurrence/gdn_prefill_flashqla": lambda ctx, base: {**base, "seq_len": ctx},
    "quantization/kv_quant_pack": lambda ctx, base: {**base, "rows": ctx},
}


def estimate_bytes_for_ctx(algo: str, shape: dict[str, Any]) -> int:
    """LEGACY per-context byte estimate, published only under the historical ``gbps`` field.

    The exact logical accounting is bench.logical_bytes_moved and is published as
    ``logical_gbps``; this estimate stays byte-for-byte stable so historical sweep points
    and current consumers of ``gbps`` keep their meaning.
    """
    if algo == "attention/qsa_decode":
        return 2 * int(shape["B"]) * int(shape["KV_heads"]) * int(shape["seq_len"]) * int(shape["D"])
    if algo == "attention/qsa_prefill_fa2":
        return 4 * int(shape["seq_len"]) * (int(shape["Q_heads"]) + 2 * int(shape["KV_heads"])) * int(shape["D"])
    if algo == "attention/qsa_verify_sparse":
        return 4 * int(shape["q_tokens"]) * int(shape["Q_heads"]) * int(shape["D"]) + (
            2 * int(shape["n_sel_pages"]) * int(shape["page_tokens"]) * int(shape["KV_heads"]) * int(shape["D"]) * 4
        )
    if algo == "recurrence/gdn_prefill_flashqla":
        return 4 * 4 * int(shape["seq_len"]) * int(shape["H"]) * int(shape["D"])
    if algo == "quantization/kv_quant_pack":
        return int(shape["rows"]) * int(shape["n_kv_heads"]) * int(shape["head_dim"]) * 5
    return 0


def estimate_tflops_for_ctx(algo: str, shape: dict[str, Any], latency_us: float) -> float | None:
    """Compute effective TFLOP/s for compute-bound O(N^2) attention prefill kernels."""
    if algo == "attention/qsa_prefill_fa2" and latency_us > 0:
        seq_len = int(shape["seq_len"])
        q_heads = int(shape["Q_heads"])
        head_dim = int(shape["D"])
        # Causal QK^T + PV: 2 * seq_len^2 * Q_heads * D FLOPs.
        flops = 2.0 * seq_len * seq_len * q_heads * head_dim
        return round((flops / (latency_us * 1e-6)) / 1e12, 2)
    return None


def _bound_for_algo(algo: str) -> str:
    return "compute" if algo == "attention/qsa_prefill_fa2" else "memory"


def sweep_context_lengths(
    *,
    ctx_lengths: list[int],
    backend: str = "cuda_sm121",
    max_dense_fa2_ctx: int = 32768,
) -> dict[str, Any]:
    algo_sweeps: dict[str, list[dict[str, Any]]] = {}

    for algo_id, shape_fn in CTX_ALGO_BUILDERS.items():
        _cat, short_id, algo_dir, spec = bench.resolve_algorithm(algo_id, ARENA_ROOT)
        champ_file = bench.BACKEND_CHAMPION_FILE[backend]
        champ_path = algo_dir / "backends" / backend / champ_file
        if not champ_path.exists():
            continue

        verify_inputs = bench.generate_inputs_from_spec(spec, spec["shapes"]["verify"])
        base_shape = dict(spec["shapes"]["target"])
        points: list[dict[str, Any]] = []

        with tempfile.TemporaryDirectory() as td:
            comp = bench.compile_cuda_shared_runner(
                short_id, spec, backend, champ_path, Path(td), tag="ctx_sweep"
            )
            if not comp.get("compiled"):
                algo_sweeps[algo_id] = [{"ctx": 0, "status": "compile_failed", "reason": comp.get("reason", "")}]
                continue
            so_path = Path(comp["so_path"])

            for ctx in ctx_lengths:
                if algo_id == "attention/qsa_prefill_fa2" and ctx > max_dense_fa2_ctx:
                    points.append({
                        "ctx": ctx,
                        "status": "skipped_dense_o_n2",
                        "latency_us": None,
                        "gbps": None,
                        "logical_gbps": None,
                        "physical_dram_gbps": None,
                        "note": "Engine switches to Sparse QSA above 64K; dense O(N^2) benchmark capped at 32K.",
                    })
                    continue

                shape = shape_fn(ctx, base_shape)
                iters = 3 if ctx >= 65536 else 7
                warmup = 1 if ctx >= 65536 else 2
                res = bench.execute_cuda_runner(
                    so_path,
                    spec,
                    verify_inputs,
                    shape,
                    warmup=warmup,
                    iters=iters,
                    verify_shape=spec["shapes"]["verify"],
                )
                if not res.get("ok"):
                    points.append({
                        "ctx": ctx,
                        "status": "oom" if res.get("oom") else "error",
                        "attempted_shape": res.get("attempted_shape", shape),
                        "latency_us": None,
                        "gbps": None,
                        "logical_gbps": None,
                        "physical_dram_gbps": None,
                        "note": str(res.get("reason", "execution failed")),
                    })
                    continue

                if res.get("bench_shape_used") != shape:
                    points.append({
                        "ctx": ctx,
                        "status": "shape_mismatch",
                        "attempted_shape": shape,
                        "bench_shape_used": res.get("bench_shape_used"),
                        "latency_us": None,
                        "gbps": None,
                        "logical_gbps": None,
                        "physical_dram_gbps": None,
                        "note": f"Geometry mismatch: requested {shape}, got {res.get('bench_shape_used')}",
                    })
                    continue

                lat_us = float(res["bench_gpu_us"])
                bytes_moved = estimate_bytes_for_ctx(algo_id, shape)
                gbps = round((bytes_moved / max(lat_us * 1e-6, 1e-12)) / 1e9, 2)
                logical_bytes = bench.logical_bytes_moved(spec, shape)
                logical_gbps_pt = round(bench.logical_gbps(logical_bytes, max(lat_us, 1e-6)), 2)
                tflops = estimate_tflops_for_ctx(algo_id, shape, lat_us)
                us_per_1k = round(lat_us / max(ctx / 1000.0, 1e-9), 3)
                point: dict[str, Any] = {
                    "ctx": ctx,
                    "status": "ok",
                    "bound": _bound_for_algo(algo_id),
                    "latency_us": round(lat_us, 2),
                    "us_per_1k_tok": us_per_1k,
                    "gbps": gbps,
                    "logical_bytes_moved": logical_bytes,
                    "logical_gbps": logical_gbps_pt,
                    "physical_dram_gbps": None,
                    "spills_bytes": int(comp.get("spills_bytes", 0)),
                }
                if tflops is not None:
                    point["tflops"] = tflops
                points.append(point)
                if tflops is not None:
                    print(f"[{algo_id}] ctx={ctx}: {lat_us:.2f} us ({us_per_1k:.2f} us/1K tok, {tflops:.2f} TFLOP/s)", flush=True)
                else:
                    print(f"[{algo_id}] ctx={ctx}: {lat_us:.2f} us ({us_per_1k:.2f} us/1K tok, {gbps:.1f} GB/s, logical {logical_gbps_pt} GB/s)", flush=True)

        algo_sweeps[algo_id] = points

    return algo_sweeps


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-context SM121 GPU benchmark sweep.")
    parser.add_argument(
        "--out",
        default=str(ARENA_ROOT / "src" / "data" / "context_sweeps.json"),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--max-dense-fa2-ctx",
        type=int,
        default=32768,
        help="Max context length for dense O(N^2) FA2 prefill.",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    algo_sweeps = sweep_context_lengths(
        ctx_lengths=DEFAULT_CTX_LENGTHS,
        max_dense_fa2_ctx=args.max_dense_fa2_ctx,
    )
    existing["algo_sweeps"] = algo_sweeps
    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
