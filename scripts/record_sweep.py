#!/usr/bin/env python3
"""Append dated engine or algorithm sweep snapshots to context_sweeps.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_FILE = Path(__file__).resolve().parent.parent / "src" / "data" / "context_sweeps.json"


def load_sweeps(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"algo_sweeps": {}, "engine_ctx_sweep": [], "drafting_ab": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_sweeps(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _upsert_snapshot(history: list[dict[str, Any]], snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    snap_id = snapshot["id"]
    out: list[dict[str, Any]] = []
    replaced = False
    for existing in history:
        item = dict(existing)
        item["is_current"] = False
        if item.get("id") == snap_id:
            out.append({**snapshot, "is_current": True})
            replaced = True
        else:
            out.append(item)
    if not replaced:
        out.append({**snapshot, "is_current": True})
    return out


def record_engine_sweep(
    path: Path,
    *,
    snap_id: str,
    label: str,
    date: str,
    rows: list[dict[str, Any]],
    model: str = "",
    color: str = "#FF4D00",
    set_current: bool = True,
) -> dict[str, Any]:
    data = load_sweeps(path)
    history = list(data.get("engine_ctx_history") or [])
    if not history and data.get("engine_ctx_sweep"):
        history.append(
            {
                "id": "baseline",
                "label": "Initial Baseline",
                "date": date,
                "model": str((data.get("metadata") or {}).get("model_note") or ""),
                "color": "#71717A",
                "is_current": False,
                "rows": data["engine_ctx_sweep"],
            }
        )
    snap: dict[str, Any] = {
        "id": snap_id,
        "label": label,
        "date": date,
        "color": color,
        "is_current": set_current,
        "rows": rows,
    }
    if model:
        snap["model"] = model
    data["engine_ctx_history"] = _upsert_snapshot(history, snap)
    if set_current:
        data["engine_ctx_sweep"] = rows
    save_sweeps(path, data)
    return data


def record_algo_sweep(
    path: Path,
    *,
    algo: str,
    snap_id: str,
    label: str,
    date: str,
    points: list[dict[str, Any]],
    set_current: bool = True,
) -> dict[str, Any]:
    data = load_sweeps(path)
    all_hist = dict(data.get("algo_sweep_history") or {})
    algo_hist = list(all_hist.get(algo) or [])
    cur_points = (data.get("algo_sweeps") or {}).get(algo)
    if not algo_hist and cur_points:
        algo_hist.append(
            {
                "id": "baseline",
                "label": "Initial Baseline",
                "date": date,
                "is_current": False,
                "points": cur_points,
            }
        )
    snap = {
        "id": snap_id,
        "label": label,
        "date": date,
        "is_current": set_current,
        "points": points,
    }
    all_hist[algo] = _upsert_snapshot(algo_hist, snap)
    data["algo_sweep_history"] = all_hist
    if set_current:
        sweeps = dict(data.get("algo_sweeps") or {})
        sweeps[algo] = points
        data["algo_sweeps"] = sweeps
    save_sweeps(path, data)
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record dated sweep snapshots in context_sweeps.json")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE, help="Path to context_sweeps.json")
    sub = parser.add_subparsers(dest="kind", required=True)

    p_eng = sub.add_parser("engine", help="Append an engine context-length sweep snapshot")
    p_eng.add_argument("--id", required=True, dest="snap_id")
    p_eng.add_argument("--label", required=True)
    p_eng.add_argument("--date", required=True)
    p_eng.add_argument("--model", default="")
    p_eng.add_argument("--color", default="#FF4D00")
    p_eng.add_argument("--rows-json", required=True, type=Path, help="JSON file containing rows list")

    p_algo = sub.add_parser("algo", help="Append a per-algorithm scaling sweep snapshot")
    p_algo.add_argument("--algo", required=True)
    p_algo.add_argument("--id", required=True, dest="snap_id")
    p_algo.add_argument("--label", required=True)
    p_algo.add_argument("--date", required=True)
    p_algo.add_argument("--points-json", required=True, type=Path, help="JSON file containing points list")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.kind == "engine":
        rows = json.loads(args.rows_json.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            print("[ERROR] rows JSON must be a non-empty list", file=sys.stderr)
            return 1
        record_engine_sweep(
            args.file,
            snap_id=args.snap_id,
            label=args.label,
            date=args.date,
            rows=rows,
            model=args.model,
            color=args.color,
        )
        print(f"recorded engine snapshot '{args.snap_id}' ({len(rows)} rows) -> {args.file}")
        return 0
    if args.kind == "algo":
        points = json.loads(args.points_json.read_text(encoding="utf-8"))
        if not isinstance(points, list) or not points:
            print("[ERROR] points JSON must be a non-empty list", file=sys.stderr)
            return 1
        record_algo_sweep(
            args.file,
            algo=args.algo,
            snap_id=args.snap_id,
            label=args.label,
            date=args.date,
            points=points,
        )
        print(f"recorded algo snapshot '{args.algo}:{args.snap_id}' ({len(points)} pts) -> {args.file}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
