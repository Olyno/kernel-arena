#!/usr/bin/env python3
"""Unified Kernel Arena CLI: add, sync, bench, compare, and doctor."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ARENA_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench  # noqa: E402

CATEGORY_LABELS: dict[str, tuple[str, str]] = {
    "gemm": ("GEMM", "vermilion"),
    "moe": ("MoE", "cyan"),
    "attention": ("Attention", "vermilion"),
    "recurrence": ("Recurrence", "vermilion"),
    "norms": ("Norms", "vermilion"),
    "sampling": ("Sampling", "yellow"),
    "quantization": ("Quantization", "cyan"),
    "spec": ("Speculative", "vermilion"),
    "vision_media": ("Vision & Media", "cyan"),
}


def _next_issue_id(challenges: list[dict[str, Any]]) -> str:
    max_num = 0
    for ch in challenges:
        m = re.match(r"^CH-(\d+)$", str(ch.get("issue", "")).strip())
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"CH-{max_num + 1:02d}"


def _champion_files_for(spec: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for backend in spec.get("target_backends", []):
        fname = bench.BACKEND_CHAMPION_FILE.get(backend)
        if fname:
            out[backend] = fname
    return out


def _build_challenge_entry(entry: dict[str, Any], issue: str) -> dict[str, Any]:
    spec = entry["spec"]
    cat = str(entry["category"])
    cat_label, accent = CATEGORY_LABELS.get(cat, (cat.replace("_", " ").title(), "cyan"))
    geometry = dict(spec.get("shapes", {}).get("bench") or spec.get("shapes", {}).get("target") or {})
    card: dict[str, Any] = {
        "id": entry["id"],
        "algo": entry["algo"],
        "issue": issue,
        "title": spec.get("title", entry["id"]),
        "subtitle": spec.get("summary", spec.get("title", entry["id"])),
        "category": cat,
        "category_label": cat_label,
        "priority": spec.get("priority", "general"),
        "metric_unit": spec.get("metric_unit", "GB/s"),
        "geometry": geometry,
        "tolerances": dict(spec.get("tolerances", {})),
        "roofline_target": spec.get("roofline_target", "85% Peak Bandwidth"),
        "accent": accent,
        "engine_sources": list(spec.get("engine_sources", [])),
        "champion_files": _champion_files_for(spec),
        "baselines": {},
    }
    route = str(spec.get("route", "")).strip()
    if route:
        card["route"] = route
    return card


def sync_catalog(arena_root: Path = ARENA_ROOT, *, check_only: bool = False) -> dict[str, Any]:
    """Synchronize src/data/challenges.json with algorithms/*/*/spec.json."""
    challenges_path = arena_root / "src" / "data" / "challenges.json"
    discovered = bench.discover_algorithms(arena_root)
    algo_map = {e["algo"]: e for e in discovered}
    challenges: list[dict[str, Any]] = (
        json.loads(challenges_path.read_text(encoding="utf-8")) if challenges_path.is_file() else []
    )
    by_algo = {str(ch.get("algo", "")): ch for ch in challenges}

    added: list[str] = []
    updated: list[str] = []
    orphans: list[str] = sorted(set(by_algo) - set(algo_map))

    for algo in sorted(algo_map):
        entry = algo_map[algo]
        spec = entry["spec"]
        if algo not in by_algo:
            issue = _next_issue_id(challenges)
            card = _build_challenge_entry(entry, issue)
            challenges.append(card)
            by_algo[algo] = card
            added.append(algo)
            continue

        card = by_algo[algo]
        cat = str(entry["category"])
        expected_fields: dict[str, Any] = {
            "id": entry["id"],
            "category": cat,
            "priority": spec.get("priority", card.get("priority", "general")),
            "tolerances": dict(spec.get("tolerances", card.get("tolerances", {}))),
            "champion_files": _champion_files_for(spec),
        }
        spec_route = str(spec.get("route", "")).strip()
        if spec_route:
            expected_fields["route"] = spec_route

        changed = False
        for key, val in expected_fields.items():
            if card.get(key) != val:
                card[key] = val
                changed = True
        if changed:
            updated.append(algo)

    bad_routes = [
        f"{ch.get('algo', ch.get('id'))} -> {ch.get('route')}"
        for ch in challenges
        if str(ch.get("route", "")).strip() and str(ch.get("route", "")).strip() not in algo_map
    ]

    ok = not added and not updated and not orphans and not bad_routes
    if not check_only and (added or updated):
        bench._atomic_write_text(challenges_path, json.dumps(challenges, indent=2) + "\n")

    return {
        "ok": ok,
        "total": len(algo_map),
        "added": added,
        "updated": updated,
        "orphans": orphans,
        "bad_routes": bad_routes,
    }


def _normalize_owner(owner: str | None, contributor: str) -> str:
    raw = (owner if owner is not None else contributor).strip()
    if raw in ("", "@engine-champion", "@Olyno", "Olyno"):
        return "Olyno"
    return raw.lstrip("@") or "Olyno"


def record_benchmark_result(
    result: dict[str, Any],
    arena_root: Path = ARENA_ROOT,
    *,
    contributor: str = "@Olyno",
    owner: str = "Olyno",
    model: str | None = None,
    origin: str = "internal",
    pr_number: int = 0,
    pr_url: str = "",
    date_str: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Record a verified benchmark result into src/data/{challenges,submissions,history}.json."""
    if not result.get("passed"):
        return {"recorded": False, "reason": f"benchmark did not pass: {result.get('reason', 'failed')}"}

    backend = str(result.get("backend", "cpu")).lower()
    if backend in ("cuda_sm121", "cuda"):
        spills = int((result.get("compile") or {}).get("spills_bytes", 0))
        if spills > 0:
            return {"recorded": False, "reason": f"PTX register spill detected ({spills} bytes)"}

    algo = str(result["algo"])
    challenge = str(result.get("challenge") or algo.split("/")[-1])
    category = str(result.get("category") or algo.split("/")[0])
    priority = str(result.get("priority", "general"))
    hardware = str(result.get("hardware") or ("NVIDIA GB10 (SM121)" if backend == "cuda_sm121" else backend))
    latency_us = round(float(result["projected_latency_us"]), 2)
    throughput = str(result.get("throughput", "0 GB/s"))
    today = date_str or dt.date.today().isoformat()
    resolved_owner = _normalize_owner(owner, contributor)
    resolved_model = (model or "").strip()

    challenges_path = arena_root / "src" / "data" / "challenges.json"
    submissions_path = arena_root / "src" / "data" / "submissions.json"
    history_path = arena_root / "src" / "data" / "history.json"

    challenges: list[dict[str, Any]] = json.loads(challenges_path.read_text(encoding="utf-8"))
    if not any(ch.get("algo") == algo for ch in challenges):
        sync_catalog(arena_root)
        challenges = json.loads(challenges_path.read_text(encoding="utf-8"))

    submissions: list[dict[str, Any]] = json.loads(submissions_path.read_text(encoding="utf-8"))
    history: list[dict[str, Any]] = json.loads(history_path.read_text(encoding="utf-8"))

    existing_same = [
        s for s in submissions if s.get("challenge") == challenge and str(s.get("backend", "")).lower() == backend
    ]
    prev_champ = next((s for s in existing_same if s.get("is_champion")), None)

    is_first = prev_champ is None
    if is_first:
        speedup_x = 1.0
        gain_label = "Baseline"
        verdict = "NEW_BACKEND_TARGET"
    else:
        prev_lat = float(prev_champ.get("latency_us", 0.0))
        prev_speedup = float(prev_champ.get("speedup_x", 1.0))
        if not force and prev_lat > 0 and latency_us >= prev_lat:
            delta_pct = ((latency_us / prev_lat) - 1.0) * 100.0
            return {
                "recorded": False,
                "reason": (
                    f"not faster than active champion ({latency_us:.2f} us vs {prev_lat:.2f} us, "
                    f"+{delta_pct:.1f}% slower); pass --force to replace"
                ),
            }
        rel_gain = (prev_lat / max(latency_us, 1e-9)) if prev_lat > 0 else float(result.get("speedup_x", 1.0))
        speedup_x = round(max(prev_speedup * rel_gain, 1.0 if force else 1.001), 2)
        gain_label = "Baseline" if (force and len(existing_same) == 1 and speedup_x <= 1.0) else bench.format_positive_gain(rel_gain)
        verdict = "NEW_CHAMPION"

    for s in existing_same:
        s["is_champion"] = False
        s["badges"] = [b for b in s.get("badges", []) if b != "CHAMPION"]

    champ_fname = bench.BACKEND_CHAMPION_FILE.get(backend, "champion.c")
    rel_kernel_file = f"algorithms/{algo}/backends/{backend}/{champ_fname}"
    sub_path_raw = str(result.get("submission", ""))
    if sub_path_raw:
        sub_p = Path(sub_path_raw)
        try:
            rel_kernel_file = sub_p.resolve().relative_to(arena_root.resolve()).as_posix()
        except ValueError:
            rel_kernel_file = sub_path_raw if not sub_p.is_absolute() else rel_kernel_file

    badges = ["CHAMPION"]
    if is_first:
        badges.append("FIRST-ON-ARCH")
    if priority == "sm121_priority" and backend == "cuda_sm121":
        badges.append("SM121-PRIORITY")

    sub_id = f"sub-{len(submissions) + 1:03d}"
    sub_entry: dict[str, Any] = {
        "id": sub_id,
        "algo": algo,
        "challenge": challenge,
        "category": category,
        "priority": priority,
        "backend": backend,
        "hardware": hardware,
        "kernel_file": rel_kernel_file,
        "contributor": contributor,
        "owner": resolved_owner,
        "pr_number": pr_number,
        "pr_url": pr_url or "https://github.com/Olyno/kernel-arena",
        "origin": origin,
        "latency_us": latency_us,
        "throughput": throughput,
        "speedup_x": speedup_x,
        "gain_label": gain_label,
        "max_abs_err": float(result.get("max_abs_err") or 0.0),
        "rel_l2": float(result.get("rel_l2") or 0.0),
        "is_champion": True,
        "badges": badges,
        "date": today,
        "notes": (
            f"Live {backend} verification baseline (0 PTX spills)"
            if is_first and backend in ("cuda_sm121", "cuda")
            else f"Verified {result.get('exec_mode', backend)} run"
        ),
    }
    if resolved_model:
        sub_entry["model"] = resolved_model
    submissions.append(sub_entry)

    hist_entry: dict[str, Any] = {
        "date": today,
        "label": f"{hardware} {algo} ({verdict.replace('_', ' ').title()})",
        "backend": backend,
        "category": category,
        "priority": priority,
        "algo": algo,
        "challenge": challenge,
        "speedup_x": speedup_x,
        "gain_label": gain_label,
        "contributor": contributor,
        "owner": resolved_owner,
        "pr_number": pr_number,
        "origin": origin,
    }
    if resolved_model:
        hist_entry["model"] = resolved_model
    history.append(hist_entry)

    for ch in challenges:
        if ch.get("algo") == algo:
            ch.setdefault("baselines", {})[backend] = {
                "hardware": hardware,
                "latency_us": latency_us,
                "throughput": throughput,
                "champion_file": rel_kernel_file,
            }
            break

    bench._atomic_write_text(challenges_path, json.dumps(challenges, indent=2) + "\n")
    bench._atomic_write_text(submissions_path, json.dumps(submissions, indent=2) + "\n")
    bench._atomic_write_text(history_path, json.dumps(history, indent=2) + "\n")

    return {
        "recorded": True,
        "id": sub_id,
        "verdict": verdict,
        "latency_us": latency_us,
        "throughput": throughput,
        "speedup_x": speedup_x,
        "gain_label": gain_label,
    }


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    sep = "  "
    lines = [
        sep.join(h.ljust(widths[i]) for i, h in enumerate(headers)),
        sep.join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in rows:
        lines.append(sep.join(row[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def _format_bench_summary(result: dict[str, Any]) -> str:
    compile_info = result.get("compile") or {}
    parity = result.get("dispatch_parity") or {}
    lines = [
        f"Algo:       {result.get('algo')} ({result.get('backend')} / {result.get('hardware')})",
        f"Verdict:    {result.get('verdict')} ({'PASS' if result.get('passed') else 'FAIL'})",
        f"Latency:    {result.get('projected_latency_us')} us",
        f"Throughput: {result.get('throughput')} (logical bytes: {result.get('logical_bytes_moved')})",
        f"Speedup:    {result.get('speedup_x')}x ({result.get('gain_label')})",
        f"Error:      max_abs={result.get('max_abs_err')}  rel_l2={result.get('rel_l2')}",
    ]
    if "spills_bytes" in compile_info:
        lines.append(f"PTX spills: {compile_info.get('spills_bytes')} bytes")
    if parity:
        lines.append(f"Parity:     {parity.get('status')}")
    if not result.get("passed"):
        lines.append(f"Reason:     {result.get('reason')}")
    return "\n".join(lines)


def build_comparison_report(
    targets: list[str],
    *,
    backend: str = "cuda_sm121",
    arena_root: Path = ARENA_ROOT,
) -> dict[str, Any]:
    """Build a structured comparison across a route group or multiple algorithms."""
    challenges = json.loads((arena_root / "src" / "data" / "challenges.json").read_text(encoding="utf-8"))
    submissions = json.loads((arena_root / "src" / "data" / "submissions.json").read_text(encoding="utf-8"))
    by_algo = {str(ch["algo"]): ch for ch in challenges}
    by_id = {str(ch["id"]): ch for ch in challenges}

    def resolve_ch(token: str) -> dict[str, Any]:
        if token in by_algo:
            return by_algo[token]
        if token in by_id:
            return by_id[token]
        cat, aid, _d, _sp = bench.resolve_algorithm(token, arena_root=arena_root)
        return by_algo[f"{cat}/{aid}"]

    selected: list[dict[str, Any]] = []
    title = ""
    if len(targets) == 1:
        anchor = resolve_ch(targets[0])
        route = str(anchor.get("route") or anchor["algo"])
        title = f"Route comparison: {route}"
        route_primary = by_algo.get(route, anchor)
        variants = [ch for ch in challenges if str(ch.get("route") or ch["algo"]) == route]
        selected = [route_primary] + [ch for ch in variants if ch["algo"] != route_primary["algo"]]
    else:
        title = f"Algorithm comparison ({len(targets)} targets)"
        seen: set[str] = set()
        for t in targets:
            ch = resolve_ch(t)
            if ch["algo"] not in seen:
                selected.append(ch)
                seen.add(ch["algo"])

    norm_backend = backend.lower()
    rows: list[dict[str, Any]] = []
    for ch in selected:
        matches = [
            s
            for s in submissions
            if s.get("challenge") == ch["id"]
            and s.get("is_champion")
            and (norm_backend == "all" or str(s.get("backend", "")).lower() == norm_backend)
        ]
        spec = bench.resolve_algorithm(ch["algo"], arena_root=arena_root)[3]
        lbytes = bench.logical_bytes_moved(spec)
        if not matches:
            rows.append({
                "algo": ch["algo"],
                "backend": norm_backend,
                "latency_us": None,
                "throughput": "pending",
                "logical_bytes": lbytes,
                "speedup_vs_primary": None,
                "date": "-",
            })
            continue
        for s in matches:
            rows.append({
                "algo": ch["algo"],
                "backend": s["backend"],
                "latency_us": float(s["latency_us"]),
                "throughput": str(s["throughput"]),
                "logical_bytes": lbytes,
                "speedup_vs_primary": None,
                "date": str(s.get("date", "-")),
            })

    primary_lat: dict[str, float] = {}
    for row in rows:
        if row["algo"] == selected[0]["algo"] and row["latency_us"]:
            primary_lat[row["backend"]] = row["latency_us"]
    for row in rows:
        base = primary_lat.get(row["backend"])
        if base and row["latency_us"]:
            row["speedup_vs_primary"] = round(base / row["latency_us"], 2)

    return {"title": title, "rows": rows}


def _print_comparison(report: dict[str, Any]) -> None:
    print(report["title"])
    table_rows = [
        [
            r["algo"],
            r["backend"],
            f"{r['latency_us']:.2f} us" if r["latency_us"] is not None else "pending",
            r["throughput"],
            f"{r['speedup_vs_primary']:.2f}x" if r["speedup_vs_primary"] is not None else "-",
            str(r["logical_bytes"]),
            r["date"],
        ]
        for r in report["rows"]
    ]
    print(
        _format_table(
            ["Algorithm", "Backend", "Latency", "Throughput", "vs Primary", "Logical B", "Date"],
            table_rows,
        )
    )


def _cmd_add(args: argparse.Namespace) -> int:
    import new_algorithm

    algo_dir = new_algorithm.scaffold_algorithm(
        category=args.category,
        algo_id=args.algo_id,
        title=args.title,
        priority=args.priority,
        summary=args.summary,
        metric_unit=args.metric_unit,
        backends=args.backends,
        engine_sources=args.engine_sources,
        arena_root=ARENA_ROOT,
        route=args.route,
        register=not args.no_register,
    )
    rel_algo = f"{new_algorithm._validate_ident(args.category, 'category')}/{new_algorithm._validate_ident(args.algo_id, 'id')}"
    cpu_champ = algo_dir / "backends" / "cpu" / "champion.c"
    res = bench.run_benchmark(
        algo_id=rel_algo,
        submission_path=cpu_champ,
        backend="cpu",
        arena_root=ARENA_ROOT,
        warmup=1,
        iters=3,
    )
    print(f"Created {rel_algo} at {algo_dir}")
    print(f"CPU oracle check: {'PASS' if res.get('passed') else 'FAIL'} ({res.get('reason')})")
    print("Next steps:")
    print(f"  python3 scripts/arena.py bench {rel_algo} --backend cuda_sm121 --record")
    print(f"  python3 scripts/arena.py compare {rel_algo}")
    return 0 if res.get("passed") else 1


def _cmd_sync(args: argparse.Namespace) -> int:
    report = sync_catalog(ARENA_ROOT, check_only=args.check)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    category, algo_id, algo_dir, _spec = bench.resolve_algorithm(args.algo, arena_root=ARENA_ROOT)
    full_algo = f"{category}/{algo_id}"
    norm_backend = bench.normalize_backend(args.backend)
    champ_fname = bench.BACKEND_CHAMPION_FILE.get(norm_backend, "champion.c")
    submission = Path(args.submission) if args.submission else (algo_dir / "backends" / norm_backend / champ_fname)
    if not submission.is_absolute():
        rel_sub = submission
    else:
        try:
            rel_sub = submission.resolve().relative_to(ARENA_ROOT.resolve())
        except ValueError:
            rel_sub = submission

    if args.remote:
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "bench.py"),
            "--algo",
            full_algo,
            "--submission",
            str(rel_sub),
            "--backend",
            norm_backend,
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
            "--remote",
            args.remote,
        ]
        if args.hardware:
            cmd.extend(["--hardware", args.hardware])
        if args.remote_dir:
            cmd.extend(["--remote-dir", args.remote_dir])
        if args.full_sync:
            cmd.append("--full-sync")
        proc = subprocess.run(cmd, cwd=str(ARENA_ROOT), capture_output=True, text=True, check=False)
        if not proc.stdout.strip():
            sys.stderr.write(proc.stderr or "Remote benchmark produced no JSON output\n")
            return proc.returncode or 1
        result = json.loads(proc.stdout)
    else:
        result = bench.run_benchmark(
            algo_id=full_algo,
            submission_path=submission,
            backend=norm_backend,
            hardware=args.hardware,
            arena_root=ARENA_ROOT,
            warmup=args.warmup,
            iters=args.iters,
        )

    rec: dict[str, Any] | None = None
    if args.record:
        rec = record_benchmark_result(
            result,
            arena_root=ARENA_ROOT,
            contributor=args.contributor,
            owner=args.owner,
            model=args.model,
            force=args.force,
        )

    if args.json:
        out = dict(result)
        if rec is not None:
            out["record"] = rec
        print(json.dumps(out, indent=2))
    else:
        print(_format_bench_summary(result))
        if rec is not None:
            print(f"Record:     {'RECORDED ' + rec['id'] + ' (' + rec['verdict'] + ')' if rec.get('recorded') else 'SKIPPED — ' + rec.get('reason', '')}")
        if rec and rec.get("recorded"):
            print()
            _print_comparison(build_comparison_report([full_algo], backend=norm_backend, arena_root=ARENA_ROOT))

    if args.strict and not result.get("passed"):
        return 1
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    if args.submission:
        if len(args.targets) != 1:
            raise SystemExit("--submission requires exactly one algorithm target")
        category, algo_id, _d, _sp = bench.resolve_algorithm(args.targets[0], arena_root=ARENA_ROOT)
        full_algo = f"{category}/{algo_id}"
        res = bench.run_benchmark(
            algo_id=full_algo,
            submission_path=Path(args.submission),
            backend=args.backend if args.backend != "all" else "cuda_sm121",
            arena_root=ARENA_ROOT,
        )
        print(_format_bench_summary(res))
        return 0 if res.get("passed") else 1
    report = build_comparison_report(args.targets, backend=args.backend, arena_root=ARENA_ROOT)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_comparison(report)
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    sync_rep = bench.run_sync_check(ARENA_ROOT, ARENA_ROOT.parent)
    cat_rep = sync_catalog(ARENA_ROOT, check_only=True)
    submissions = json.loads((ARENA_ROOT / "src" / "data" / "submissions.json").read_text(encoding="utf-8"))
    algos = bench.discover_algorithms(ARENA_ROOT)
    live_sm121 = {
        s.get("algo") or f"{s.get('category', '')}/{s.get('challenge', '')}"
        for s in submissions
        if s.get("is_champion") and str(s.get("backend", "")).lower() == "cuda_sm121"
    }
    missing_sm121 = [
        e["algo"]
        for e in algos
        if "cuda_sm121" in e["spec"].get("target_backends", []) and e["algo"] not in live_sm121
    ]

    print(f"Algorithms discovered: {len(algos)}")
    print(f"Sync check:            {'OK' if sync_rep['ok'] else 'FAIL'}")
    for err in sync_rep["errors"]:
        print(f"  - {err}")
    print(f"Catalog check:         {'OK' if cat_rep['ok'] else 'DRIFT'}")
    if not cat_rep["ok"]:
        print("  Fix: python3 scripts/arena.py sync")
    sm121_total = sum(1 for e in algos if "cuda_sm121" in e["spec"].get("target_backends", []))
    print(f"SM121 live baselines:  {sm121_total - len(missing_sm121)}/{sm121_total}")
    for algo in missing_sm121:
        print(f"  Missing: python3 scripts/arena.py bench {algo} --backend cuda_sm121 --record")
    return 0 if (sync_rep["ok"] and cat_rep["ok"] and not missing_sm121) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified Kernel Arena CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="Scaffold, register, and CPU-verify a new algorithm")
    p_add.add_argument("--category", required=True)
    p_add.add_argument("--id", required=True, dest="algo_id")
    p_add.add_argument("--title", required=True)
    p_add.add_argument("--route", default=None, help="Optional canonical route (<category>/<primary_id>)")
    p_add.add_argument("--priority", default="general", choices=["sm121_priority", "general"])
    p_add.add_argument("--summary", default="")
    p_add.add_argument("--metric-unit", default="GB/s")
    p_add.add_argument("--backends", nargs="+", default=["cuda_sm121"])
    p_add.add_argument("--engine-sources", nargs="*", default=[])
    p_add.add_argument("--no-register", action="store_true")
    p_add.set_defaults(func=_cmd_add)

    p_sync = sub.add_parser("sync", help="Sync src/data/challenges.json from algorithms/*/*/spec.json")
    p_sync.add_argument("--check", action="store_true")
    p_sync.set_defaults(func=_cmd_sync)

    p_bench = sub.add_parser("bench", help="Benchmark an algorithm (champion by default) and optionally record")
    p_bench.add_argument("algo")
    p_bench.add_argument("--backend", default="cuda_sm121")
    p_bench.add_argument("--submission", default=None)
    p_bench.add_argument("--remote", default=None)
    p_bench.add_argument("--remote-dir", default=None)
    p_bench.add_argument("--full-sync", action="store_true")
    p_bench.add_argument("--hardware", default=None)
    p_bench.add_argument("--warmup", type=int, default=3)
    p_bench.add_argument("--iters", type=int, default=11)
    p_bench.add_argument("--record", action="store_true")
    p_bench.add_argument("--force", action="store_true")
    p_bench.add_argument("--contributor", default="@Olyno")
    p_bench.add_argument("--owner", default="Olyno")
    p_bench.add_argument("--model", default=None)
    p_bench.add_argument("--json", action="store_true")
    p_bench.add_argument("--strict", action="store_true")
    p_bench.set_defaults(func=_cmd_bench)

    p_cmp = sub.add_parser("compare", help="Compare algorithms on a route or side-by-side")
    p_cmp.add_argument("targets", nargs="+")
    p_cmp.add_argument("--backend", default="cuda_sm121")
    p_cmp.add_argument("--submission", default=None)
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare)

    p_doc = sub.add_parser("doctor", help="Check layout, catalog sync, and live SM121 baseline coverage")
    p_doc.set_defaults(func=_cmd_doctor)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
