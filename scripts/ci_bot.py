#!/usr/bin/env python3
"""Kernel Arena CI Bot: formats GitHub PR benchmark reports and updates leaderboard JSON."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

VERDICT_BADGES = {
    "NEW_CHAMPION": "PASS — NEW CHAMPION",
    "NEW_BACKEND_TARGET": "PASS — NEW BACKEND TARGET",
    "VERIFIED": "PASS — VERIFIED",
    "REJECTED": "REJECTED — VERIFICATION FAILED",
}

PRIORITY_LABELS = {
    "sm121_priority": "SM121 PRIORITY",
    "general": "GENERAL",
}


def _normalize_owner(owner: str | None, contributor: str) -> str:
    raw = (owner if owner is not None else contributor).strip()
    if raw in ("", "@engine-champion", "@Olyno", "Olyno"):
        return "Olyno"
    return raw.lstrip("@") or "Olyno"


def format_pr_comment(
    results: list[dict[str, Any]],
    pr_number: int | None = None,
    contributor: str = "@contributor",
    owner: str | None = None,
    model: str | None = None,
) -> str:
    lines: list[str] = []
    pr_tag = f" (PR #{pr_number})" if pr_number else ""
    resolved_owner = _normalize_owner(owner, contributor)
    resolved_model = (model or "").strip()
    meta_parts = [f"Submitted by **{contributor}**", f"Owner: **@{resolved_owner}**"]
    if resolved_model:
        meta_parts.append(f"Model: **{resolved_model}**")
    lines.append(f"## Kernel Arena Verification Report{pr_tag}")
    lines.append("")
    lines.append(" · ".join(meta_parts))
    lines.append("")
    lines.append(
        "| Algorithm | Category | Tier | Backend | Hardware | Verdict | Projected Latency | Throughput | Gain vs Champion | Max Abs Err | Rel L2 |"
    )
    lines.append(
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: |"
    )

    any_failed = False
    for r in results:
        passed = bool(r.get("passed"))
        if not passed:
            any_failed = True
        verdict = str(r.get("verdict", "REJECTED" if not passed else "VERIFIED"))
        badge = VERDICT_BADGES.get(verdict, verdict)
        algo_label = r.get("algo") or r.get("challenge")
        category = r.get("category", "general")
        priority = PRIORITY_LABELS.get(str(r.get("priority", "general")), "GENERAL")
        err_abs = r.get("max_abs_err")
        err_l2 = r.get("rel_l2")
        err_abs_str = f"`{err_abs:.2e}`" if isinstance(err_abs, (int, float)) else "`N/A`"
        err_l2_str = f"`{err_l2:.2e}`" if isinstance(err_l2, (int, float)) else "`N/A`"
        speedup_x = float(r.get("speedup_vs_champion_x", r.get("speedup_x", 0.0)))
        gain_text = r.get("champion_gain_label", r.get("gain_label", "N/A"))
        gain_str = f"**{gain_text}** (`{speedup_x:.2f}x`)" if passed else "N/A"
        lat_str = f"`{r.get('projected_latency_us', 0.0)} us`" if passed else "`--`"
        tp_str = f"`{r.get('throughput', '--')}`" if passed else "`--`"

        lines.append(
            f"| `{algo_label}` | `{category}` | `{priority}` | `{r.get('backend')}` | `{r.get('hardware')}` | {badge} | "
            f"{lat_str} | {tp_str} | {gain_str} | {err_abs_str} | {err_l2_str} |"
        )

    lines.append("")
    if any_failed:
        lines.append("> **Action Required:** One or more submissions failed correctness or finiteness checks:")
        for r in results:
            if not r.get("passed"):
                algo_label = r.get("algo") or r.get("challenge")
                lines.append(f"> - `{algo_label}` ({r.get('backend')}): {r.get('reason')}")
    else:
        lines.append(
            "> All kernel-language submissions passed geometry-generic reference tolerances. Positive speedups are measured head-to-head against the current backend champion."
        )
    lines.append("")
    return "\n".join(lines)


def apply_leaderboard_update(
    results: list[dict[str, Any]],
    submissions_path: Path,
    history_path: Path,
    contributor: str = "@contributor",
    pr_number: int = 0,
    pr_url: str = "",
    date_str: str | None = None,
    owner: str | None = None,
    model: str | None = None,
) -> dict[str, int]:
    submissions: list[dict[str, Any]] = json.loads(submissions_path.read_text(encoding="utf-8"))
    history: list[dict[str, Any]] = json.loads(history_path.read_text(encoding="utf-8"))
    today = date_str or dt.date.today().isoformat()
    resolved_owner = _normalize_owner(owner, contributor)
    resolved_model = (model or "").strip()

    added_submissions = 0
    added_history = 0

    for r in results:
        if not r.get("passed"):
            continue
        verdict = r.get("verdict")
        if verdict not in ("NEW_CHAMPION", "NEW_BACKEND_TARGET"):
            continue

        challenge = str(r.get("challenge") or str(r.get("algo", "")).split("/")[-1])
        category = str(r.get("category", "general"))
        priority = str(r.get("priority", "general"))
        algo = str(r.get("algo") or f"{category}/{challenge}")
        backend = str(r["backend"]).lower()
        hardware = str(r["hardware"])

        # Demote prior champion on the same (challenge, backend)
        for existing in submissions:
            if existing.get("challenge") == challenge and existing.get("backend", "").lower() == backend:
                existing["is_champion"] = False
                badges = [b for b in existing.get("badges", []) if b != "CHAMPION"]
                existing["badges"] = badges

        new_id = f"sub-{len(submissions) + 1:03d}"
        badges = ["CHAMPION"]
        if verdict == "NEW_BACKEND_TARGET":
            badges.append("FIRST-ON-ARCH")
        if priority == "sm121_priority" and backend == "cuda_sm121":
            badges.append("SM121-PRIORITY")

        entry = {
            "id": new_id,
            "algo": algo,
            "challenge": challenge,
            "category": category,
            "priority": priority,
            "backend": backend,
            "hardware": hardware,
            "contributor": contributor,
            "owner": resolved_owner,
            "pr_number": pr_number,
            "pr_url": pr_url
            or (
                f"https://github.com/Olyno/kernel-arena/pull/{pr_number}"
                if pr_number > 0
                else "https://github.com/Olyno/kernel-arena"
            ),
            "latency_us": float(r["projected_latency_us"]),
            "throughput": str(r["throughput"]),
            "speedup_x": float(r["speedup_x"]),
            "gain_label": str(r["gain_label"]),
            "max_abs_err": float(r["max_abs_err"]),
            "rel_l2": float(r["rel_l2"]),
            "is_champion": True,
            "badges": badges,
            "date": today,
            "notes": f"Automated CI verification ({r.get('exec_mode', 'runner')})",
        }
        if resolved_model:
            entry["model"] = resolved_model
        submissions.append(entry)
        added_submissions += 1

        hist_entry: dict[str, Any] = {
            "date": today,
            "label": f"{hardware} {algo} ({verdict.replace('_', ' ').title()})",
            "backend": backend,
            "category": category,
            "priority": priority,
            "algo": algo,
            "challenge": challenge,
            "speedup_x": float(r["speedup_x"]),
            "gain_label": str(r["gain_label"]),
            "contributor": contributor,
            "owner": resolved_owner,
            "pr_number": pr_number,
        }
        if resolved_model:
            hist_entry["model"] = resolved_model
        history.append(hist_entry)
        added_history += 1

    if added_submissions > 0:
        submissions_path.write_text(json.dumps(submissions, indent=2) + "\n", encoding="utf-8")
    if added_history > 0:
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    return {"added_submissions": added_submissions, "added_history": added_history}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kernel Arena PR comment & leaderboard updater")
    parser.add_argument("--bench-json", required=True, type=Path, help="JSON file from scripts/bench.py")
    parser.add_argument("--submissions", default=Path("src/data/submissions.json"), type=Path)
    parser.add_argument("--history", default=Path("src/data/history.json"), type=Path)
    parser.add_argument("--comment-out", default=Path("pr_comment.md"), type=Path)
    parser.add_argument("--contributor", default="@contributor")
    parser.add_argument("--owner", default=None, help="GitHub owner handle (defaults to contributor)")
    parser.add_argument("--model", default=None, help="Optional AI model name used for the submission")
    parser.add_argument("--pr-number", type=int, default=0)
    parser.add_argument("--pr-url", default="")
    parser.add_argument("--update-leaderboard", action="store_true")
    args = parser.parse_args(argv)

    raw = json.loads(args.bench_json.read_text(encoding="utf-8"))
    results = raw if isinstance(raw, list) else [raw]

    md = format_pr_comment(
        results,
        pr_number=args.pr_number or None,
        contributor=args.contributor,
        owner=args.owner,
        model=args.model,
    )
    args.comment_out.parent.mkdir(parents=True, exist_ok=True)
    args.comment_out.write_text(md, encoding="utf-8")

    if args.update_leaderboard:
        summary = apply_leaderboard_update(
            results=results,
            submissions_path=args.submissions,
            history_path=args.history,
            contributor=args.contributor,
            pr_number=args.pr_number,
            pr_url=args.pr_url,
            owner=args.owner,
            model=args.model,
        )
        print(json.dumps({"comment_path": str(args.comment_out), **summary}, indent=2))
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
