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
    "NEW_CHAMPION": "PASS - NEW CHAMPION",
    "NEW_BACKEND_TARGET": "PASS - NEW BACKEND TARGET",
    "VERIFIED": "PASS - VERIFIED",
    "REJECTED": "REJECTED - VERIFICATION FAILED",
}

PRIORITY_LABELS = {
    "sm121_priority": "SM121 PRIORITY",
    "general": "GENERAL",
}


def _normalize_owner(owner: str | None, contributor: str) -> str:
    raw = (owner if owner is not None else contributor).strip()
    if raw in ("", "@arena-champion", "@Olyno", "Olyno"):
        return "Olyno"
    return raw.lstrip("@") or "Olyno"


# ---------------------------------------------------------------------------
# Lossless Pareto frontier
#
# The frontier lists *verified* submissions that are nondominated on their
# measured cost axes (latency, peak memory, available energy per op). Two
# submissions may only be compared when they ran the identical algorithm under
# the identical workload parity: same data contract, same geometry, same
# hardware, same explicitly-recorded correctness tier and the same set of
# measured axes. Rules enforced here, and nowhere else:
#
# * A missing measurement stays missing. It is never inferred as a zero cost,
#   and entries measured on different axis sets never dominate each other.
# * Energy axis labels carry their counter scope (device vs system); joules
#   from different counters are different measurements and are not comparable.
# * Only an explicitly recorded lossless correctness tier certifies a result
#   as lossless. Entries with no tier, a failed/skipped run or an approximate
#   tier are excluded and listed in the audit trail; nothing is certified
#   retroactively, whatever its measured error looks like.
# * The frontier annotates, it never re-ranks the arena: the ordinary
#   latency champion (is_champion) is untouched in submissions.json.
# ---------------------------------------------------------------------------

PARETO_SCHEMA = "arena-pareto-v1"

# Correctness tiers that explicitly certify a lossless result. Anything else
# (absent, "approximate", "bounded", ...) never enters the frontier.
LOSSLESS_CORRECTNESS_TIERS = frozenset({"lossless", "exact", "bitwise"})

# Cost axes, all minimized. Latency is mandatory; the rest are optional
# measured axes that must be recorded, never inferred.
PARETO_AXES = ("latency_us", "peak_memory_bytes", "energy_joules_per_op", "energy_joules_total")

# Optional bench-report fields carried onto the submission entry verbatim when
# measured; absence of a measurement means absence of the key.
OPTIONAL_METRIC_FIELDS = (
    "peak_memory_bytes",
    "energy_joules_per_op",
    "energy_joules_total",
    "energy_scope",
    "correctness_tier",
    "data_contract",
    "geometry",
    "bench_shape",
)


def _positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _certification_rejection(entry: Any) -> str | None:
    """Return why an entry may not join the lossless frontier; None = certified."""
    if not isinstance(entry, dict):
        return "not a submission record"
    if not isinstance(entry.get("id"), str) or not entry["id"].strip():
        return "no submission id"
    if entry.get("passed") is False:
        return "failed or skipped result is never certified"
    tier = entry.get("correctness_tier")
    if tier is None:
        return "no explicit correctness tier recorded (no retroactive certification)"
    if str(tier).strip().lower() not in LOSSLESS_CORRECTNESS_TIERS:
        return f"correctness tier {tier!r} is not a lossless tier"
    if not _positive_number(entry.get("latency_us")):
        return "latency axis was not measured as a positive number"
    for axis in PARETO_AXES[1:]:
        if axis in entry and entry[axis] is not None and not _positive_number(entry[axis]):
            return f"{axis} recorded as a non-positive or non-numeric value"
    workload = entry.get("geometry") if entry.get("geometry") is not None else entry.get("bench_shape")
    if workload is None:
        return "workload geometry not recorded (parity cannot be established)"
    if entry.get("data_contract") is None:
        return "data contract not recorded (parity cannot be established)"
    return None


def _measured_axes(entry: dict[str, Any]) -> tuple[str, ...]:
    """Axis signature of a certified entry; scope-qualified so counter scopes never mix."""
    axes = ["latency_us"]
    if _positive_number(entry.get("peak_memory_bytes")):
        axes.append("peak_memory_bytes")
    for axis in ("energy_joules_per_op", "energy_joules_total"):
        if _positive_number(entry.get(axis)):
            scope = str(entry.get("energy_scope") or "unspecified")
            axes.append(f"{axis}[{scope}]")
    return tuple(axes)


def _parity_key(entry: dict[str, Any], axes: tuple[str, ...]) -> tuple[str, ...]:
    workload = entry.get("geometry") if entry.get("geometry") is not None else entry.get("bench_shape")
    algo = str(entry.get("algo") or entry.get("challenge") or "")
    return (
        algo,
        str(entry.get("challenge") or ""),
        _canonical(entry.get("data_contract")),
        _canonical(workload),
        str(entry.get("hardware") or ""),
        str(entry.get("correctness_tier") or "").strip().lower(),
        "|".join(axes),
    )


def _dominates(a: dict[str, Any], b: dict[str, Any], axes: tuple[str, ...]) -> bool:
    """Strict Pareto domination over shared axes: never worse, strictly better on one."""
    at_least_once_better = False
    for axis in axes:
        va, vb = float(a[axis]), float(b[axis])
        if va > vb:
            return False
        if va < vb:
            at_least_once_better = True
    return at_least_once_better


def compute_pareto_report(submissions: list[dict[str, Any]]) -> dict[str, Any]:
    """Nondominated lossless-verified results grouped by full workload parity.

    Pure function: submissions are only read, never mutated. Output keeps raw
    measured values and provenance for every frontier member.
    """
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    excluded: list[dict[str, str]] = []
    for entry in submissions:
        reason = _certification_rejection(entry)
        if reason is not None:
            entry_id = entry.get("id") if isinstance(entry, dict) else None
            excluded.append({"id": str(entry_id or "<no-id>"), "reason": reason})
            continue
        axes = _measured_axes(entry)
        groups.setdefault(_parity_key(entry, axes), []).append(entry)

    out_groups: list[dict[str, Any]] = []
    dominated_total = 0
    for key in sorted(groups):
        members_in_group = groups[key]
        axes = tuple(key[6].split("|"))
        # Axis labels carry the energy counter scope; entries store values under the
        # bare field name, so domination compares through the stripped field list.
        fields = tuple(ax.split("[", 1)[0] for ax in axes)
        frontier: list[dict[str, Any]] = []
        dominated_ids: list[str] = []
        for candidate in members_in_group:
            if any(
                other is not candidate and _dominates(other, candidate, fields)
                for other in members_in_group
            ):
                dominated_ids.append(str(candidate["id"]))
            else:
                frontier.append(candidate)
        dominated_ids.sort()
        dominated_total += len(dominated_ids)
        frontier.sort(key=lambda e: (float(e["latency_us"]), str(e["id"])))
        best_latency = min(float(e["latency_us"]) for e in frontier)
        members_out = []
        for entry in frontier:
            member: dict[str, Any] = {
                k: entry[k]
                for k in (
                    "id", "algo", "challenge", "backend", "hardware", "contributor",
                    "owner", "model", "date", "pr_url", "is_champion",
                )
                if entry.get(k) is not None
            }
            for axis in PARETO_AXES:
                if _positive_number(entry.get(axis)):
                    member[axis] = entry[axis]
            if entry.get("energy_scope") is not None and any("energy" in ax for ax in axes):
                member["energy_scope"] = entry["energy_scope"]
            member["correctness_tier"] = entry["correctness_tier"]
            member["is_latency_best"] = float(entry["latency_us"]) == best_latency
            members_out.append(member)
        first = members_in_group[0]
        workload_is_geometry = first.get("geometry") is not None
        out_groups.append(
            {
                "group_id": " | ".join((key[0], key[3], key[4], key[5], key[6])),
                "algo": key[0],
                "challenge": key[1],
                "data_contract": first.get("data_contract"),
                ("geometry" if workload_is_geometry else "bench_shape"): first.get(
                    "geometry" if workload_is_geometry else "bench_shape"
                ),
                "hardware": key[4],
                "correctness_tier": key[5],
                "axes": list(axes),
                "members": members_out,
                "dominated_ids": dominated_ids,
            }
        )
    excluded.sort(key=lambda item: (item["id"], item["reason"]))
    return {
        "schema": PARETO_SCHEMA,
        "groups": out_groups,
        "excluded": excluded,
        "stats": {
            "submissions_scanned": len(submissions),
            "certified": sum(len(g["members"]) + len(g["dominated_ids"]) for g in out_groups),
            "comparable_groups": len(out_groups),
            "frontier_members": sum(len(g["members"]) for g in out_groups),
            "dominated": dominated_total,
            "excluded": len(excluded),
        },
    }


def apply_pareto_update(submissions_path: Path, pareto_path: Path) -> dict[str, Any]:
    submissions: list[dict[str, Any]] = json.loads(submissions_path.read_text(encoding="utf-8"))
    report = compute_pareto_report(submissions)
    pareto_path.parent.mkdir(parents=True, exist_ok=True)
    pareto_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report["stats"]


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
        # Carry measured optional axes and parity evidence verbatim; a measurement
        # that was never taken stays absent -- it is never substituted by 0.
        for key in OPTIONAL_METRIC_FIELDS:
            if r.get(key) is not None:
                entry[key] = r[key]
        energy_report = r.get("energy")
        if (
            "energy_scope" not in entry
            and r.get("energy_joules_per_op") is not None
            and isinstance(energy_report, dict)
            and energy_report.get("scope")
        ):
            entry["energy_scope"] = energy_report["scope"]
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
    parser.add_argument("--bench-json", default=None, type=Path, help="JSON file from scripts/bench.py")
    parser.add_argument("--submissions", default=Path("src/data/submissions.json"), type=Path)
    parser.add_argument("--history", default=Path("src/data/history.json"), type=Path)
    parser.add_argument("--pareto-out", default=Path("src/data/pareto.json"), type=Path,
                        help="Lossless Pareto frontier JSON regenerated from the leaderboard")
    parser.add_argument("--pareto-only", action="store_true",
                        help="Only regenerate the Pareto frontier JSON from submissions.json")
    parser.add_argument("--comment-out", default=Path("pr_comment.md"), type=Path)
    parser.add_argument("--contributor", default="@contributor")
    parser.add_argument("--owner", default=None, help="GitHub owner handle (defaults to contributor)")
    parser.add_argument("--model", default=None, help="Optional AI model name used for the submission")
    parser.add_argument("--pr-number", type=int, default=0)
    parser.add_argument("--pr-url", default="")
    parser.add_argument("--update-leaderboard", action="store_true")
    args = parser.parse_args(argv)

    if args.pareto_only:
        stats = apply_pareto_update(args.submissions, args.pareto_out)
        print(json.dumps({"pareto_path": str(args.pareto_out), "pareto": stats}, indent=2))
        if args.bench_json is None:
            return 0

    if args.bench_json is None:
        parser.error("--bench-json is required unless --pareto-only is passed")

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
        pareto_stats = apply_pareto_update(args.submissions, args.pareto_out)
        print(
            json.dumps(
                {"comment_path": str(args.comment_out), "pareto": pareto_stats, **summary}, indent=2
            )
        )
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
