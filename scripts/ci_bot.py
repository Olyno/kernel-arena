#!/usr/bin/env python3
"""Kernel Arena CI Bot: formats GitHub PR benchmark reports and updates leaderboard JSON."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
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


# ---------------------------------------------------------------------------
# Result lineage and recoverable leaderboard generations
#
# A promotion is accepted only when its reproducibility record can be
# re-derived from the checkout: submission content, geometry, target, executed
# specialization, dtype signature, reference oracle, sample counts and clean
# source revision, all sealed by one evidence digest. Missing, stale, failed,
# duplicated or tampered records never demote the current winner. Leaderboard
# and history are committed through one journaled generation that can be
# recovered after an interrupted write or rolled back explicitly.
# ---------------------------------------------------------------------------

LINEAGE_SCHEMA = "arena-result-lineage-v1"
LEADERBOARD_TXN_FILE = ".leaderboard-txn.json"
LEADERBOARD_TXN_SCHEMA = "arena-leaderboard-txn-v1"
KNOWN_BACKENDS = frozenset({"cuda_sm121", "cuda", "rocm", "metal", "sycl", "cpu"})
PROMOTABLE_VERDICTS = frozenset({"NEW_CHAMPION", "NEW_BACKEND_TARGET"})
VERIFIED_VERDICTS = PROMOTABLE_VERDICTS | {"VERIFIED"}
PARITY_OK_STATUSES = frozenset({"bitwise_equal_to_champion", "self_deterministic"})
LINEAGE_SECTIONS = (
    "submission",
    "geometry",
    "target",
    "specialization",
    "dtype",
    "reference",
    "samples",
    "source_revision",
    "evidence",
)
HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def _is_hex_digest(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX_DIGEST_RE.match(value))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lineage_digest(lineage: dict[str, Any]) -> str:
    body = {key: value for key, value in lineage.items() if key != "evidence_digest"}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def _infer_arena_root(submissions_path: Path) -> Path | None:
    resolved = submissions_path.resolve()
    if resolved.parent.name == "data" and resolved.parent.parent.name == "src":
        return resolved.parent.parent.parent
    return None


def _git(arena_root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "-C", str(arena_root), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_head(arena_root: Path) -> str | None:
    proc = _git(arena_root, "rev-parse", "HEAD")
    if proc is None:
        return None
    head = proc.stdout.strip()
    return head if proc.returncode == 0 and head else None


# Leaderboard/history commits land after the measured revision; they never
# change benchmarked source, so they do not make a recorded revision stale.
LEADERBOARD_REVISION_PREFIXES = ("src/data/",)


def _source_revision_staleness(arena_root: Path, recorded: str, head: str) -> str | None:
    if head == recorded:
        return None
    ancestor = _git(arena_root, "merge-base", "--is-ancestor", recorded, head)
    if ancestor is None:
        return "source checkout revision history is unavailable"
    if ancestor.returncode != 0:
        return (
            f"source revision is stale (recorded {recorded[:12]} is not an ancestor "
            f"of checkout {head[:12]})"
        )
    diff = _git(arena_root, "diff", "--name-only", recorded, head)
    if diff is None or diff.returncode != 0:
        return "source checkout revision history is unavailable"
    changed = [line.strip() for line in diff.stdout.splitlines() if line.strip()]
    outside = [
        path
        for path in changed
        if not any(path.startswith(prefix) for prefix in LEADERBOARD_REVISION_PREFIXES)
    ]
    if outside:
        return (
            f"source revision is stale (checkout changed {outside[0]} since recorded "
            f"revision {recorded[:12]})"
        )
    return None


def _frozen_number(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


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


def seal_result_lineage(result: dict[str, Any]) -> dict[str, Any]:
    """Recompute a result's evidence summary and digest after an edit."""
    lineage = result.get("lineage")
    if not isinstance(lineage, dict):
        return result
    lineage["evidence"] = _lineage_evidence(result)
    lineage["evidence_digest"] = _lineage_digest(lineage)
    result["lineage"] = lineage
    result["evidence_digest"] = lineage["evidence_digest"]
    result["lineage_schema"] = LINEAGE_SCHEMA
    return result


def _validate_evidence(lineage: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    evidence = lineage.get("evidence") if isinstance(lineage.get("evidence"), dict) else {}
    tolerances = (
        lineage.get("reference", {}).get("tolerances")
        if isinstance(lineage.get("reference"), dict)
        else {}
    ) or {}
    if evidence.get("passed") is not True:
        errors.append("verification did not pass")
    verdict = evidence.get("verdict")
    if verdict not in VERIFIED_VERDICTS:
        errors.append(f"verdict {verdict!r} is not a verified result")
    for field in ("algo", "challenge"):
        if not str(evidence.get(field) or "").strip():
            errors.append(f"evidence {field} is missing")
    latency = _frozen_number(evidence.get("latency_us"))
    if latency is None or latency <= 0:
        errors.append("measured latency is missing or non-positive")
    max_abs_err = _frozen_number(evidence.get("max_abs_err"))
    rel_l2 = _frozen_number(evidence.get("rel_l2"))
    if max_abs_err is None or max_abs_err < 0:
        errors.append("max_abs_err is missing or non-finite")
    if rel_l2 is None or rel_l2 < 0:
        errors.append("rel_l2 is missing or non-finite")
    tol_abs = _frozen_number(tolerances.get("max_abs_err"))
    tol_l2 = _frozen_number(tolerances.get("rel_l2"))
    if tol_abs is None or tol_l2 is None:
        errors.append("reference tolerances are missing")
    elif max_abs_err is not None and rel_l2 is not None:
        if max_abs_err > tol_abs + 1e-9 or rel_l2 > tol_l2 + 1e-9:
            errors.append("measured error exceeds the reference tolerances")
    return errors


def _validate_lineage_bindings(
    lineage: dict[str, Any],
    arena_root: Path | None,
    *,
    algo: Any,
    backend: Any,
    exec_mode: Any,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(lineage, dict):
        return ["lineage record is missing"]

    if lineage.get("schema") != LINEAGE_SCHEMA:
        errors.append(f"unsupported lineage schema {lineage.get('schema')!r}")
    for section in LINEAGE_SECTIONS:
        value = lineage.get(section)
        if not isinstance(value, dict) or not value:
            errors.append(f"lineage.{section} is missing")

    recorded_digest = lineage.get("evidence_digest")
    if not _is_hex_digest(recorded_digest):
        errors.append("evidence digest is missing or malformed")
    elif recorded_digest != _lineage_digest(lineage):
        errors.append("evidence digest does not match the record")

    if arena_root is None:
        errors.append("arena root is unavailable for lineage verification")
        return errors

    root = Path(arena_root).resolve()
    submission = lineage.get("submission") if isinstance(lineage.get("submission"), dict) else {}
    submission_sha = submission.get("sha256")
    if not _is_hex_digest(submission_sha):
        errors.append("submission digest is missing or malformed")
    submission_ref = submission.get("path")
    if not isinstance(submission_ref, str) or not submission_ref.strip():
        errors.append("submission path is missing")
    else:
        submission_path = Path(submission_ref)
        if submission_path.is_absolute():
            try:
                submission_path.resolve().relative_to(root)
            except ValueError:
                errors.append("submission path is outside the checkout")
        else:
            submission_path = root / submission_path
        if not submission_path.is_file():
            errors.append(f"submission file is missing: {submission_ref}")
        elif _is_hex_digest(submission_sha) and _sha256_file(submission_path) != submission_sha:
            errors.append("submission content is stale (digest mismatch)")

    target = lineage.get("target") if isinstance(lineage.get("target"), dict) else {}
    lineage_backend = str(target.get("backend") or "").strip().lower()
    if not lineage_backend:
        errors.append("target backend is absent")
    elif lineage_backend not in KNOWN_BACKENDS:
        errors.append(f"unknown target backend {lineage_backend!r}")
    if str(backend or "").strip().lower() != lineage_backend:
        errors.append("target backend does not match the result backend")
    if not str(target.get("hardware") or "").strip():
        errors.append("target hardware is missing")
    lineage_exec = str(target.get("exec_mode") or "").strip()
    if not lineage_exec:
        errors.append("target exec_mode is missing")
    if str(exec_mode or "").strip() != lineage_exec:
        errors.append("target exec_mode does not match the result")

    geometry = lineage.get("geometry") if isinstance(lineage.get("geometry"), dict) else {}
    for key in ("verify", "bench", "executed"):
        if not isinstance(geometry.get(key), dict) or not geometry.get(key):
            errors.append(f"geometry.{key} is missing")

    specialization = (
        lineage.get("specialization") if isinstance(lineage.get("specialization"), dict) else {}
    )
    if str(specialization.get("backend") or "").strip().lower() != lineage_backend:
        errors.append("executed specialization backend mismatch")
    if str(specialization.get("exec_mode") or "").strip() != lineage_exec:
        errors.append("executed specialization mode mismatch")
    if specialization.get("shape") != geometry.get("executed"):
        errors.append("executed specialization shape mismatch")
    if specialization.get("kernel_sha256") != submission_sha:
        errors.append("executed specialization content mismatch")
    if not str(specialization.get("entry") or "").strip():
        errors.append("executed specialization entry is missing")
    parity_status = specialization.get("dispatch_parity_status")
    if parity_status is not None and str(parity_status) not in PARITY_OK_STATUSES:
        errors.append(f"executed specialization parity is not verified ({parity_status})")

    dtype = lineage.get("dtype")
    if not isinstance(dtype, dict) or not dtype:
        errors.append("dtype binding is missing")

    samples = lineage.get("samples") if isinstance(lineage.get("samples"), dict) else {}
    for field in ("warmup", "iters", "runs"):
        value = samples.get(field)
        if not isinstance(value, int) or isinstance(value, bool):
            errors.append(f"samples.{field} is missing or not an integer")
    warmup_n = samples.get("warmup")
    iters_n = samples.get("iters")
    runs_n = samples.get("runs")
    if isinstance(warmup_n, int) and not isinstance(warmup_n, bool) and warmup_n < 0:
        errors.append("samples.warmup is negative")
    if isinstance(iters_n, int) and not isinstance(iters_n, bool) and iters_n < 1:
        errors.append("samples.iters must be at least 1")
    if isinstance(runs_n, int) and not isinstance(runs_n, bool) and runs_n < 1:
        errors.append("samples.runs must be at least 1")
    latencies = samples.get("latency_us")
    if not isinstance(latencies, list) or not latencies:
        errors.append("samples.latency_us is missing")
    else:
        if isinstance(runs_n, int) and not isinstance(runs_n, bool) and len(latencies) != runs_n:
            errors.append("samples.latency_us count does not match samples.runs")
        for value in latencies:
            number = _frozen_number(value)
            if number is None or number <= 0:
                errors.append("samples.latency_us contains a missing or non-positive sample")
                break
        else:
            evidence_latency = _frozen_number(
                (lineage.get("evidence") or {}).get("latency_us")
                if isinstance(lineage.get("evidence"), dict)
                else None
            )
            last_sample = _frozen_number(latencies[-1])
            if (
                evidence_latency is None
                or last_sample is None
                or not math.isclose(evidence_latency, last_sample, rel_tol=1e-9, abs_tol=1e-9)
            ):
                errors.append("evidence latency does not match the recorded samples")

    revision = (
        lineage.get("source_revision") if isinstance(lineage.get("source_revision"), dict) else {}
    )
    commit = revision.get("commit")
    if not isinstance(commit, str) or not COMMIT_RE.match(commit):
        errors.append("source revision commit is missing or malformed")
    else:
        head = _git_head(root)
        if head is None:
            errors.append("source checkout revision is unavailable")
        else:
            stale = _source_revision_staleness(root, commit, head)
            if stale:
                errors.append(stale)
    if revision.get("dirty") is not False:
        errors.append("source tree was not clean when recorded")

    reference = lineage.get("reference") if isinstance(lineage.get("reference"), dict) else {}
    oracle_ref = reference.get("oracle")
    if not isinstance(oracle_ref, str) or not oracle_ref.strip():
        errors.append("reference oracle path is missing")
    else:
        oracle_path = Path(oracle_ref)
        if oracle_path.is_absolute():
            try:
                oracle_path.resolve().relative_to(root)
            except ValueError:
                errors.append("reference oracle is outside the checkout")
        else:
            oracle_path = root / oracle_path
        if not oracle_path.is_file():
            errors.append(f"reference oracle is missing: {oracle_ref}")
        elif not _is_hex_digest(reference.get("oracle_sha256")):
            errors.append("reference oracle digest is missing")
        elif _sha256_file(oracle_path) != reference.get("oracle_sha256"):
            errors.append("reference oracle content is stale (digest mismatch)")
    if not _is_hex_digest(reference.get("output_sha256")):
        errors.append("reference output digest is missing or malformed")
    tolerances = reference.get("tolerances")
    if not isinstance(tolerances, dict) or not tolerances:
        errors.append("reference tolerances are missing")
    verify_us = _frozen_number(reference.get("verify_us"))
    if verify_us is None or verify_us <= 0:
        errors.append("reference verification latency is missing or non-positive")

    algo_key = str(algo or "").strip()
    if not algo_key:
        errors.append("algorithm identifier is missing")
    else:
        spec_path = root / "algorithms" / algo_key / "spec.json"
        if not spec_path.is_file():
            errors.append(f"algorithm spec is missing for {algo_key}")
        else:
            try:
                spec = json.loads(spec_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                errors.append(f"algorithm spec is unreadable: {exc}")
                spec = None
            if isinstance(spec, dict):
                shapes = spec.get("shapes") or {}
                verify_shape = shapes.get("verify") or {}
                bench_shape = shapes.get("bench") or shapes.get("target") or verify_shape
                if geometry.get("verify") != verify_shape:
                    errors.append("geometry.verify does not match the algorithm spec")
                if geometry.get("bench") != bench_shape:
                    errors.append("geometry.bench does not match the algorithm spec")
                declared_backends = [str(b).lower() for b in (spec.get("target_backends") or [])]
                if lineage_backend and lineage_backend not in declared_backends:
                    errors.append(f"backend {lineage_backend!r} is not declared by the algorithm spec")
                if lineage_backend == "cpu":
                    if geometry.get("executed") != verify_shape:
                        errors.append("executed specialization does not match CPU verify geometry")
                else:
                    if geometry.get("executed") != bench_shape:
                        errors.append("executed specialization does not match benchmark geometry")
                abi = spec.get("c_abi") or {}
                spec_dtype = {
                    str(arg["name"]): str(arg["type"])
                    for arg in (abi.get("args") or [])
                    if "name" in arg and "type" in arg
                }
                if lineage.get("dtype") != spec_dtype:
                    errors.append("dtype binding does not match the algorithm spec")
                if specialization.get("entry") != abi.get("symbol"):
                    errors.append("executed specialization entry does not match the algorithm spec")
                if isinstance(tolerances, dict) and tolerances != (spec.get("tolerances") or {}):
                    errors.append("reference tolerances do not match the algorithm spec")
                expected_oracle = f"algorithms/{algo_key}/backends/cpu/champion.c"
                if oracle_ref != expected_oracle:
                    errors.append("reference oracle path does not match the algorithm")
    return errors


def validate_result_lineage(
    result: dict[str, Any],
    *,
    arena_root: Path | None = None,
    require_promotable: bool = False,
) -> list[str]:
    """Return every reason a benchmark result may not be promoted; [] means valid."""
    if not isinstance(result, dict):
        return ["result is not an object"]
    lineage = result.get("lineage")
    if not isinstance(lineage, dict):
        return ["lineage record is missing"]
    errors: list[str] = []
    if result.get("lineage_schema") not in (None, LINEAGE_SCHEMA):
        errors.append(f"result lineage_schema {result.get('lineage_schema')!r} is unsupported")
    recorded = lineage.get("evidence_digest")
    top_digest = result.get("evidence_digest")
    if top_digest is not None and top_digest != recorded:
        errors.append("top-level evidence digest does not match lineage")
    errors.extend(
        _validate_lineage_bindings(
            lineage,
            arena_root,
            algo=result.get("algo") or lineage.get("evidence", {}).get("algo"),
            backend=result.get("backend") or lineage.get("target", {}).get("backend"),
            exec_mode=result.get("exec_mode") or lineage.get("target", {}).get("exec_mode"),
        )
    )
    errors.extend(_validate_evidence(lineage))
    evidence = lineage.get("evidence") if isinstance(lineage.get("evidence"), dict) else {}
    for field, key in (("algo", "algo"), ("challenge", "challenge")):
        if result.get(field) != evidence.get(key):
            errors.append(f"result {field} does not match the evidence summary")
    if bool(result.get("passed")) != bool(evidence.get("passed")):
        errors.append("result passed flag does not match the evidence summary")
    if result.get("verdict") != evidence.get("verdict"):
        errors.append("result verdict does not match the evidence summary")
    for field, key in (
        ("projected_latency_us", "latency_us"),
        ("max_abs_err", "max_abs_err"),
        ("rel_l2", "rel_l2"),
        ("speedup_x", "speedup_x"),
    ):
        actual = _frozen_number(result.get(field))
        expected = _frozen_number(evidence.get(key))
        if actual is None or expected is None or not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
            errors.append(f"result {field} does not match the evidence summary")
    dispatch_parity = result.get("dispatch_parity")
    if isinstance(dispatch_parity, dict) and dispatch_parity.get("status") is not None:
        if str(dispatch_parity["status"]) not in PARITY_OK_STATUSES:
            errors.append(
                f"timed specialization dispatch parity is not verified ({dispatch_parity['status']})"
            )
    if require_promotable and result.get("verdict") not in PROMOTABLE_VERDICTS:
        errors.append(f"verdict {result.get('verdict')!r} is not a promotion")
    return errors


def validate_recorded_lineage(
    entry: dict[str, Any],
    *,
    arena_root: Path | None = None,
    require_promotable: bool = False,
) -> list[str]:
    """Return every reason a stored leaderboard record is not reproducible."""
    if not isinstance(entry, dict):
        return ["leaderboard entry is not an object"]
    lineage = entry.get("lineage")
    if not isinstance(lineage, dict):
        return ["lineage record is missing"]
    errors: list[str] = []
    recorded = lineage.get("evidence_digest")
    top_digest = entry.get("evidence_digest")
    if top_digest is not None and top_digest != recorded:
        errors.append("entry evidence digest does not match lineage")
    target = lineage.get("target") if isinstance(lineage.get("target"), dict) else {}
    errors.extend(
        _validate_lineage_bindings(
            lineage,
            arena_root,
            algo=entry.get("algo") or lineage.get("evidence", {}).get("algo"),
            backend=entry.get("backend") or target.get("backend"),
            exec_mode=entry.get("exec_mode") or target.get("exec_mode"),
        )
    )
    errors.extend(_validate_evidence(lineage))
    evidence = lineage.get("evidence") if isinstance(lineage.get("evidence"), dict) else {}
    for field, key in (("latency_us", "latency_us"), ("max_abs_err", "max_abs_err"), ("rel_l2", "rel_l2")):
        actual = _frozen_number(entry.get(field))
        expected = _frozen_number(evidence.get(key))
        if actual is None or expected is None or not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
            errors.append(f"entry {field} does not match the evidence summary")
    if require_promotable or entry.get("is_champion"):
        if evidence.get("verdict") not in PROMOTABLE_VERDICTS:
            errors.append(f"non-promotable verdict {evidence.get('verdict')!r} is selected as winner")
    return errors


def _duplicate_reason(result: dict[str, Any], submissions: list[dict[str, Any]]) -> str | None:
    lineage = result.get("lineage") if isinstance(result.get("lineage"), dict) else {}
    digest = lineage.get("evidence_digest")
    submission = lineage.get("submission") if isinstance(lineage.get("submission"), dict) else {}
    submission_sha = submission.get("sha256")
    challenge = str(result.get("challenge") or "")
    backend = str(result.get("backend") or "").lower()
    for existing in submissions:
        if not isinstance(existing, dict):
            continue
        existing_lineage = existing.get("lineage") if isinstance(existing.get("lineage"), dict) else {}
        if digest and (
            existing_lineage.get("evidence_digest") == digest
            or existing.get("evidence_digest") == digest
        ):
            return "duplicate evidence digest already recorded"
        if (
            submission_sha
            and str(existing.get("challenge") or "") == challenge
            and str(existing.get("backend") or "").lower() == backend
        ):
            existing_submission = (
                existing_lineage.get("submission")
                if isinstance(existing_lineage.get("submission"), dict)
                else {}
            )
            if existing_submission.get("sha256") == submission_sha:
                return "duplicate submission input already promoted for this challenge and backend"
    return None


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{os.urandom(4).hex()}")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _txn_entry(path: Path, data_dir: Path, before: str, after: str) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        ref = resolved.relative_to(data_dir.resolve()).as_posix()
    except ValueError:
        ref = str(resolved)
    return {
        "path": ref,
        "before": before,
        "before_sha256": _sha256_text(before),
        "after": after,
        "after_sha256": _sha256_text(after),
    }


def _txn_target(data_dir: Path, ref: str) -> Path:
    path = Path(ref)
    return path if path.is_absolute() else (data_dir / path)


def _write_journal(journal_path: Path, journal: dict[str, Any]) -> None:
    _atomic_write_text(journal_path, json.dumps(journal, indent=2, sort_keys=True) + "\n")


def _restore_journal_files(journal: dict[str, Any], data_dir: Path) -> None:
    for entry in journal.get("files") or []:
        target = _txn_target(data_dir, str(entry["path"]))
        _atomic_write_text(target, str(entry["before"]))


def commit_leaderboard_generation(
    submissions_path: Path,
    history_path: Path,
    submissions: list[dict[str, Any]],
    history: list[dict[str, Any]],
    *,
    generation: str | None = None,
) -> dict[str, Any]:
    """Commit leaderboard and history together through a recoverable journal."""
    subs_path = Path(submissions_path)
    hist_path = Path(history_path)
    data_dir = subs_path.parent
    before_subs = subs_path.read_text(encoding="utf-8") if subs_path.is_file() else ""
    before_hist = hist_path.read_text(encoding="utf-8") if hist_path.is_file() else ""
    after_subs = json.dumps(submissions, indent=2) + "\n"
    after_hist = json.dumps(history, indent=2) + "\n"
    resolved_generation = generation or (
        "gen-" + hashlib.sha256((after_subs + after_hist).encode("utf-8")).hexdigest()[:16]
    )
    journal_path = data_dir / LEADERBOARD_TXN_FILE
    journal: dict[str, Any] = {
        "schema": LEADERBOARD_TXN_SCHEMA,
        "generation": resolved_generation,
        "state": "prepared",
        "files": [
            _txn_entry(subs_path, data_dir, before_subs, after_subs),
            _txn_entry(hist_path, data_dir, before_hist, after_hist),
        ],
    }
    _write_journal(journal_path, journal)
    try:
        _atomic_write_text(subs_path, after_subs)
        _atomic_write_text(hist_path, after_hist)
        subs_actual = subs_path.read_text(encoding="utf-8")
        hist_actual = hist_path.read_text(encoding="utf-8")
        if (
            _sha256_text(subs_actual) != journal["files"][0]["after_sha256"]
            or _sha256_text(hist_actual) != journal["files"][1]["after_sha256"]
        ):
            raise OSError("leaderboard generation verification failed after write")
        journal["state"] = "committed"
        _write_journal(journal_path, journal)
    except Exception:
        try:
            _restore_journal_files(journal, data_dir)
            journal_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise
    return {"generation": resolved_generation, "journal": str(journal_path)}


def recover_leaderboard_transaction(
    submissions_path: Path, history_path: Path | None = None
) -> dict[str, Any]:
    """Resolve an interrupted generation: a prepared journal rolls back to the previous files."""
    data_dir = Path(submissions_path).parent
    journal_path = data_dir / LEADERBOARD_TXN_FILE
    if not journal_path.is_file():
        return {"recovered": False, "state": None}
    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"unreadable leaderboard transaction journal: {exc}") from exc
    if not isinstance(journal, dict):
        raise ValueError("leaderboard transaction journal is not an object")
    state = journal.get("state")
    if state == "prepared":
        _restore_journal_files(journal, data_dir)
        journal_path.unlink(missing_ok=True)
        return {
            "recovered": True,
            "action": "rolled_back",
            "generation": journal.get("generation"),
        }
    if state == "rolled_back":
        journal_path.unlink(missing_ok=True)
        return {
            "recovered": True,
            "action": "cleaned",
            "generation": journal.get("generation"),
        }
    if state == "committed":
        return {
            "recovered": False,
            "state": "committed",
            "generation": journal.get("generation"),
        }
    raise ValueError(f"unknown leaderboard transaction state {state!r}")


def rollback_leaderboard_update(
    submissions_path: Path,
    history_path: Path,
    *,
    generation: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Restore the previous leaderboard and history generation as one unit."""
    data_dir = Path(submissions_path).parent
    journal_path = data_dir / LEADERBOARD_TXN_FILE
    if not journal_path.is_file():
        return {"rolled_back": False, "reason": "no leaderboard generation journal found"}
    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"rolled_back": False, "reason": f"unreadable transaction journal: {exc}"}
    if not isinstance(journal, dict) or journal.get("state") != "committed":
        return {"rolled_back": False, "reason": "leaderboard transaction is not committed"}
    if generation is not None and journal.get("generation") != generation:
        return {
            "rolled_back": False,
            "reason": f"generation mismatch (journal has {journal.get('generation')})",
        }
    for entry in journal.get("files") or []:
        target = _txn_target(data_dir, str(entry["path"]))
        current = target.read_text(encoding="utf-8") if target.is_file() else ""
        if not force and _sha256_text(current) != entry.get("after_sha256"):
            return {
                "rolled_back": False,
                "reason": f"{entry['path']} no longer matches the committed generation",
            }
    _restore_journal_files(journal, data_dir)
    journal_path.unlink(missing_ok=True)
    return {
        "rolled_back": True,
        "generation": journal.get("generation"),
        "files": [entry["path"] for entry in journal.get("files") or []],
    }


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
    arena_root: Path | None = None,
    strict_lineage: bool | None = None,
) -> dict[str, Any]:
    submissions_path = Path(submissions_path)
    history_path = Path(history_path)
    recovery = recover_leaderboard_transaction(submissions_path, history_path)
    submissions: list[dict[str, Any]] = json.loads(submissions_path.read_text(encoding="utf-8"))
    history: list[dict[str, Any]] = json.loads(history_path.read_text(encoding="utf-8"))
    today = date_str or dt.date.today().isoformat()
    resolved_owner = _normalize_owner(owner, contributor)
    resolved_model = (model or "").strip()
    resolved_root = Path(arena_root) if arena_root is not None else _infer_arena_root(submissions_path)

    added_submissions = 0
    added_history = 0
    rejected: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    new_submissions: list[dict[str, Any]] = []
    new_history: list[dict[str, Any]] = []

    for r in results:
        if not r.get("passed"):
            continue
        verdict = r.get("verdict")
        if verdict not in PROMOTABLE_VERDICTS:
            continue

        lineage = r.get("lineage") if isinstance(r.get("lineage"), dict) else None
        # Default to enforcing lineage so a promotable result cannot bypass the
        # reproducibility record just by omitting its keys. Pass strict_lineage=False
        # only for an explicit legacy exemption.
        enforce_lineage = True if strict_lineage is None else bool(strict_lineage)
        if enforce_lineage:
            if lineage is None:
                errors = ["lineage record is missing"]
            else:
                errors = validate_result_lineage(
                    r, arena_root=resolved_root, require_promotable=True
                )
            if errors:
                rejected.append(
                    {"algo": r.get("algo"), "challenge": r.get("challenge"), "reasons": errors}
                )
                continue
            duplicate = _duplicate_reason(r, submissions)
            if duplicate:
                duplicates.append(
                    {"algo": r.get("algo"), "challenge": r.get("challenge"), "reason": duplicate}
                )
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
        if enforce_lineage and lineage is not None:
            entry["lineage"] = copy.deepcopy(lineage)
            entry["evidence_digest"] = lineage.get("evidence_digest")
            entry["lineage_schema"] = LINEAGE_SCHEMA
            entry["exec_mode"] = str(r.get("exec_mode") or "")
            submission_ref = (
                lineage.get("submission", {}).get("path")
                if isinstance(lineage.get("submission"), dict)
                else None
            )
            if submission_ref:
                entry["kernel_file"] = str(submission_ref)
        submissions.append(entry)
        added_submissions += 1
        new_submissions.append(entry)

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
        if enforce_lineage and lineage is not None:
            hist_entry["evidence_digest"] = lineage.get("evidence_digest")
            hist_entry["source_revision"] = (
                lineage.get("source_revision", {}).get("commit")
                if isinstance(lineage.get("source_revision"), dict)
                else None
            )
            hist_entry["submission_sha256"] = (
                lineage.get("submission", {}).get("sha256")
                if isinstance(lineage.get("submission"), dict)
                else None
            )
        history.append(hist_entry)
        added_history += 1
        new_history.append(hist_entry)

    generation = None
    if added_submissions > 0:
        seed = _canonical(
            {
                "submissions": [
                    item.get("evidence_digest") or item.get("id") for item in new_submissions
                ],
                "history": len(new_history),
            }
        )
        generation = "gen-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
        for item in [*new_submissions, *new_history]:
            item["generation"] = generation
        commit = commit_leaderboard_generation(
            submissions_path, history_path, submissions, history, generation=generation
        )
        generation = commit["generation"]

    return {
        "added_submissions": added_submissions,
        "added_history": added_history,
        "rejected": rejected,
        "duplicates": duplicates,
        "generation": generation,
        "recovered_transaction": bool(recovery.get("recovered")),
    }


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
