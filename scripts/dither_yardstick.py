#!/usr/bin/env python3
"""Weight-only storage-resolution alpha dither yardstick (median-ratio aggregation).

Estimates the effective storage-resolution exponent alpha under the distortion-rate
law err(b) = c * 2^(-alpha * b) using pairwise median-ratio aggregation, which is
outlier-resistant compared to a naive mean. Outputs deterministic JSON with IQR and
seeded bootstrap confidence intervals plus an admit/reject/inconclusive verdict.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

DEFAULT_MIN_ALPHA = 1.0
DEFAULT_MAX_IQR = 0.5
DEFAULT_MIN_PAIRS = 3
DEFAULT_MIN_DELTA_BPW = 0.25
DEFAULT_N_BOOT = 500
DEFAULT_SEED = 4202
DEFAULT_CI_LEVEL = 0.95


@dataclass(frozen=True)
class YardstickPoint:
    bpw: float
    err: float
    label: str = ""


@dataclass(frozen=True)
class YardstickResult:
    verdict: str
    reason: str
    point_count: int
    pair_count: int
    alpha_median: float
    alpha_mean: float
    q25: float
    q75: float
    iqr: float
    ci_low: float
    ci_high: float
    ci_level: float
    min_alpha: float
    max_iqr: float
    min_pairs: int
    min_delta_bpw: float
    seed: int
    n_boot: int
    ratios: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_pos_finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite positive number")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{field} must be finite and > 0, got {value!r}")
    return out


def parse_points(raw: Any) -> list[YardstickPoint]:
    if isinstance(raw, dict):
        if "points" not in raw:
            raise ValueError("input object must contain a 'points' list")
        items = raw["points"]
    else:
        items = raw

    if not isinstance(items, list) or len(items) < 2:
        raise ValueError("points must be a list with at least 2 entries")

    parsed: list[YardstickPoint] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict) or "bpw" not in entry or "err" not in entry:
            raise ValueError(f"point[{idx}] must be an object with 'bpw' and 'err'")
        bpw = _require_pos_finite(entry["bpw"], f"point[{idx}].bpw")
        err = _require_pos_finite(entry["err"], f"point[{idx}].err")
        label = str(entry.get("label", ""))
        parsed.append(YardstickPoint(bpw=bpw, err=err, label=label))
    return parsed


def _percentile_linear(sorted_vals: list[float], quantile: float) -> float:
    if not sorted_vals:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = quantile * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def pairwise_alpha_ratios(points: list[YardstickPoint], *, min_delta_bpw: float = DEFAULT_MIN_DELTA_BPW) -> list[float]:
    if not math.isfinite(min_delta_bpw) or min_delta_bpw <= 0.0:
        raise ValueError("min_delta_bpw must be finite and > 0")
    ratios: list[float] = []
    ordered = sorted(points, key=lambda p: (p.bpw, p.err, p.label))
    for i in range(len(ordered)):
        left = ordered[i]
        for j in range(i + 1, len(ordered)):
            right = ordered[j]
            delta_b = right.bpw - left.bpw
            if delta_b < min_delta_bpw:
                continue
            ratios.append(math.log2(left.err / right.err) / delta_b)
    if not ratios:
        raise ValueError(f"no point pairs satisfy delta_bpw >= {min_delta_bpw}")
    return ratios


def _bootstrap_median_ci(
    ratios: list[float],
    *,
    n_boot: int,
    seed: int,
    ci_level: float,
) -> tuple[float, float]:
    if n_boot <= 0:
        raise ValueError("n_boot must be > 0")
    if not (0.0 < ci_level < 1.0):
        raise ValueError("ci_level must lie in (0, 1)")
    rng = random.Random(seed)
    count = len(ratios)
    if count == 1:
        return ratios[0], ratios[0]
    medians: list[float] = []
    for _ in range(n_boot):
        sample = [ratios[rng.randrange(count)] for _ in range(count)]
        medians.append(statistics.median(sample))
    medians.sort()
    tail = 0.5 * (1.0 - ci_level)
    return _percentile_linear(medians, tail), _percentile_linear(medians, 1.0 - tail)


def evaluate_yardstick(
    points: list[YardstickPoint],
    *,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    max_iqr: float = DEFAULT_MAX_IQR,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    min_delta_bpw: float = DEFAULT_MIN_DELTA_BPW,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    ci_level: float = DEFAULT_CI_LEVEL,
) -> YardstickResult:
    if len(points) < 2:
        raise ValueError("at least 2 points are required")
    if not math.isfinite(min_alpha) or not math.isfinite(max_iqr) or max_iqr < 0.0:
        raise ValueError("min_alpha must be finite and max_iqr must be finite and >= 0")
    if min_pairs < 1:
        raise ValueError("min_pairs must be >= 1")

    for idx, pt in enumerate(points):
        _require_pos_finite(pt.bpw, f"point[{idx}].bpw")
        _require_pos_finite(pt.err, f"point[{idx}].err")

    ratios = pairwise_alpha_ratios(points, min_delta_bpw=min_delta_bpw)
    sorted_ratios = sorted(ratios)
    alpha_med = float(statistics.median(sorted_ratios))
    alpha_mean = float(statistics.fmean(sorted_ratios))
    q25 = _percentile_linear(sorted_ratios, 0.25)
    q75 = _percentile_linear(sorted_ratios, 0.75)
    iqr = q75 - q25
    ci_low, ci_high = _bootstrap_median_ci(sorted_ratios, n_boot=n_boot, seed=seed, ci_level=ci_level)

    if len(ratios) < min_pairs:
        verdict, reason = "inconclusive", "insufficient_pairs"
    elif iqr > max_iqr:
        verdict, reason = "inconclusive", "spread_exceeds_max_iqr"
    elif ci_low >= min_alpha:
        verdict, reason = "admit", "alpha_ci_above_threshold"
    elif ci_high < min_alpha:
        verdict, reason = "reject", "alpha_ci_below_threshold"
    else:
        verdict, reason = "inconclusive", "alpha_ci_straddles_threshold"

    return YardstickResult(
        verdict=verdict,
        reason=reason,
        point_count=len(points),
        pair_count=len(ratios),
        alpha_median=alpha_med,
        alpha_mean=alpha_mean,
        q25=q25,
        q75=q75,
        iqr=iqr,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
        min_alpha=min_alpha,
        max_iqr=max_iqr,
        min_pairs=min_pairs,
        min_delta_bpw=min_delta_bpw,
        seed=seed,
        n_boot=n_boot,
        ratios=sorted_ratios,
    )


def compare_yardsticks(candidate: YardstickResult, baseline: YardstickResult) -> dict[str, Any]:
    delta = candidate.alpha_median - baseline.alpha_median
    if candidate.verdict != "admit":
        cmp_verdict = candidate.verdict
    elif delta >= 0.0:
        cmp_verdict = "admit"
    else:
        cmp_verdict = "reject"
    return {
        "verdict": cmp_verdict,
        "alpha_delta": delta,
        "candidate": candidate.to_dict(),
        "baseline": baseline.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute weight-only storage-resolution alpha via median-ratio aggregation."
    )
    parser.add_argument("--input", required=True, type=Path, help="JSON file with (bpw, err) points")
    parser.add_argument("--baseline", type=Path, default=None, help="Optional baseline JSON file")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path")
    parser.add_argument("--min-alpha", type=float, default=DEFAULT_MIN_ALPHA)
    parser.add_argument("--max-iqr", type=float, default=DEFAULT_MAX_IQR)
    parser.add_argument("--min-pairs", type=int, default=DEFAULT_MIN_PAIRS)
    parser.add_argument("--min-delta-bpw", type=float, default=DEFAULT_MIN_DELTA_BPW)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--ci-level", type=float, default=DEFAULT_CI_LEVEL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        raw = json.loads(args.input.read_text(encoding="utf-8"))
        cand = evaluate_yardstick(
            parse_points(raw),
            min_alpha=args.min_alpha,
            max_iqr=args.max_iqr,
            min_pairs=args.min_pairs,
            min_delta_bpw=args.min_delta_bpw,
            n_boot=args.n_boot,
            seed=args.seed,
            ci_level=args.ci_level,
        )
        if args.baseline is not None:
            raw_base = json.loads(args.baseline.read_text(encoding="utf-8"))
            base = evaluate_yardstick(
                parse_points(raw_base),
                min_alpha=args.min_alpha,
                max_iqr=args.max_iqr,
                min_pairs=args.min_pairs,
                min_delta_bpw=args.min_delta_bpw,
                n_boot=args.n_boot,
                seed=args.seed,
                ci_level=args.ci_level,
            )
            payload: dict[str, Any] = compare_yardsticks(cand, base)
        else:
            payload = cand.to_dict()
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2

    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
