"""Unit tests for the median-ratio storage-resolution alpha dither yardstick."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dither_yardstick.py"
sys.path.insert(0, str(ROOT / "scripts"))

import dither_yardstick as dy  # noqa: E402

FORBIDDEN_FRAGMENTS = (
    "qw" + "en",
    "deep" + "seek",
    "lla" + "ma",
    "mis" + "tral",
    "glim" + "mer",
    "gem" + "ma",
    "clau" + "de",
    "gemi" + "ni",
)


def make_scaling_points(alpha: float, coeff: float = 1.5, bpws: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0)) -> list[dy.YardstickPoint]:
    return [dy.YardstickPoint(bpw=b, err=coeff * (2.0 ** (-alpha * b)), label=f"b{b}") for b in bpws]


class TestDitherYardstick(unittest.TestCase):
    def test_hygiene_and_loc(self):
        src = SCRIPT.read_text(encoding="utf-8")
        self.assertLessEqual(len(src.splitlines()), 380)
        lowered = src.lower()
        for tok in FORBIDDEN_FRAGMENTS:
            self.assertNotIn(tok, lowered)

    def test_exact_alpha_recovery_admit_and_reject(self):
        admit_res = dy.evaluate_yardstick(make_scaling_points(1.8), min_alpha=1.0)
        self.assertEqual(admit_res.verdict, "admit")
        self.assertAlmostEqual(admit_res.alpha_median, 1.8, places=10)
        self.assertAlmostEqual(admit_res.alpha_mean, 1.8, places=10)
        self.assertAlmostEqual(admit_res.iqr, 0.0, places=10)
        self.assertAlmostEqual(admit_res.ci_low, 1.8, places=10)
        self.assertAlmostEqual(admit_res.ci_high, 1.8, places=10)
        self.assertEqual(admit_res.pair_count, 6)

        reject_res = dy.evaluate_yardstick(make_scaling_points(0.5), min_alpha=1.0)
        self.assertEqual(reject_res.verdict, "reject")
        self.assertAlmostEqual(reject_res.alpha_median, 0.5, places=10)
        self.assertEqual(reject_res.reason, "alpha_ci_below_threshold")

    def test_outlier_resilience_median_vs_mean(self):
        # 5 clean points on alpha=2.0 plus 1 corrupted point that spikes naive mean.
        pts = make_scaling_points(2.0, bpws=(2.0, 2.5, 3.0, 3.5, 4.0))
        pts.append(dy.YardstickPoint(bpw=5.0, err=1e-9, label="outlier"))
        res = dy.evaluate_yardstick(pts, min_alpha=1.0, max_iqr=10.0)
        self.assertAlmostEqual(res.alpha_median, 2.0, places=6)
        self.assertGreater(res.alpha_mean, 5.0)
        self.assertGreater(res.alpha_mean - res.alpha_median, 3.0)

    def test_inconclusive_paths(self):
        # Only 1 valid pair (< min_pairs=3).
        few = dy.evaluate_yardstick(make_scaling_points(1.5, bpws=(2.0, 4.0)), min_alpha=1.0, min_pairs=3)
        self.assertEqual(few.verdict, "inconclusive")
        self.assertEqual(few.reason, "insufficient_pairs")

        # High spread exceeding max_iqr.
        noisy = [
            dy.YardstickPoint(bpw=2.0, err=1.0),
            dy.YardstickPoint(bpw=3.0, err=0.5),
            dy.YardstickPoint(bpw=4.0, err=0.05),
            dy.YardstickPoint(bpw=5.0, err=0.04),
        ]
        spread = dy.evaluate_yardstick(noisy, min_alpha=1.0, max_iqr=0.1)
        self.assertEqual(spread.verdict, "inconclusive")
        self.assertEqual(spread.reason, "spread_exceeds_max_iqr")

    def test_determinism_and_fail_closed_validation(self):
        pts = make_scaling_points(1.4, bpws=(2.0, 3.0, 4.0, 5.0))
        r1 = dy.evaluate_yardstick(pts, seed=77, n_boot=300)
        r2 = dy.evaluate_yardstick(pts, seed=77, n_boot=300)
        self.assertEqual(r1.to_dict(), r2.to_dict())

        for bad in (
            [],
            [{"bpw": 2.0, "err": 1.0}],
            [{"bpw": -1.0, "err": 1.0}, {"bpw": 2.0, "err": 0.5}],
            [{"bpw": 2.0, "err": 0.0}, {"bpw": 3.0, "err": 0.5}],
            [{"bpw": 2.0, "err": math.nan}, {"bpw": 3.0, "err": 0.5}],
            [{"bpw": True, "err": 1.0}, {"bpw": 3.0, "err": 0.5}],
            {"wrong_key": []},
        ):
            with self.assertRaises(ValueError):
                dy.parse_points(bad)

        # No pairs meet min_delta_bpw.
        with self.assertRaises(ValueError):
            dy.evaluate_yardstick(
                [dy.YardstickPoint(bpw=2.0, err=1.0), dy.YardstickPoint(bpw=2.1, err=0.9)],
                min_delta_bpw=0.25,
            )

    def test_cli_json_output_and_baseline_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            cand_p = Path(tmp) / "cand.json"
            base_p = Path(tmp) / "base.json"
            out_p = Path(tmp) / "out.json"
            cand_p.write_text(
                json.dumps({"points": [{"bpw": p.bpw, "err": p.err} for p in make_scaling_points(1.9)]}),
                encoding="utf-8",
            )
            base_p.write_text(
                json.dumps([{"bpw": p.bpw, "err": p.err} for p in make_scaling_points(1.5)]),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--input", str(cand_p), "--baseline", str(base_p), "--output", str(out_p)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)
            payload = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(payload["verdict"], "admit")
            self.assertAlmostEqual(payload["alpha_delta"], 0.4, places=8)

            bad_p = Path(tmp) / "bad.json"
            bad_p.write_text("[]", encoding="utf-8")
            bad_proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--input", str(bad_p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad_proc.returncode, 2)
            err_json = json.loads(bad_proc.stderr)
            self.assertFalse(err_json["ok"])


if __name__ == "__main__":
    unittest.main()
