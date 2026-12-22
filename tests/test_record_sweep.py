"""Unit tests for scripts/record_sweep.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from record_sweep import build_parser, record_algo_sweep


class TestRecordSweep(unittest.TestCase):
    def test_algo_sweep_seeds_baseline_and_updates_active(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "context_sweeps.json"
            fp.write_text(
                json.dumps(
                    {
                        "algo_sweeps": {
                            "attention/qsa_decode": [
                                {"ctx": 4096, "status": "ok", "latency_us": 80.0, "us_per_1k_tok": 19.5, "gbps": 52.0}
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            new_pts = [{"ctx": 4096, "status": "ok", "latency_us": 64.0, "us_per_1k_tok": 15.6, "gbps": 65.0}]
            data = record_algo_sweep(
                fp,
                algo="attention/qsa_decode",
                snap_id="v2",
                label="Coalesced v2",
                date="2026-12-21",
                points=new_pts,
            )
            hist = data["algo_sweep_history"]["attention/qsa_decode"]
            self.assertEqual(len(hist), 2)
            self.assertEqual(data["algo_sweeps"]["attention/qsa_decode"], new_pts)

    def test_recorder_only_accepts_algorithm_snapshots(self) -> None:
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--file", "sweeps.json", "model", "--id", "v1"])
        args = parser.parse_args(
            ["--file", "sweeps.json", "algo", "--algo", "moe/topk_router", "--id", "v1",
             "--label", "Vectorized v1", "--date", "2026-12-22", "--points-json", "points.json"]
        )
        self.assertEqual(args.kind, "algo")
        self.assertEqual(args.algo, "moe/topk_router")


if __name__ == "__main__":
    unittest.main()
