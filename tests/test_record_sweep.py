"""Unit tests for scripts/record_sweep.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from record_sweep import record_algo_sweep, record_engine_sweep


class TestRecordSweep(unittest.TestCase):
    def test_engine_sweep_seeds_baseline_and_tracks_current(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "context_sweeps.json"
            fp.write_text(
                json.dumps(
                    {
                        "metadata": {"model_note": "baseline model"},
                        "algo_sweeps": {},
                        "engine_ctx_sweep": [
                            {"target": "4K", "target_tokens": 4096, "status": "ok", "prefill_tok_s": 3000.0, "cold_ttft_s": 1.3}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            new_rows = [
                {"target": "4K", "target_tokens": 4096, "status": "ok", "prefill_tok_s": 4500.0, "cold_ttft_s": 0.9}
            ]
            data = record_engine_sweep(fp, snap_id="opt-1", label="Opt v1", date="2026-12-21", rows=new_rows, model="v1")
            self.assertEqual(len(data["engine_ctx_history"]), 2)
            self.assertFalse(data["engine_ctx_history"][0]["is_current"])
            self.assertTrue(data["engine_ctx_history"][1]["is_current"])
            self.assertEqual(data["engine_ctx_sweep"], new_rows)

            # Updating the same snapshot ID replaces in place instead of duplicating.
            updated_rows = [
                {"target": "4K", "target_tokens": 4096, "status": "ok", "prefill_tok_s": 4800.0, "cold_ttft_s": 0.85}
            ]
            data2 = record_engine_sweep(fp, snap_id="opt-1", label="Opt v1b", date="2026-12-21", rows=updated_rows, model="v1")
            self.assertEqual(len(data2["engine_ctx_history"]), 2)
            self.assertEqual(data2["engine_ctx_history"][1]["label"], "Opt v1b")
            self.assertEqual(data2["engine_ctx_sweep"], updated_rows)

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
                        },
                        "engine_ctx_sweep": [],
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


if __name__ == "__main__":
    unittest.main()
