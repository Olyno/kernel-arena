"""Data, UI, and CUDA test-harness invariants for Kernel Arena."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

ARENA_ROOT = Path(__file__).resolve().parent.parent


class TestArenaInvariants(unittest.TestCase):
    def test_submissions_model_speedup_champions_and_files(self) -> None:
        subs = json.loads((ARENA_ROOT / "src/data/submissions.json").read_text(encoding="utf-8"))
        self.assertGreater(len(subs), 0)
        champs: dict[tuple[str, str], int] = {}
        for s in subs:
            sid = s.get("id", "<unknown>")
            self.assertTrue((s.get("model") or "").strip(), f"{sid} is missing model tag")
            self.assertGreaterEqual(float(s.get("speedup_x", 0.0)), 1.0, f"{sid} speedup_x < 1.0")
            self.assertGreater(float(s.get("latency_us", 0.0)), 0.0, f"{sid} latency_us <= 0")
            kf = (s.get("kernel_file") or "").strip()
            if kf:
                self.assertTrue((ARENA_ROOT / kf).is_file(), f"{sid} kernel_file missing: {kf}")
            if s.get("is_champion"):
                key = (str(s.get("challenge")), str(s.get("backend", "")).lower())
                champs[key] = champs.get(key, 0) + 1
        for key, count in champs.items():
            self.assertEqual(count, 1, f"{key} has {count} active champions")

    def test_history_model_tags_present(self) -> None:
        hist = json.loads((ARENA_ROOT / "src/data/history.json").read_text(encoding="utf-8"))
        self.assertGreater(len(hist), 0)
        for i, h in enumerate(hist):
            self.assertTrue((h.get("model") or "").strip(), f"history[{i}] is missing model tag")

    def test_global_filter_bar_has_no_owner_dropdown(self) -> None:
        text = (ARENA_ROOT / "src/components/GlobalFilterBar.astro").read_text(encoding="utf-8")
        self.assertNotIn("data-author-select", text)
        self.assertNotIn("Filter by owner", text)

    def test_shared_cuda_harness_contract(self) -> None:
        harness = ARENA_ROOT / "tests/_cuda_harness.py"
        text = harness.read_text(encoding="utf-8")
        ast.parse(text, filename=str(harness))
        for token in ("-Xcompiler", "-fPIC", "-cudart", "cudaGetDeviceCount", "cudaStreamEndCapture"):
            self.assertIn(token, text)


if __name__ == "__main__":
    unittest.main()
