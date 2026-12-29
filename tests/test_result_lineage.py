"""Reproducible, recoverable result lineage for Kernel Arena leaderboard updates.

Exercises the real benchmark entrypoint on a clean temporary checkout, then the
leaderboard promotion/transaction surface: clean promotion, independent replay,
every rejection class, duplicate input, interrupted writes and rollback.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402
import ci_bot  # noqa: E402
import new_algorithm  # noqa: E402

BASELINE_SUBMISSIONS = [
    {
        "id": "sub-001",
        "algo": "gemm/demo_kernel",
        "challenge": "demo_kernel",
        "category": "gemm",
        "priority": "general",
        "backend": "cpu",
        "hardware": "Zen5",
        "contributor": "@seed",
        "owner": "Olyno",
        "latency_us": 100.0,
        "throughput": "10 GB/s",
        "speedup_x": 1.0,
        "gain_label": "Baseline",
        "max_abs_err": 0.0,
        "rel_l2": 0.0,
        "is_champion": True,
        "badges": ["CHAMPION"],
        "date": "2026-12-01",
        "notes": "previous winner",
    }
]
BASELINE_HISTORY = [{"date": "2026-12-01", "label": "previous winner", "challenge": "demo_kernel"}]

SLOW_CHAMPION_C = """volatile float sink;
void demo_kernel_run(int batch, int N, const float* x, float* out) {
  int total = batch * N;
  for (int i = 0; i < total; ++i) {
    float acc = x[i];
    for (int j = 0; j < 64; ++j) { sink = acc; }
    out[i] = acc;
  }
}
"""

FAST_CANDIDATE_C = """void demo_kernel_run(int batch, int N, const float* x, float* out) {
  int total = batch * N;
  for (int i = 0; i < total; ++i) out[i] = x[i];
}
"""


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    )


class TestResultLineage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="arena_lineage_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.root = Path(cls._tmp.name) / "arena"
        data_dir = cls.root / "src" / "data"
        data_dir.mkdir(parents=True)
        (data_dir / "challenges.json").write_text("[]\n", encoding="utf-8")
        (data_dir / "submissions.json").write_text(
            json.dumps(BASELINE_SUBMISSIONS, indent=2) + "\n", encoding="utf-8"
        )
        (data_dir / "history.json").write_text(
            json.dumps(BASELINE_HISTORY, indent=2) + "\n", encoding="utf-8"
        )
        algo_dir = new_algorithm.scaffold_algorithm(
            category="gemm",
            algo_id="demo_kernel",
            title="Demo Kernel",
            priority="general",
            backends=["cpu"],
            arena_root=cls.root,
            register=True,
        )
        (algo_dir / "backends" / "cpu" / "champion.c").write_text(SLOW_CHAMPION_C, encoding="utf-8")
        cls.candidate = cls.root / "submissions" / "gemm" / "demo_kernel" / "fast.c"
        cls.candidate.parent.mkdir(parents=True)
        cls.candidate.write_text(FAST_CANDIDATE_C, encoding="utf-8")
        _git(cls.root, "init", "-q")
        _git(cls.root, "add", ".")
        _git(cls.root, "-c", "user.name=Tester", "-c", "user.email=t@example.invalid", "commit", "-qm", "seed")
        cls.result = bench.run_benchmark(
            algo_id="gemm/demo_kernel",
            submission_path=cls.candidate,
            backend="cpu",
            hardware="Zen5",
            arena_root=cls.root,
            warmup=1,
            iters=3,
        )
        cls.submissions_path = data_dir / "submissions.json"
        cls.history_path = data_dir / "history.json"

    def setUp(self) -> None:
        self._write_baseline()

    def _write_baseline(self) -> None:
        self.submissions_path.write_text(json.dumps(BASELINE_SUBMISSIONS, indent=2) + "\n", encoding="utf-8")
        self.history_path.write_text(json.dumps(BASELINE_HISTORY, indent=2) + "\n", encoding="utf-8")
        (self.submissions_path.parent / ci_bot.LEADERBOARD_TXN_FILE).unlink(missing_ok=True)

    def _snapshot(self) -> tuple[str, str]:
        return (
            self.submissions_path.read_text(encoding="utf-8"),
            self.history_path.read_text(encoding="utf-8"),
        )

    def _assert_previous_winner(self) -> None:
        submissions = json.loads(self.submissions_path.read_text(encoding="utf-8"))
        champions = [s for s in submissions if s.get("is_champion")]
        self.assertEqual([s["id"] for s in champions], ["sub-001"])

    def _mutated(self, mutate) -> dict:
        candidate = copy.deepcopy(self.result)
        mutate(candidate)
        return ci_bot.seal_result_lineage(candidate)

    def test_benchmark_lineage_is_complete_and_replays_independently(self) -> None:
        result = self.result
        self.assertEqual(result["verdict"], "NEW_CHAMPION")
        self.assertTrue(result["passed"])
        lineage = result["lineage"]
        for section in ci_bot.LINEAGE_SECTIONS:
            self.assertTrue(isinstance(lineage.get(section), dict) and lineage[section], section)
        self.assertEqual(lineage["schema"], bench.LINEAGE_SCHEMA)
        self.assertEqual(lineage["samples"]["runs"], 1)
        self.assertEqual(len(lineage["samples"]["latency_us"]), 1)
        self.assertEqual(lineage["source_revision"]["commit"], _git(self.root, "rev-parse", "HEAD").stdout.strip())
        self.assertIs(lineage["source_revision"]["dirty"], False)
        self.assertEqual(ci_bot.validate_result_lineage(result, arena_root=self.root, require_promotable=True), [])

        # Independent digest recomputation from the raw lineage body.
        body = {k: v for k, v in lineage.items() if k != "evidence_digest"}
        expected_digest = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        self.assertEqual(lineage["evidence_digest"], expected_digest)
        self.assertEqual(result["evidence_digest"], expected_digest)

        # Independent replay from the same clean revision must reproduce every binding.
        replay = bench.run_benchmark(
            algo_id="gemm/demo_kernel",
            submission_path=self.candidate,
            backend="cpu",
            hardware="Zen5",
            arena_root=self.root,
            warmup=1,
            iters=3,
        )
        self.assertEqual(ci_bot.validate_result_lineage(replay, arena_root=self.root, require_promotable=True), [])
        for section in ("submission", "geometry", "target", "specialization", "dtype", "source_revision"):
            self.assertEqual(lineage[section], replay["lineage"][section], section)
        for key in ("oracle", "oracle_sha256", "output_sha256", "tolerances"):
            self.assertEqual(lineage["reference"][key], replay["lineage"]["reference"][key], key)
        self.assertEqual(lineage["specialization"]["shape"], lineage["geometry"]["executed"])

    def test_clean_candidate_promotes_as_one_generation_and_rolls_back(self) -> None:
        before = self._snapshot()
        summary = ci_bot.apply_leaderboard_update(
            [self.result], self.submissions_path, self.history_path, arena_root=self.root
        )
        self.assertEqual(summary["added_submissions"], 1)
        self.assertEqual(summary["added_history"], 1)
        self.assertEqual(summary["rejected"], [])
        self.assertTrue(summary["generation"])
        submissions = json.loads(self.submissions_path.read_text(encoding="utf-8"))
        champions = [s for s in submissions if s.get("is_champion")]
        self.assertEqual(len(champions), 1)
        self.assertEqual(champions[0]["lineage"]["submission"]["sha256"], self.result["lineage"]["submission"]["sha256"])
        self.assertEqual(ci_bot.validate_recorded_lineage(champions[0], arena_root=self.root), [])
        journal = json.loads((self.submissions_path.parent / ci_bot.LEADERBOARD_TXN_FILE).read_text(encoding="utf-8"))
        self.assertEqual(journal["state"], "committed")
        self.assertEqual(journal["generation"], summary["generation"])
        history = json.loads(self.history_path.read_text(encoding="utf-8"))
        self.assertEqual(len(history), len(BASELINE_HISTORY) + 1)
        self.assertEqual(history[-1]["evidence_digest"], self.result["evidence_digest"])
        self.assertTrue(bench.run_sync_check(self.root)["ok"])

        rolled = ci_bot.rollback_leaderboard_update(
            self.submissions_path, self.history_path, generation=summary["generation"]
        )
        self.assertTrue(rolled["rolled_back"])
        self.assertEqual(self._snapshot(), before)
        self._assert_previous_winner()
        self.assertFalse((self.submissions_path.parent / ci_bot.LEADERBOARD_TXN_FILE).exists())

    def test_rejections_never_promote_or_demote_the_previous_winner(self) -> None:
        def drop_samples(candidate: dict) -> None:
            del candidate["lineage"]["samples"]

        def stale_source(candidate: dict) -> None:
            candidate["lineage"]["source_revision"]["commit"] = "0" * 40

        def stale_submission(candidate: dict) -> None:
            candidate["lineage"]["submission"]["sha256"] = "0" * 64

        def absent_backend(candidate: dict) -> None:
            candidate["backend"] = ""
            candidate["lineage"]["target"]["backend"] = ""
            candidate["lineage"]["specialization"]["backend"] = ""

        def mismatched_specialization(candidate: dict) -> None:
            candidate["lineage"]["specialization"]["shape"]["batch"] = 999

        def mismatched_dtype(candidate: dict) -> None:
            candidate["lineage"]["dtype"]["x"] = "float16*"

        def failed_verification(candidate: dict) -> None:
            candidate["passed"] = False
            candidate["verdict"] = "REJECTED"

        def exceeded_tolerance(candidate: dict) -> None:
            candidate["max_abs_err"] = 99.0

        cases = [
            ("missing samples", drop_samples, "samples"),
            ("stale source revision", stale_source, "stale"),
            ("stale submission content", stale_submission, "submission content is stale"),
            ("absent backend", absent_backend, "backend"),
            ("mismatched specialization", mismatched_specialization, "specialization"),
            ("mismatched dtype", mismatched_dtype, "dtype"),
            ("failed verification", failed_verification, "verification did not pass"),
            ("exceeded tolerance", exceeded_tolerance, "tolerances"),
        ]
        for name, mutate, keyword in cases:
            with self.subTest(case=name):
                self._write_baseline()
                before = self._snapshot()
                mutated = self._mutated(mutate)
                errors = ci_bot.validate_result_lineage(mutated, arena_root=self.root, require_promotable=True)
                self.assertTrue(any(keyword in error for error in errors), errors)
                summary = ci_bot.apply_leaderboard_update(
                    [mutated], self.submissions_path, self.history_path, arena_root=self.root
                )
                self.assertEqual(summary["added_submissions"], 0, name)
                self.assertEqual(self._snapshot(), before, name)
                self._assert_previous_winner()

    def test_promotable_result_without_lineage_is_rejected(self) -> None:
        legacy = copy.deepcopy(self.result)
        for key in ("lineage", "evidence_digest", "lineage_schema", "source_revision", "samples"):
            legacy.pop(key, None)
        self.assertEqual(legacy["verdict"], "NEW_CHAMPION")
        before = self._snapshot()
        summary = ci_bot.apply_leaderboard_update(
            [legacy], self.submissions_path, self.history_path, arena_root=self.root
        )
        self.assertEqual(summary["added_submissions"], 0)
        self.assertEqual(len(summary["rejected"]), 1)
        self.assertTrue(
            any("lineage record is missing" in reason for reason in summary["rejected"][0]["reasons"]),
            summary["rejected"],
        )
        self.assertEqual(self._snapshot(), before)
        self._assert_previous_winner()

    def test_committed_leaderboard_generation_keeps_recorded_revision_valid(self) -> None:
        seed = _git(self.root, "rev-parse", "HEAD").stdout.strip()
        try:
            summary = ci_bot.apply_leaderboard_update(
                [self.result], self.submissions_path, self.history_path, arena_root=self.root
            )
            self.assertEqual(summary["added_submissions"], 1)
            _git(
                self.root, "add", "src/data/submissions.json", "src/data/history.json"
            )
            _git(
                self.root,
                "-c", "user.name=Tester",
                "-c", "user.email=t@example.invalid",
                "commit", "-qm", "record leaderboard generation",
            )
            committed_head = _git(self.root, "rev-parse", "HEAD").stdout.strip()
            self.assertNotEqual(committed_head, seed)
            report = bench.run_sync_check(self.root)
            self.assertTrue(report["ok"], report["errors"])

            readme = self.root / "README.md"
            readme.write_text("# arena\n", encoding="utf-8")
            _git(self.root, "add", "README.md")
            _git(
                self.root,
                "-c", "user.name=Tester",
                "-c", "user.email=t@example.invalid",
                "commit", "-qm", "change benchmarked source",
            )
            stale_report = bench.run_sync_check(self.root)
            self.assertFalse(stale_report["ok"])
            self.assertTrue(
                any("stale" in error for error in stale_report["errors"]),
                stale_report["errors"],
            )
        finally:
            _git(self.root, "reset", "--hard", seed)
            (self.submissions_path.parent / ci_bot.LEADERBOARD_TXN_FILE).unlink(missing_ok=True)

    def test_duplicate_input_cannot_promote_twice_or_lose_the_winner(self) -> None:
        first = ci_bot.apply_leaderboard_update(
            [self.result], self.submissions_path, self.history_path, arena_root=self.root
        )
        self.assertEqual(first["added_submissions"], 1)
        snapshot = self._snapshot()
        submissions = json.loads(snapshot[0])
        champion_id = next(s["id"] for s in submissions if s.get("is_champion"))

        repeated = ci_bot.apply_leaderboard_update(
            [self.result], self.submissions_path, self.history_path, arena_root=self.root
        )
        self.assertEqual(repeated["added_submissions"], 0)
        self.assertEqual(len(repeated["duplicates"]), 1)
        self.assertEqual(self._snapshot(), snapshot)

        def shift_latency(candidate: dict) -> None:
            candidate["projected_latency_us"] = round(candidate["projected_latency_us"] + 0.5, 2)
            candidate["lineage"]["samples"]["latency_us"] = [candidate["projected_latency_us"]]

        resampled = self._mutated(shift_latency)
        second = ci_bot.apply_leaderboard_update(
            [resampled], self.submissions_path, self.history_path, arena_root=self.root
        )
        self.assertEqual(second["added_submissions"], 0)
        self.assertEqual(len(second["duplicates"]), 1)
        self.assertEqual(self._snapshot(), snapshot)
        champions = [s for s in json.loads(snapshot[0]) if s.get("is_champion")]
        self.assertEqual([s["id"] for s in champions], [champion_id])

    def test_interrupted_write_recovers_previous_generation(self) -> None:
        before = self._snapshot()
        real_write = ci_bot._atomic_write_text

        def fail_on_history(path: Path, text: str) -> None:
            if Path(path).name == "history.json":
                raise KeyboardInterrupt("simulated process death")
            real_write(path, text)

        with mock.patch.object(ci_bot, "_atomic_write_text", side_effect=fail_on_history):
            with self.assertRaises(KeyboardInterrupt):
                ci_bot.apply_leaderboard_update(
                    [self.result], self.submissions_path, self.history_path, arena_root=self.root
                )
        journal_path = self.submissions_path.parent / ci_bot.LEADERBOARD_TXN_FILE
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        self.assertEqual(journal["state"], "prepared")
        self.assertNotEqual(self._snapshot(), before)
        self.assertFalse(bench.run_sync_check(self.root)["ok"])

        recovered = ci_bot.recover_leaderboard_transaction(self.submissions_path, self.history_path)
        self.assertTrue(recovered["recovered"])
        self.assertEqual(self._snapshot(), before)
        self._assert_previous_winner()
        self.assertFalse(journal_path.exists())

        retried = ci_bot.apply_leaderboard_update(
            [self.result], self.submissions_path, self.history_path, arena_root=self.root
        )
        self.assertEqual(retried["added_submissions"], 1)
        champions = [s for s in json.loads(self.submissions_path.read_text(encoding="utf-8")) if s.get("is_champion")]
        self.assertEqual(len(champions), 1)
        self.assertEqual(champions[0]["evidence_digest"], self.result["evidence_digest"])

    def test_tampered_stored_record_and_stale_submission_are_detected(self) -> None:
        ci_bot.apply_leaderboard_update(
            [self.result], self.submissions_path, self.history_path, arena_root=self.root
        )
        stored = json.loads(self.submissions_path.read_text(encoding="utf-8"))
        champion = next(s for s in stored if s.get("is_champion"))
        self.assertEqual(ci_bot.validate_recorded_lineage(champion, arena_root=self.root), [])

        original_candidate = self.candidate.read_text(encoding="utf-8")
        try:
            self.candidate.write_text(original_candidate + "\n/* edited after record */\n", encoding="utf-8")
            errors = ci_bot.validate_recorded_lineage(champion, arena_root=self.root)
            self.assertTrue(any("stale" in error for error in errors), errors)
        finally:
            self.candidate.write_text(original_candidate, encoding="utf-8")

        tampered = copy.deepcopy(stored)
        target = next(entry for entry in tampered if entry.get("is_champion"))
        target["lineage"]["evidence_digest"] = "0" * 64
        self.submissions_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
        report = bench.run_sync_check(self.root)
        self.assertFalse(report["ok"])
        self.assertTrue(any("evidence digest" in error for error in report["errors"]), report["errors"])


if __name__ == "__main__":
    unittest.main()
