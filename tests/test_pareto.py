"""Behavioral regressions for the lossless Pareto leaderboard (ci_bot Pareto core).

Covers the acceptance contract: ties, strict domination, time-memory tradeoffs,
missing axes, incomparable hardware, invalid workload parity, energy counter
scopes, and the guarantees that no cost is ever inferred as zero and no result
is certified lossless retroactively.
"""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import ci_bot  # noqa: E402


def entry(eid: str, **overrides: Any) -> dict[str, Any]:
    """A fully certified lossless submission with sane defaults."""
    base: dict[str, Any] = {
        "id": eid,
        "algo": "gemm/demo_kernel",
        "challenge": "demo_kernel",
        "backend": "cuda_sm121",
        "hardware": "SM121 (DGX Spark GB10)",
        "data_contract": "nvfp4/group16/rowmajor-v1",
        "geometry": {"M": 1, "K": 4096, "N": 14336, "group_size": 16},
        "correctness_tier": "lossless",
        "latency_us": 40.0,
        "pr_url": f"https://github.com/Olyno/kernel-arena/pull/{eid}",
        "contributor": "@tester",
        "date": "2026-12-01",
    }
    base.update(overrides)
    for key, value in list(base.items()):
        if value is None:
            base.pop(key)
    return base


def frontier_ids(report: dict[str, Any], group_index: int = 0) -> list[str]:
    return [m["id"] for m in report["groups"][group_index]["members"]]


def excluded_map(report: dict[str, Any]) -> dict[str, str]:
    return {item["id"]: item["reason"] for item in report["excluded"]}


class TestFrontierSemantics(unittest.TestCase):
    def test_exact_ties_are_both_kept_on_the_frontier(self) -> None:
        report = ci_bot.compute_pareto_report(
            [entry("tie-a", latency_us=42.0), entry("tie-b", latency_us=42.0)]
        )
        self.assertEqual(len(report["groups"]), 1)
        self.assertEqual(sorted(frontier_ids(report)), ["tie-a", "tie-b"])
        self.assertEqual(report["groups"][0]["dominated_ids"], [])
        # Tied latency means both share the fastest mark; nobody is demoted.
        self.assertTrue(all(m["is_latency_best"] for m in report["groups"][0]["members"]))

    def test_strict_domination_removes_the_worse_entry(self) -> None:
        a = entry("dom-a", latency_us=30.0, peak_memory_bytes=100_000_000)
        b = entry("dom-b", latency_us=35.0, peak_memory_bytes=120_000_000)
        report = ci_bot.compute_pareto_report([a, b])
        self.assertEqual(frontier_ids(report), ["dom-a"])
        self.assertEqual(report["groups"][0]["dominated_ids"], ["dom-b"])
        self.assertEqual(report["stats"]["dominated"], 1)

    def test_time_memory_tradeoff_keeps_both_points(self) -> None:
        fast_heavy = entry("fast", latency_us=30.0, peak_memory_bytes=200_000_000)
        slow_light = entry("light", latency_us=45.0, peak_memory_bytes=90_000_000)
        report = ci_bot.compute_pareto_report([fast_heavy, slow_light])
        self.assertEqual(sorted(frontier_ids(report)), ["fast", "light"])
        self.assertEqual(report["groups"][0]["dominated_ids"], [])
        # Members stay ordered by raw latency; the raw measured values survive.
        self.assertEqual(frontier_ids(report), ["fast", "light"])
        fast_member = report["groups"][0]["members"][0]
        self.assertEqual(fast_member["latency_us"], 30.0)
        self.assertEqual(fast_member["peak_memory_bytes"], 200_000_000)
        self.assertTrue(fast_member["is_latency_best"])
        self.assertFalse(report["groups"][0]["members"][1]["is_latency_best"])

    def test_energy_axis_adds_a_third_tradesurface(self) -> None:
        quick = entry("e-quick", latency_us=30.0, energy_joules_per_op=0.012, energy_scope="device")
        sippier = entry("e-green", latency_us=33.0, energy_joules_per_op=0.004, energy_scope="device")
        waste = entry("e-waste", latency_us=34.0, energy_joules_per_op=0.020, energy_scope="device")
        report = ci_bot.compute_pareto_report([quick, sippier, waste])
        self.assertEqual(sorted(frontier_ids(report)), ["e-green", "e-quick"])
        self.assertEqual(report["groups"][0]["dominated_ids"], ["e-waste"])
        self.assertIn("energy_joules_per_op[device]", report["groups"][0]["axes"])


class TestComparabilityGuards(unittest.TestCase):
    def test_missing_axis_never_becomes_a_zero_cost(self) -> None:
        latency_only = entry("lat-only", latency_us=30.0)
        measured = entry("full", latency_us=33.0, peak_memory_bytes=150_000_000)
        # An explicit None measurement stays absent: it is never a zero-byte champion.
        none_mem = entry("none-mem", latency_us=50.0, peak_memory_bytes=None)
        report = ci_bot.compute_pareto_report([latency_only, measured, none_mem])
        by_axis = {tuple(g["axes"]): g for g in report["groups"]}
        # Different measured axes => different classes; none_mem never joins the
        # measured class to dominate it with an inferred zero.
        self.assertEqual(report["stats"]["comparable_groups"], 2)
        lat_group = by_axis[("latency_us",)]
        self.assertEqual([m["id"] for m in lat_group["members"]], ["lat-only"])
        self.assertEqual(lat_group["dominated_ids"], ["none-mem"])
        for member in lat_group["members"]:
            self.assertNotIn("peak_memory_bytes", member)
        full_group = by_axis[("latency_us", "peak_memory_bytes")]
        self.assertEqual([m["id"] for m in full_group["members"]], ["full"])
        self.assertEqual(report["stats"]["dominated"], 1)  # only the honest latency-only one

    def test_incomparable_hardware_never_dominates(self) -> None:
        spark = entry("hw-spark", latency_us=30.0)
        mi300 = entry("hw-mi300", latency_us=50.0, hardware="MI300X", backend="rocm")
        report = ci_bot.compute_pareto_report([spark, mi300])
        self.assertEqual(report["stats"]["comparable_groups"], 2)
        self.assertEqual(report["stats"]["dominated"], 0)
        for group in report["groups"]:
            self.assertEqual(len(group["members"]), 1)
            self.assertEqual(group["dominated_ids"], [])

    def test_different_geometry_is_invalid_parity(self) -> None:
        same = entry("geo-a")
        other_shape = entry("geo-b", latency_us=30.0, geometry={"M": 1, "K": 4096, "N": 8192, "group_size": 16})
        report = ci_bot.compute_pareto_report([same, other_shape])
        self.assertEqual(report["stats"]["comparable_groups"], 2)
        self.assertEqual(report["stats"]["dominated"], 0)

    def test_different_data_contract_is_invalid_parity(self) -> None:
        v1 = entry("c-v1")
        v2 = entry("c-v2", latency_us=30.0, data_contract="nvfp4/group16/rowmajor-v2")
        report = ci_bot.compute_pareto_report([v1, v2])
        self.assertEqual(report["stats"]["comparable_groups"], 2)
        self.assertEqual(report["stats"]["dominated"], 0)

    def test_different_algorithm_never_compares(self) -> None:
        k1 = entry("k1", latency_us=30.0)
        k2 = entry(
            "k2",
            latency_us=35.0,
            algo="gemm/other_kernel",
            challenge="other_kernel",
        )
        report = ci_bot.compute_pareto_report([k1, k2])
        self.assertEqual(report["stats"]["comparable_groups"], 2)

    def test_energy_scope_is_part_of_the_measured_axis(self) -> None:
        device = entry("sc-dev", latency_us=30.0, energy_joules_per_op=0.01, energy_scope="device")
        system = entry("sc-sys", latency_us=40.0, energy_joules_per_op=0.05, energy_scope="system")
        report = ci_bot.compute_pareto_report([device, system])
        # Even though the device numbers dominate, the counters measure different things.
        self.assertEqual(report["stats"]["comparable_groups"], 2)
        self.assertEqual(report["stats"]["dominated"], 0)


class TestCertification(unittest.TestCase):
    def test_no_retroactive_certification_without_tier(self) -> None:
        # Even a measured zero error must not be promoted after the fact.
        untiered = entry(
            "no-tier", latency_us=30.0, peak_memory_bytes=100_000_000,
            correctness_tier=None, max_abs_err=0.0, rel_l2=0.0,
        )
        report = ci_bot.compute_pareto_report([untiered, entry("t-ok")])
        self.assertEqual(frontier_ids(report), ["t-ok"])
        reason = excluded_map(report)["no-tier"]
        self.assertIn("retroactive", reason)
        self.assertNotIn("max_abs_err", report["groups"][0]["members"][0])

    def test_approximate_or_failed_results_are_never_certified(self) -> None:
        cases = {
            "tier-approx": entry("tier-approx", correctness_tier="approximate"),
            "tier-bounded": entry("tier-bounded", correctness_tier="bounded"),
            "failed-run": entry("failed-run", passed=False),
        }
        report = ci_bot.compute_pareto_report(list(cases.values()) + [entry("t-ok")])
        self.assertEqual(frontier_ids(report), ["t-ok"])
        reasons = excluded_map(report)
        self.assertIn("not a lossless tier", reasons["tier-approx"])
        self.assertIn("not a lossless tier", reasons["tier-bounded"])
        self.assertIn("failed or skipped", reasons["failed-run"])

    def test_unmeasured_latency_is_excluded_not_zero(self) -> None:
        missing = entry("no-lat", latency_us=None)
        negative = entry("neg-lat", latency_us=-5.0)
        report = ci_bot.compute_pareto_report([missing, negative, entry("t-ok")])
        reasons = excluded_map(report)
        self.assertIn("latency", reasons["no-lat"])
        self.assertIn("latency", reasons["neg-lat"])
        self.assertEqual(frontier_ids(report), ["t-ok"])

    def test_non_positive_optional_measurements_are_rejected(self) -> None:
        zero_mem = entry("zero-mem", latency_us=30.0, peak_memory_bytes=0)
        zero_energy = entry("zero-j", latency_us=30.0, energy_joules_per_op=0.0)
        report = ci_bot.compute_pareto_report([zero_mem, zero_energy, entry("t-ok")])
        reasons = excluded_map(report)
        self.assertIn("non-positive", reasons["zero-mem"])
        self.assertIn("non-positive", reasons["zero-j"])
        self.assertEqual(frontier_ids(report), ["t-ok"])

    def test_missing_parity_evidence_is_excluded(self) -> None:
        no_geo = entry("no-geo", correctness_tier="lossless", geometry=None, bench_shape=None)
        no_contract = entry("no-contract", data_contract=None)
        report = ci_bot.compute_pareto_report([no_geo, no_contract, entry("t-ok")])
        reasons = excluded_map(report)
        self.assertIn("geometry", reasons["no-geo"])
        self.assertIn("data contract", reasons["no-contract"])

    def test_bench_shape_counts_as_workload_parity(self) -> None:
        shape = {"M": 1, "K": 4096, "N": 14336, "group_size": 16}
        shaped = entry("shape-a", geometry=None, bench_shape=shape)
        twin = entry("shape-b", latency_us=30.0, geometry=None, bench_shape=shape)
        report = ci_bot.compute_pareto_report([shaped, twin])
        # Same workload recorded via bench_shape: they compare, and the slower
        # twin is dominated on the single measured axis.
        self.assertEqual(report["stats"]["comparable_groups"], 1)
        self.assertEqual(frontier_ids(report), ["shape-b"])
        self.assertEqual(report["groups"][0]["dominated_ids"], ["shape-a"])
        self.assertEqual(report["groups"][0]["bench_shape"]["K"], 4096)


class TestChampionPreservation(unittest.TestCase):
    def test_report_does_not_mutate_submissions_or_the_champion_flag(self) -> None:
        subs = [
            entry("champ", latency_us=50.0, peak_memory_bytes=80_000_000, is_champion=True),
            entry("challenger", latency_us=30.0, peak_memory_bytes=160_000_000, is_champion=False),
        ]
        before = copy.deepcopy(subs)
        report = ci_bot.compute_pareto_report(subs)
        self.assertEqual(subs, before)
        champ_entries = [s for s in subs if s.get("is_champion")]
        self.assertEqual([e["id"] for e in champ_entries], ["champ"])
        # The frontier keeps the ordinary latency champion untouched and merely
        # annotates which frontier member is fastest; it never rewrites flags.
        fastest = next(m for m in report["groups"][0]["members"] if m["is_latency_best"])
        self.assertEqual(fastest["id"], "challenger")
        champ_member = next(m for m in report["groups"][0]["members"] if m["id"] == "champ")
        self.assertTrue(champ_member["is_champion"])
        self.assertFalse(champ_member["is_latency_best"])

    def test_provenance_and_raw_values_survive_the_report(self) -> None:
        report = ci_bot.compute_pareto_report([entry("keep-me", latency_us=41.7)])
        member = report["groups"][0]["members"][0]
        self.assertEqual(member["pr_url"], "https://github.com/Olyno/kernel-arena/pull/keep-me")
        self.assertEqual(member["contributor"], "@tester")
        self.assertEqual(member["latency_us"], 41.7)
        self.assertEqual(member["correctness_tier"], "lossless")
        self.assertEqual(report["schema"], ci_bot.PARETO_SCHEMA)


class TestLeaderboardIntegration(unittest.TestCase):
    def _paths(self, tmp: Path) -> tuple[Path, Path, Path]:
        subs = tmp / "submissions.json"
        hist = tmp / "history.json"
        pareto = tmp / "pareto.json"
        subs.write_text(json.dumps([]) + "\n", encoding="utf-8")
        hist.write_text(json.dumps([]) + "\n", encoding="utf-8")
        return subs, hist, pareto

    def _bench_result(self, **extra: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "algo": "gemm/demo_kernel",
            "challenge": "demo_kernel",
            "category": "gemm",
            "priority": "sm121_priority",
            "backend": "cuda_sm121",
            "hardware": "SM121 (DGX Spark GB10)",
            "passed": True,
            "verdict": "NEW_CHAMPION",
            "projected_latency_us": 38.0,
            "throughput": "400 GB/s",
            "speedup_x": 1.4,
            "gain_label": "+40.0% faster",
            "max_abs_err": 0.0,
            "rel_l2": 0.0,
            "exec_mode": "cuda_runner",
        }
        base.update({k: v for k, v in extra.items() if v is not None})
        return base

    def test_optional_measurements_are_carried_verbatim_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            subs, hist, pareto = self._paths(tmp)
            ci_bot.apply_leaderboard_update(
                results=[
                    self._bench_result(
                        peak_memory_bytes=68_157_440,
                        energy_joules_per_op=0.0015,
                        correctness_tier="lossless",
                        data_contract="nvfp4/group16/rowmajor-v1",
                        geometry={"M": 1, "K": 4096, "N": 14336, "group_size": 16},
                        energy={"scope": "device", "status": "ok"},
                    )
                ],
                submissions_path=subs,
                history_path=hist,
                strict_lineage=False,
            )
            stored = json.loads(subs.read_text(encoding="utf-8"))[0]
            self.assertEqual(stored["peak_memory_bytes"], 68_157_440)
            self.assertEqual(stored["energy_joules_per_op"], 0.0015)
            self.assertEqual(stored["energy_scope"], "device")
            self.assertEqual(stored["correctness_tier"], "lossless")
            self.assertEqual(stored["data_contract"], "nvfp4/group16/rowmajor-v1")

            stats = ci_bot.apply_pareto_update(subs, pareto)
            report = json.loads(pareto.read_text(encoding="utf-8"))
            self.assertEqual(stats["frontier_members"], 1)
            member = report["groups"][0]["members"][0]
            self.assertEqual(member["peak_memory_bytes"], 68_157_440)
            self.assertEqual(member["energy_scope"], "device")

    def test_absent_measurements_stay_absent_and_uncomparable(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            subs, hist, pareto = self._paths(tmp)
            ci_bot.apply_leaderboard_update(
                results=[self._bench_result(peak_memory_bytes=None,
                                            energy_joules_per_op=None)],
                submissions_path=subs,
                history_path=hist,
                strict_lineage=False,
            )
            stored = json.loads(subs.read_text(encoding="utf-8"))[0]
            for key in ("peak_memory_bytes", "energy_joules_per_op", "energy_scope",
                        "correctness_tier", "data_contract", "geometry"):
                self.assertNotIn(key, stored)
            report_stats = ci_bot.apply_pareto_update(subs, pareto)
            # Pre-existing-style entries (no tier, no parity) are never certified.
            self.assertEqual(report_stats["frontier_members"], 0)
            self.assertEqual(report_stats["excluded"], 1)

    def test_pareto_only_cli_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            subs, _hist, pareto = self._paths(tmp)
            subs.write_text(
                json.dumps(
                    [
                        entry("a", peak_memory_bytes=100_000_000),
                        entry("b", latency_us=30.0, peak_memory_bytes=200_000_000),
                        entry("u", correctness_tier=None),
                    ]
                ),
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                rc = ci_bot.main(
                    ["--pareto-only", "--submissions", str(subs), "--pareto-out", str(pareto)]
                )
                self.assertEqual(rc, 0)
                first = pareto.read_text(encoding="utf-8")
                ci_bot.main(
                    ["--pareto-only", "--submissions", str(subs), "--pareto-out", str(pareto)]
                )
            self.assertEqual(first, pareto.read_text(encoding="utf-8"))
            report = json.loads(first)
            self.assertEqual(sorted(m["id"] for g in report["groups"] for m in g["members"]),
                             ["a", "b"])
            self.assertIn("retroactive", excluded_map(report)["u"])

    def test_compute_pareto_report_is_pure_and_deterministic(self) -> None:
        subs = [entry("x"), entry("y", latency_us=30.0), entry("z", hardware="MI300X")]
        first = ci_bot.compute_pareto_report(copy.deepcopy(subs))
        second = ci_bot.compute_pareto_report(copy.deepcopy(subs))
        self.assertEqual(json.dumps(first, sort_keys=False), json.dumps(second, sort_keys=False))


if __name__ == "__main__":
    unittest.main()
