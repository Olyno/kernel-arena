"""Bit-for-bit differential tests and interleaved latency benchmark for the
single-pass bounded-heap CPU Top-K sampler challenger against the frozen C99
oracle for sampling/fused_sampler.

Both sources are compiled with identical flags (`-O3 -std=c99 -shared -fPIC
-lm`) and their `fused_sampler_run` outputs are compared as raw float32 bit
patterns (memcmp semantics) across ties, sorted / reverse-sorted inputs,
K in {1, 8, 50, 64}, odd vocabulary widths, nonpositive temperatures and both
the verify (4x256, K=8) and target (8x151936, K=50) shapes. A static check
asserts the challenger performs no heap allocation (no malloc/calloc/realloc)
and the benchmark reports median/p95 us/call and us/row for both builds.
"""

from __future__ import annotations

import ctypes
import math
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from array import array
from pathlib import Path
from typing import Any, Callable

ARENA_ROOT = Path(__file__).resolve().parent.parent
ORACLE_C = ARENA_ROOT / "algorithms" / "sampling" / "fused_sampler" / "backends" / "cpu" / "champion.c"
CHALLENGER_C = ARENA_ROOT / "submissions" / "sampling" / "fused_sampler" / "cpu" / "cpu_topk" / "challenger.c"

COMPILE_FLAGS = ["-O3", "-std=c99", "-shared", "-fPIC"]
FORBIDDEN_ALLOCS = ("malloc", "calloc", "realloc")

# shapes.verify / shapes.target from algorithms/sampling/fused_sampler/spec.json
VERIFY_SHAPE = {"rows": 4, "vocab": 256, "top_k": 8, "temp": 0.8}
TARGET_SHAPE = {"rows": 8, "vocab": 151936, "top_k": 50, "temp": 0.8}
SEED = 4216
LOGIT_STEP = 0.002


def c_compiler() -> str | None:
    return shutil.which("gcc") or shutil.which("clang")


class _Lib:
    """ctypes handle for one compiled fused_sampler_run shared object."""

    def __init__(self, label: str, source: Path, out_dir: Path) -> None:
        compiler = c_compiler()
        assert compiler is not None
        so_path = out_dir / f"fused_sampler_{label}.so"
        # Identical flag vector for oracle and challenger.
        cmd = [compiler, *COMPILE_FLAGS, str(source), "-lm", "-o", str(so_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"compilation failed for {source}:\n{proc.stderr}")
        lib = ctypes.CDLL(str(so_path))
        fn = getattr(lib, "fused_sampler_run")
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        fn.restype = None
        self.label = label
        self.fn = fn
        self._keepalive: list[tuple[Any, Any]] = []

    def bind(self, rows: int, vocab: int, top_k: int, temp: float, logits: array) -> tuple[Callable[[], None], Any]:
        """Prebuild the ctypes buffers once; the returned callable is benchmark-safe."""
        buf = (ctypes.c_float * len(logits)).from_buffer(logits)
        self._keepalive.append((logits, buf))  # keep the backing array alive
        out = (ctypes.c_float * (rows * 2))()
        fn = self.fn

        def call() -> None:
            fn(rows, vocab, top_k, temp, buf, out)

        return call, out

    def run_bits(self, rows: int, vocab: int, top_k: int, temp: float, logits: array) -> bytes:
        call, out = self.bind(rows, vocab, top_k, temp, logits)
        call()
        return memoryview(out).tobytes()


def to_f32(values: list[float]) -> array:
    return array("f", values)


def float32_bytes_label(raw: bytes) -> list[float]:
    out = array("f")
    out.frombytes(raw)
    return list(out)


def pattern_values(kind: str, rows: int, vocab: int) -> list[float]:
    vals: list[float] = []
    for r in range(rows):
        for v in range(vocab):
            if kind == "ties":
                x = 0.5
            elif kind == "ascending":
                x = v * 0.002 + r * 0.0001
            elif kind == "descending":
                x = (vocab - 1 - v) * 0.002 + r * 0.0001
            elif kind == "tie_grid":
                x = (v % 7) * 0.125
            elif kind == "max_dup":
                # Equal maxima at both row ends; strict interior below them.
                x = 9.5 if v in (0, vocab - 1) else v * 0.001 - 3.0
            else:
                raise AssertionError(f"unknown pattern {kind}")
            vals.append(x)
    return vals


def distinct_logits(rows: int, vocab: int, seed: int = SEED) -> list[float]:
    """Mirror the arena's distinct_logits init (rng.sample of scaled integers)."""
    rng = random.Random(seed)
    half_span = max(4000, vocab)
    arr: list[float] = []
    for _ in range(rows):
        picks = rng.sample(range(-half_span, half_span + 1), vocab)
        arr.extend(round(p * LOGIT_STEP, 6) for p in picks)
    return arr


def percentile(samples: list[float], frac: float) -> float:
    srt = sorted(samples)
    return srt[max(0, math.ceil(frac * len(srt)) - 1)]


@unittest.skipUnless(c_compiler() is not None, "no C compiler on host")
class CpuTopKChallengerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cpu_topk_")
        out_dir = Path(cls._tmp.name)
        cls.oracle = _Lib("oracle", ORACLE_C, out_dir)
        cls.challenger = _Lib("cpu_topk", CHALLENGER_C, out_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def assert_bit_identical(
        self, rows: int, vocab: int, top_k: int, temp: float, logits: array, label: str
    ) -> list[float]:
        o_bits = self.oracle.run_bits(rows, vocab, top_k, temp, logits)
        c_bits = self.challenger.run_bits(rows, vocab, top_k, temp, logits)
        if o_bits != c_bits:
            o_vals = float32_bytes_label(o_bits)
            c_vals = float32_bytes_label(c_bits)
            first = next(i for i in range(len(o_vals)) if o_bits[4 * i : 4 * i + 4] != c_bits[4 * i : 4 * i + 4])
            self.fail(
                f"bitdiff at {label}: first differing element {first}: "
                f"oracle={o_vals[first]!r} challenger={c_vals[first]!r} "
                f"(rows={rows} vocab={vocab} k={top_k} temp={temp})"
            )
        return float32_bytes_label(o_bits)

    def test_zero_alloc_scratch_is_stack_only(self) -> None:
        src = CHALLENGER_C.read_text(encoding="utf-8")
        for word in FORBIDDEN_ALLOCS:
            self.assertNotIn(word, src, f"challenger source must not reference {word}")

    def test_ties_sorted_widths_temperatures_bitmatch(self) -> None:
        for vocab in (1, 7, 17, 255, 1023):
            for top_k in (1, 8, 50, 64):
                for kind in ("ties", "ascending", "descending", "tie_grid", "max_dup"):
                    for temp in (0.8, 0.0, -1.0, -0.0, 1e-30):
                        rows = 3
                        logits = to_f32(pattern_values(kind, rows, vocab))
                        with self.subTest(vocab=vocab, k=top_k, pattern=kind, temp=temp):
                            self.assert_bit_identical(rows, vocab, top_k, temp, logits, kind)

    def test_semantic_winner_and_tie_order(self) -> None:
        # All-tie row: smallest token ID must win; K equal probabilities split 1/K.
        vals = pattern_values("ties", 1, 255)
        bits = self.assert_bit_identical(1, 255, 8, 0.8, to_f32(vals), "semantic/ties")
        self.assertEqual(bits[0], 0.0)
        self.assertEqual(bits[1], 0.125)

        # Ascending row: winner is the last token; descending (and max_dup with
        # equal ends): smallest ID wins.
        asc = self.assert_bit_identical(1, 255, 8, 0.8, to_f32(pattern_values("ascending", 1, 255)), "semantic/asc")
        self.assertEqual(asc[0], 254.0)
        desc = self.assert_bit_identical(1, 255, 8, 0.8, to_f32(pattern_values("descending", 1, 255)), "semantic/desc")
        self.assertEqual(desc[0], 0.0)
        dup = self.assert_bit_identical(1, 255, 8, 0.8, to_f32(pattern_values("max_dup", 1, 255)), "semantic/dup")
        self.assertEqual(dup[0], 0.0)

    def test_verify_shape_bitmatch(self) -> None:
        s = VERIFY_SHAPE
        logits = to_f32(distinct_logits(s["rows"], s["vocab"]))
        self.assert_bit_identical(s["rows"], s["vocab"], s["top_k"], s["temp"], logits, "shape/verify")

    def test_target_shape_bitmatch(self) -> None:
        s = TARGET_SHAPE
        logits = to_f32(distinct_logits(s["rows"], s["vocab"]))
        self.assert_bit_identical(s["rows"], s["vocab"], s["top_k"], s["temp"], logits, "shape/target")

    def test_interleaved_latency_benchmark(self) -> None:
        report: list[str] = []
        for name, shape, warmup, iters in (
            ("verify 4x256 K=8", VERIFY_SHAPE, 8, 151),
            ("target 8x151936 K=50", TARGET_SHAPE, 2, 11),
        ):
            rows, vocab, top_k, temp = shape["rows"], shape["vocab"], shape["top_k"], shape["temp"]
            logits = to_f32(distinct_logits(rows, vocab))
            # Shared input buffers for both implementations; parity once up front.
            self.assert_bit_identical(rows, vocab, top_k, temp, logits, f"bench/{name}")
            o_call, _ = self.oracle.bind(rows, vocab, top_k, temp, logits)
            c_call, _ = self.challenger.bind(rows, vocab, top_k, temp, logits)
            for _ in range(warmup):
                o_call()
                c_call()
            samples: dict[str, list[float]] = {"oracle": [], "challenger": []}
            for i in range(iters):
                # Alternate order each iteration so clock drift cannot favour one side.
                order = (("oracle", o_call), ("challenger", c_call)) if i % 2 == 0 else (
                    ("challenger", c_call), ("oracle", o_call)
                )
                for tag, call in order:
                    t0 = time.perf_counter_ns()
                    call()
                    t1 = time.perf_counter_ns()
                    samples[tag].append((t1 - t0) / 1000.0)
            lines = [f"[cpu_topk bench] {name}  (iters={iters}, interleaved)"]
            medians: dict[str, float] = {}
            for tag in ("oracle", "challenger"):
                med = statistics.median(samples[tag])
                p95 = percentile(samples[tag], 0.95)
                medians[tag] = med
                lines.append(
                    f"  {tag:>10}: median {med:10.3f} us/call  p95 {p95:10.3f} us/call"
                    f"  | median {med / rows:9.3f} us/row  p95 {p95 / rows:9.3f} us/row"
                )
            lines.append(f"  speedup (median): {medians['oracle'] / max(medians['challenger'], 1e-9):.2f}x")
            report.append("\n".join(lines))
            self.assertLess(
                medians["challenger"], medians["oracle"],
                f"challenger must beat the oracle median on {name}",
            )
        print("\n" + "\n".join(report))


if __name__ == "__main__":
    unittest.main()
