"""CPU timing-hygiene tests for the compiled C runner in scripts/bench.py.

The timed interval must contain only the native call: output conversion into an
independent Python copy happens after timing ends. These tests pin the resulting
ownership contract (no stale buffer aliasing, independent oracle/candidate results,
correctness through measure_median_us and the compile cache) and verify that the
wrapper overhead stays negligible on both small and large declared outputs.
"""

from __future__ import annotations

import array
import ctypes
import shutil
import subprocess
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from typing import Any

ARENA_ROOT = Path(__file__).resolve().parent.parent
import sys

sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402

C_KERNEL_SRC = """
#include <stddef.h>

void cpu_timing_scale_run(int n, float scale, const float* x, float* out) {
    for (int i = 0; i < n; i++) {
        out[i] = x[i] * scale;
    }
}
"""

C_ABIS = {
    "symbol": "cpu_timing_scale_run",
    "args": [
        {"name": "n", "type": "int"},
        {"name": "scale", "type": "float"},
        {"name": "x", "type": "float*", "len_expr": "n"},
        {"name": "out", "type": "float*", "role": "output", "len_expr": "out_len"},
    ],
}

N_ELEMS = 8
SMALL_OUT_LEN = N_ELEMS
LARGE_OUT_LEN = 1 << 18  # 1 MiB of float32 output storage


def make_spec() -> dict[str, Any]:
    return {
        "id": "cpu_timing_scale",
        "c_abi": dict(C_ABIS),
        "shapes": {"verify": {"n": N_ELEMS, "out_len": SMALL_OUT_LEN}},
        "seed": 7,
        "tolerances": {"max_abs_err": 1e-6, "rel_l2": 1e-6},
    }


def make_inputs(scale: float = 2.0, out_len: int = SMALL_OUT_LEN) -> dict[str, Any]:
    return {
        "n": N_ELEMS,
        "scale": scale,
        "x": [float(i + 1) for i in range(N_ELEMS)],
        "out_len": out_len,
    }


def set_input_vector(prepared: tuple[list[Any], int], arg_idx: int, values: list[float]) -> None:
    """Overwrite the ctypes input buffer in place (simulates work between runs)."""
    arr = array.array("f", values)
    ctypes.memmove(prepared[0][arg_idx], arr.buffer_info()[0], len(values) * 4)


@unittest.skipUnless(shutil.which("gcc") or shutil.which("clang"), "no C compiler on host")
class CpuDeferredTimingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp_root = Path(cls._tmp.name)
        cls.c_path = cls.tmp_root / "cpu_timing_scale.c"
        cls.c_path.write_text(C_KERNEL_SRC, encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def compile_runner(self, tag: str, tmp_dir: Path, cache_dir: Path | None = None):
        return bench.compile_c_runner(
            "cpu_timing_scale", make_spec(), self.c_path, tmp_dir, tag=tag, cache_dir=cache_dir
        )

    def test_repeated_runs_with_changing_outputs_materialize_independently(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prep, run_c = self.compile_runner("vary", Path(td))
            prepared = prep(make_inputs(scale=2.0))

            first = run_c(prepared).materialize()
            changed = [float(100 + i) for i in range(N_ELEMS)]
            set_input_vector(prepared, 2, changed)
            second = run_c(prepared).materialize()

            self.assertEqual(list(first), [float(v * 2.0) for v in range(1, N_ELEMS + 1)])
            self.assertEqual(list(second), [v * 2.0 for v in changed])
            self.assertIsNot(first, second)
            # Mutating a returned copy must not touch the other result (no aliasing).
            first[0] = -98765.4321
            self.assertEqual(second[0], changed[0] * 2.0)

    def test_prepared_output_buffer_is_reused_across_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prep, run_c = self.compile_runner("reuse", Path(td))
            prepared = prep(make_inputs())
            out_addr = ctypes.addressof(prepared[0][prepared[1]])
            run_c(prepared).materialize()
            run_c(prepared).materialize()
            self.assertEqual(out_addr, ctypes.addressof(prepared[0][prepared[1]]))
            result = run_c(prepared)
            self.assertIsInstance(result, bench.DeferredF32Result)

    def test_oracle_and_candidate_results_own_their_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            oracle_prep, oracle_run = self.compile_runner("oracle", tdp)
            cand_prep, cand_run = self.compile_runner("cand", tdp)
            inputs = make_inputs()
            oracle_prepared = oracle_prep(inputs)
            cand_prepared = cand_prep(inputs)

            # Separate runners must own separate native output buffers.
            oracle_buf_addr = ctypes.addressof(oracle_prepared[0][oracle_prepared[1]])
            cand_buf_addr = ctypes.addressof(cand_prepared[0][cand_prepared[1]])
            self.assertNotEqual(oracle_buf_addr, cand_buf_addr)

            oracle_res = oracle_run(oracle_prepared)
            cand_res = cand_run(cand_prepared)
            oracle_copy = oracle_res.materialize()
            cand_copy = cand_res.materialize()

            finite_ok, max_abs, rel_l2, reason = bench.compute_errors(cand_copy, oracle_copy)
            self.assertTrue(finite_ok, reason)
            self.assertEqual(max_abs, 0.0)
            self.assertEqual(rel_l2, 0.0)

            # Mutating the oracle-side result must not mutate the candidate result.
            oracle_copy[0] = 12345.6789
            oracle_copy[-1] = -12345.6789
            self.assertEqual(cand_copy[0], 2.0)
            self.assertEqual(cand_copy[-1], float(N_ELEMS) * 2.0)
            # ... and must not leak back into the native output buffer on the next run.
            self.assertEqual(list(oracle_run(oracle_prepared).materialize()), [float(v * 2.0) for v in range(1, N_ELEMS + 1)])

    def test_handles_stay_sequence_and_buffer_transparent(self) -> None:
        """Existing consumers iterate, numpy-convert and memoryview raw run results."""
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            prep, run_c = self.compile_runner("transp", Path(td))
            prepared = prep(make_inputs())
            handle = run_c(prepared)
            expected = [float(v * 2.0) for v in range(1, N_ELEMS + 1)]

            self.assertEqual(len(handle), N_ELEMS)
            self.assertEqual([float(v) for v in handle], expected)
            self.assertEqual(float(handle[3]), expected[3])
            finite_ok, max_abs, _, _ = bench.compute_errors(handle, handle.materialize())
            self.assertTrue(finite_ok)
            self.assertEqual(max_abs, 0.0)
            np_from_handle = np.asarray(handle, dtype=np.float64)
            self.assertEqual(np_from_handle.tolist(), expected)
            with tempfile.TemporaryDirectory() as td2:
                other_prep, other_run = self.compile_runner("transp_ref", Path(td2))
                bitwise_equal = memoryview(handle).cast("B") == memoryview(other_run(other_prep(make_inputs()))).cast("B")
                self.assertTrue(bitwise_equal)

    def test_measure_median_us_materializes_after_timing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prep, run_c = self.compile_runner("median", Path(td))
            prepared = prep(make_inputs())
            median_us, out = bench.measure_median_us(run_c, prepared, warmup=2, iters=5)
            self.assertGreater(median_us, 0.0)
            self.assertIsInstance(out, list)
            self.assertEqual(out, [float(v * 2.0) for v in range(1, N_ELEMS + 1)])

    def test_cached_compile_still_returns_correct_results(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cache_dir = tdp / "cache"
            first_prep, first_run = self.compile_runner("cached", tdp, cache_dir=cache_dir)
            second_prep, second_run = self.compile_runner("cached", tdp, cache_dir=cache_dir)
            so_files = sorted((cache_dir / "cpu").glob("*.so"))
            self.assertEqual(len(so_files), 1, "second compile must reuse the cached .so")

            inputs = make_inputs()
            _, out = bench.measure_median_us(first_run, first_prep(inputs), warmup=1, iters=3)
            cached_us, cached_out = bench.measure_median_us(second_run, second_prep(inputs), warmup=1, iters=3)
            self.assertGreater(cached_us, 0.0)
            self.assertEqual(cached_out, out)
            # A later call on the same cache dir still sees a correct, independent copy.
            again = second_run(second_prep(make_inputs(scale=0.5))).materialize()
            self.assertEqual(list(again), [float(v * 0.5) for v in range(1, N_ELEMS + 1)])

    def test_timed_call_allocates_no_output_copy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prep, run_c = self.compile_runner("alloc", Path(td))
            prepared = prep(make_inputs(out_len=LARGE_OUT_LEN))
            out_bytes = LARGE_OUT_LEN * 4

            handle = run_c(prepared)  # warm code paths
            handle.materialize()
            tracemalloc.start(1)
            try:
                tracemalloc.reset_peak()
                for _ in range(16):
                    run_c(prepared)
                peak_timed = tracemalloc.get_traced_memory()[1]
                tracemalloc.reset_peak()
                for _ in range(4):
                    run_c(prepared).materialize()
                peak_materialized = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()

            # The timed call may allocate a tiny handle, never an output-sized copy.
            self.assertLess(peak_timed, out_bytes // 8)
            # Materializing the result does allocate the output-sized Python copy.
            self.assertGreaterEqual(peak_materialized, out_bytes // 2)

    def test_wrapper_overhead_is_output_size_independent(self) -> None:
        symbol = C_ABIS["symbol"]

        def raw_native(so_path: Path):
            lib = ctypes.CDLL(str(so_path))
            fn = getattr(lib, symbol)
            fn.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
            fn.restype = None
            return fn

        def raw_copy(prepared: tuple[list[Any], int]) -> array.array:
            arr = array.array("f")
            arr.frombytes(memoryview(prepared[0][prepared[1]]).cast("B"))
            return arr

        for out_len in (SMALL_OUT_LEN, LARGE_OUT_LEN):
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                prep, run_c = self.compile_runner(f"ovh{out_len}", tdp)
                prepared = prep(make_inputs(out_len=out_len))
                fn = raw_native(tdp / f"cpu_timing_scale_ovh{out_len}.so")

                native_us, _ = bench.measure_median_us(lambda p: (fn(*p[0]), ())[1], prepared, warmup=3, iters=15)
                wrapper_us, out = bench.measure_median_us(run_c, prepared, warmup=3, iters=15)
                legacy_us, _ = bench.measure_median_us(
                    lambda p: (fn(*p[0]), raw_copy(p))[1], prepared, warmup=3, iters=15
                )
                self.assertGreater(wrapper_us, 0.0)
                self.assertEqual(out[:N_ELEMS], [float(v * 2.0) for v in range(1, N_ELEMS + 1)])
                # Wrapper adds only handle construction to the native call.
                self.assertLessEqual(wrapper_us, native_us * 2.0 + 3.0)
                if out_len == LARGE_OUT_LEN:
                    # Timed cost must not scale with the declared output size:
                    # the wrapper must stay far below the old per-iteration-copy cost.
                    self.assertLess(wrapper_us, legacy_us * 0.5)


if __name__ == "__main__":
    unittest.main()
