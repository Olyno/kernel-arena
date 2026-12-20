# Contributor Guide: Adding & Beating Arena Algorithms

Kernel Arena keeps one champion kernel per backend for every algorithm, plus a CPU C99
reference oracle. Two things you can do here: **beat an existing champion** with one
submission file, or **add a new algorithm** end to end.

The full lifecycle for any contribution:

1. **Write a kernel-language challenger.** Allowed extensions: `.cu`, `.cuh`, `.c`,
   `.hip`, `.metal`, `.hpp`, `.comp`. Python (`.py`) submissions are rejected by the CI
   gate, always and without exceptions.
2. **Verify head-to-head locally** with `scripts/bench.py`: it compiles the challenger
   and the current champion with native toolchains (`gcc -O3` for C99,
   `nvcc -O3 --use_fast_math -arch=sm_121a` for SM121 with zero PTX register-spill
   enforcement, `hipcc` for ROCm), checks numerical tolerances and zero NaN/Inf against
   `backends/cpu/champion.c`, and reports the measured speedup (`+X.X% faster`).
3. **Open a PR.** `.github/workflows/arena-ci.yml` re-runs the unit tests and sync-check,
   benchmarks the changed submission, posts a verification report on the PR via
   `scripts/ci_bot.py`, and rebuilds the leaderboard site.
4. **Promotion.** A challenger that passes tolerances (with zero PTX spills on GPU
   targets) and reproduces a clean positive gain (`>= 1.001x`, i.e. more than +0.1%,
   with no regressions) is flagged `NEW_CHAMPION` and replaces `champion.<ext>` on
   merge. Maintainers promote; CI never edits champion files by itself.

---

## Option A: Submit a challenger to beat a champion

1. Copy the backend champion into the submission drop zone:

   ```bash
   mkdir -p submissions/gemm/nvfp4_gemv/cuda_sm121/my_handle
   cp algorithms/gemm/nvfp4_gemv/backends/cuda_sm121/champion.cu \
     submissions/gemm/nvfp4_gemv/cuda_sm121/my_handle/submission.cu
   ```

2. Benchmark it head-to-head locally (CPU needs only gcc/clang):

   ```bash
   python3 scripts/bench.py \
     --algo gemm/nvfp4_gemv \
     --submission submissions/gemm/nvfp4_gemv/cpu/my_handle/submission.c \
     --backend cpu \
     --hardware Zen5 \
     --strict
   ```

3. Open a PR containing the submission file. Nothing else is required - the CI report
   shows the verdict, latency, throughput, and gain vs the current champion.

## Option B: Scope a new algorithm

```bash
python3 scripts/new_algorithm.py \
  --category attention \
  --id zen_qsa \
  --title "Zen QSA Attention" \
  --priority sm121_priority \
  --backends cuda_sm121 rocm
```

This creates only kernel-language files (`spec.json`, `backends/cpu/champion.c`, plus a
`champion.<ext>` per requested backend) - zero Python templates. Then:

1. Define the geometry in `spec.json`: `shapes` (target + verify), `tolerances`,
   `c_abi` argument list, `target_backends`.
2. Implement the CPU oracle (`backends/cpu/champion.c`) first - it is the ground truth
   every backend is verified against - then the GPU champions.
3. Register a card in `src/data/challenges.json` so the leaderboard shows it.
4. Validate: `python3 scripts/bench.py --sync-check` and
   `python3 -m unittest discover -s tests -v`.

`engine_sources` in `spec.json` is optional bookkeeping metadata pointing at files in a
downstream project; the arena never syncs from it, and standalone clones skip its path
resolution entirely.
