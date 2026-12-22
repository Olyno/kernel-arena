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

## Option B: Add a new algorithm (3 commands)

```bash
# 1. Scaffold, auto-register in challenges.json, and verify the CPU oracle
python3 scripts/arena.py add \
  --category attention \
  --id zen_qsa \
  --title "Zen QSA Attention" \
  --route attention/qsa_decode \
  --priority sm121_priority \
  --backends cuda_sm121 rocm

# 2. Fill in shapes/tolerances/c_abi in spec.json, CPU oracle, and GPU kernel,
#    then benchmark and record the baseline in one command:
python3 scripts/arena.py bench attention/zen_qsa --backend cuda_sm121 --record

# 3. Compare against other variants on the same route (or any list of algorithms):
python3 scripts/arena.py compare attention/zen_qsa
```

`--route` is optional and groups variants onto an existing canonical leaderboard page.
Use `python3 scripts/arena.py sync` to reconcile `src/data/challenges.json` after
editing `spec.json`, and `python3 scripts/arena.py doctor` to verify layout, catalog
sync, and SM121 baseline coverage. `scripts/new_algorithm.py` remains available and
also auto-registers by default (`--no-register` opts out).

Everything the arena scores lives inside this repository: a scaffolded algorithm gets a CPU
oracle plus one champion file per requested backend under `backends/<backend>/`, and sync,
verification, and scoring never read anything outside the checkout.
