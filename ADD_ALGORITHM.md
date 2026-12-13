# Arena-First Kernel Workflow & Contributor Guide

Kernel Arena is the **gatekeeper** for every kernel entering the engine across all 9 categories (`gemm`, `moe`, `attention`, `recurrence`, `norms`, `sampling`, `quantization`, `spec`, `vision_media`) and hardware backends (`cuda_sm121`, `cuda`, `rocm`, `metal`, `sycl`, `cpu`).

## The 4-Step Arena-First Lifecycle

1. **Existing Engine Algo Sync:**
   Every algorithm under `algorithms/<category>/<algo_id>/` declares `"engine_sources"` in `spec.json` pointing to its exact engine files and keeps standalone kernel-language champions (`backends/<backend>/champion.<ext>`).
2. **New / Better Algo in Arena:**
   Scope a new candidate with `scripts/new_algorithm.py` or copy an existing backend champion into `submissions/<category>/<algo_id>/<backend>/<handle>/submission.<ext>`.
   - **Kernel Languages Only:** Allowed extensions are `.cu`, `.cuh`, `.c`, `.hip`, `.metal`, `.hpp`, `.comp`. Python (`.py`) submissions are rejected.
3. **Head-to-Head Benchmark vs Current Best:**
   `scripts/bench.py` compiles both the current arena champion (`backends/<backend>/champion.<ext>`) and the challenger using native toolchains (`gcc -O3` for C99, `nvcc -O3 --use_fast_math -arch=sm_121a -Xptxas -v` for SM121 with 0-spill enforcement when `NIE_STRICT_PTX=1`, `hipcc` for ROCm), verifies numerical tolerances + zero NaN/Inf against `backends/cpu/champion.c`, and reports head-to-head speedup (`+X.X% faster`).
4. **Engine Integration:**
   Every challenger that passes tolerances with `0` PTX spills and reproduces any clean positive gain (`>= 1.001x` / `> +0.1%`, zero regressions or cons — zero-con free gains like `+0.7%` are promoted) is promoted into `champion.<ext>` and integrated into the engine.

---

## Option A: Submit a Challenger to Beat a Champion

1. **Copy the backend champion** into `submissions/<category>/<algo_id>/<backend>/<handle>/`:

   ```bash
   mkdir -p submissions/gemm/nvfp4_gemv/cuda_sm121/my_handle
   cp algorithms/gemm/nvfp4_gemv/backends/cuda_sm121/champion.cu \
     submissions/gemm/nvfp4_gemv/cuda_sm121/my_handle/submission.cu
   ```

2. **Benchmark head-to-head locally:**

   ```bash
   python3 scripts/bench.py \
     --algo gemm/nvfp4_gemv \
     --submission submissions/gemm/nvfp4_gemv/cpu/my_handle/submission.c \
     --backend cpu \
     --hardware Zen5 \
     --strict
   ```

3. **Open a PR:** `.github/workflows/arena-ci.yml` runs `python3 -m unittest discover -s tests -v`, `python3 scripts/bench.py --sync-check`, benchmarks changed submissions, posts the PR report via `scripts/ci_bot.py`, and rebuilds the Astro leaderboard.

---

## Option B: Scope a New Algorithm

```bash
python3 scripts/new_algorithm.py \
  --category attention \
  --id zen_qsa \
  --title "Zen QSA Attention" \
  --priority sm121_priority \
  --backends cuda_sm121 rocm
```

This creates ONLY kernel-language files (`spec.json`, `backends/cpu/champion.c`, plus the requested backend `champion.<ext>` files) — zero Python templates. Register the card in `src/data/challenges.json`, verify `python3 scripts/bench.py --sync-check`, and run `python3 -m unittest discover -s tests -v`.
