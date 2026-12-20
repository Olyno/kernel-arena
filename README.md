# Kernel Arena

An open, hardware-first kernel optimization arena. Each algorithm has one **champion**
kernel per backend and a C99 reference oracle; anyone can submit a single kernel file
that tries to beat the champion. Every accepted run is verified head-to-head and lands
on the public leaderboard (this repo also builds the Astro site in `src/`).

Backends: **CUDA (SM121 / DGX Spark high-priority tier)**, **CUDA**, **ROCm**, **Metal**,
**SYCL**, **CPU**. Kernel languages only: `.cu`, `.cuh`, `.c`, `.hip`, `.metal`, `.hpp`,
`.comp` - Python submissions are rejected by design.

## Who can contribute

Anyone, **alone, with no AI agent**. The whole workflow is one plain-text kernel file,
one Python script (`scripts/bench.py`), and a pull request - no accounts, SDKs, or
tooling beyond a native compiler (gcc/clang, optionally nvcc/hipcc). The optional
`--model` label in `scripts/ci_bot.py` exists only so contributors who *did* use an AI
assistant can attribute it on the leaderboard; leaving it out is the normal human path.

## Repository layout

```
algorithms/<category>/<algo_id>/
  spec.json                 # geometry, tolerances, backends (see spec.json notes below)
  backends/cpu/champion.c   # C99 reference oracle (ground truth for verification)
  backends/<backend>/champion.<ext>  # current champion per backend
submissions/<category>/<algo_id>/<backend>/<handle>/submission.<ext>  # challenger drop zone
scripts/bench.py            # compile + verify + head-to-head benchmark CLI
scripts/discover.py         # optional: generate candidate variants locally (CPU/launch geometry)
src/                        # leaderboard site (Astro) + published data in src/data/*.json
tests/                      # unit tests: python3 -m unittest discover -s tests
```

Run `python3 scripts/bench.py --list` for the full algorithm inventory (across
`gemm`, `moe`, `attention`, `recurrence`, `norms`, `sampling`, `quantization`,
`spec`, `vision_media`).

## How verification works

`scripts/bench.py` compiles your file and the current champion with the native
toolchain, runs both against the C99 oracle within the tolerances declared in
`spec.json`, checks for NaN/Inf, and measures head-to-head speedup. SM121 GPU builds
are additionally gated on zero PTX register spills. CI re-runs the same checks on every
pull request and posts a verification report on the PR.

## Beat an existing champion (1 file + bench + PR)

```bash
# 1. Copy the champion you want to beat into the submission drop zone
mkdir -p submissions/gemm/nvfp4_gemv/cpu/my_handle
cp algorithms/gemm/nvfp4_gemv/backends/cpu/champion.c \
   submissions/gemm/nvfp4_gemv/cpu/my_handle/submission.c

# 2. Improve it, then verify and benchmark head-to-head
python3 scripts/bench.py \
  --algo gemm/nvfp4_gemv \
  --submission submissions/gemm/nvfp4_gemv/cpu/my_handle/submission.c \
  --backend cpu --hardware Zen5 --strict

# 3. Open a PR with that one file. CI re-verifies it against the same oracle.
```

A run that passes verification with a reproduced speedup (`>= 1.001x` vs the current
champion) is flagged `NEW_CHAMPION` by CI and replaces the champion file on merge.

## Add, benchmark, and compare a new algorithm

```bash
# 1. Scaffold, auto-register in src/data/challenges.json, and CPU-check
python3 scripts/arena.py add \
  --category attention \
  --id zen_qsa \
  --title "Zen QSA Attention" \
  --priority sm121_priority \
  --backends cuda_sm121 rocm

# 2. Benchmark (champion by default) and record into leaderboard JSON
python3 scripts/arena.py bench attention/zen_qsa --backend cuda_sm121 --record

# 3. Compare variants on a route or multiple algorithms side-by-side
python3 scripts/arena.py compare attention/zen_qsa
python3 scripts/arena.py doctor
```

Use `python3 scripts/arena.py sync` after updating `spec.json` metadata. See
[`ADD_ALGORITHM.md`](ADD_ALGORITHM.md) for the full guide.

## spec.json notes

`spec.json` declares the problem geometry (`shapes`, `c_abi`), verification
`tolerances`, and `target_backends`. The `engine_sources` field is **optional
metadata**: it records where a similar kernel happens to live in a downstream project.
Nothing is synced automatically - the arena always benchmarks the champion files checked
into this repo - and the sync-check only resolves `engine_sources` paths when the
downstream tree sits next to a full workspace clone (standalone clones skip it).

## Local development

```bash
python3 scripts/bench.py --sync-check      # layout + champion file check
python3 -m unittest discover -s tests -v   # unit tests (CPU benchmarks run natively)
bun install
ASTRO_TELEMETRY_DISABLED=1 bun run build   # leaderboard site -> dist/
```

`scripts/discover.py` can generate candidate variants locally (CPU unroll search for
`short_conv`/`wht_hadamard`, SM121 launch geometry for two router/attention kernels);
its output is advisory planning only, never a published score. Run GPU trials only on
an idle, exclusively allocated host.
