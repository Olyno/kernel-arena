#!/usr/bin/env bash
# Run a targeted Kernel Arena unittest on a remote CUDA host under an exclusive lock.
# Usage: ARENA_GPU_HOST=<ssh-host> scripts/remote_gpu_check.sh <test_file.py> [sync_path ...]
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: ARENA_GPU_HOST=<ssh-host> $0 <test_file.py> [sync_path ...]" >&2
  exit 2
fi

host="${ARENA_GPU_HOST:-}"
if [ -z "${host}" ]; then
  echo "error: set ARENA_GPU_HOST to your remote CUDA SSH target" >&2
  exit 2
fi

remote_dir="${ARENA_REMOTE_DIR:-/tmp/kernel-arena-check}"
lock_file="${ARENA_REMOTE_LOCK:-/tmp/kernel-arena-gpu.lock}"
test_file="$1"
shift
repo_root="$(cd "$(dirname "$0")/.." && pwd)"

sync_paths=("tests/${test_file}" "tests/_cuda_harness.py")
if [ "$#" -gt 0 ]; then
  sync_paths+=("$@")
fi

ssh "${host}" "mkdir -p '${remote_dir}'"
rsync -azR --relative "${sync_paths[@]/#/${repo_root}/./}" "${host}:${remote_dir}/"

ssh "${host}" "flock '${lock_file}' bash -lc '
  set -euo pipefail
  export PATH=\"/usr/local/cuda/bin:\$PATH\"
  cd \"${remote_dir}\"
  ARENA_STRICT_PTX=1 python3 -m unittest discover -s tests -p \"${test_file}\" -v
'"
