#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f .build/cuda/libFastCollisionCUDA.so ]; then
    bash scripts/build_cuda.sh
fi
bash scripts/build_warp_benchmark.sh
uv sync --locked
uv run --no-sync python python/bench_warp.py "$@"
