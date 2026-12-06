#!/usr/bin/env bash
# Run from the project root. Use a new directory for each smoke run.
set -euo pipefail
pipeline=${1:?Specify q1 or q2}
out=${2:?Specify a new output directory}
case "$pipeline" in
  q1|q2) ;;
  *) echo "Expected q1 or q2" >&2; exit 2 ;;
esac
mkdir -p gpu_verification
exec 9>gpu_verification/gpu.lock
flock -n 9
mkdir "$out"
source env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.70
export JAX_COMPILATION_CACHE_DIR="$PWD/.external/jax-cache"
python=".venv-${pipeline}-gpu/bin/python"
(
  nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
    --format=csv --loop-ms=250
) > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT

{
  "$python" -m pip check
  "$python" -m pip freeze > "$out/dependencies.txt"
  "$python" -u verify_gpu.py "$pipeline"
  if [[ "$pipeline" == q1 ]]; then
    "$python" -u verify_gpu.py data
    for run in q1_pilot q1_trained; do
      "$python" -u verify_gpu.py q1 --run "runs/$run"
    done
    time "$python" -u train_q1.py --configs size1m --task go2_stations \
      --logdir "$out/train" --run.steps 120 --run.envs 1 --run.train_ratio 8 \
      --batch_size 2 --batch_length 16 --report_length 16 --agent.opt.warmup 100 \
      --run.save_every 1 --run.log_every -1 --run.report_every 0 \
      --jax.platform cuda --jax.compute_dtype float32 --jax.prealloc False \
      --logger.outputs jsonl
    "$python" - "$out/train/metrics.jsonl" <<'PY'
import json
import math
import sys

losses = [
    value
    for line in open(sys.argv[1])
    for key, value in json.loads(line).items()
    if key.startswith("train/loss/")
]
assert losses and all(math.isfinite(value) for value in losses), losses
print(f"Validated {len(losses)} finite Dreamer training loss entries")
PY
  else
    weights="$PWD/.external/weights/ViT-B-32.pt"
    for run in q2 q2_spatial; do
      "$python" -u verify_gpu.py q2 --run "runs/$run" --weights "$weights"
    done
    time "$python" -u train_q2.py recordings "$weights" "$out/train" \
      --device cuda --epochs 3 --stride 32
  fi
} 2>&1 | tee "$out/smoke.log"
