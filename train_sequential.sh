#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=${1:?Usage: ./train_sequential.sh training_runs/NAME [--smoke]}
steps=6000
epochs=100
stride=3
tail_frames=12
save_every=5
case "${2:-}" in
  --smoke) steps=80; epochs=2; stride=32; tail_frames=4; save_every=-1 ;;
  "") ;;
  *) exit 2 ;;
esac
test -s "$out/collection.jsonl"
test ! -e "$out/q1"
test ! -e "$out/q2"
mkdir -p gpu_verification
exec 9>gpu_verification/gpu.lock
flock -n 9
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70
export JAX_COMPILATION_CACHE_DIR="$PWD/.external/jax-cache"
{
  time .venv-q1-gpu/bin/python -u train_q1.py \
    --configs size1m --task go2_diverse --seed 6010 --logdir "$out/q1" \
    --run.steps "$steps" --run.envs 1 --run.train_ratio 8 \
    --batch_size 2 --batch_length 16 --report_length 16 --agent.opt.warmup 100 \
    --run.save_every "$save_every" --run.log_every -1 --run.report_every 0 \
    --jax.platform cuda --jax.compute_dtype float32 --jax.prealloc False \
    --logger.outputs jsonl
  .venv-q1-gpu/bin/python - "$out/q1/metrics.jsonl" <<'PY'
import json, math, sys

with open(sys.argv[1]) as metrics:
    losses = [
        value for line in metrics for key, value in json.loads(line).items()
        if key.startswith("train/loss/")
    ]
if not losses or not all(map(math.isfinite, losses)):
    raise SystemExit("Dreamer training losses are missing or nonfinite")
print(f"Validated {len(losses)} finite Dreamer training loss entries")
PY
  time .venv-q2-gpu/bin/python -u train_q2.py "$out/recordings" \
    "$PWD/.external/weights/ViT-B-32.pt" "$out/q2" \
    --device cuda --epochs "$epochs" --stride "$stride" --dense-tail "$tail_frames"
} 2>&1 | tee "$out/training.log"
