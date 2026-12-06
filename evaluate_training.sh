#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=${1:?Usage: ./evaluate_training.sh training_runs/NAME [--smoke]}
layouts=2
steps=200
case "${2:-}" in
  --smoke) layouts=1; steps=4 ;;
  "") ;;
  *) exit 2 ;;
esac
test -f "$out/q1/ckpt/latest"
test -f "$out/q2/head.pt"
mkdir -p gpu_verification
exec 9>gpu_verification/gpu.lock
flock -n 9
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70
export JAX_COMPILATION_CACHE_DIR="$PWD/.external/jax-cache"
dest=$(mktemp -d "$out/evaluation.XXXXXX")
echo "Evaluation output: $dest"
weights="$PWD/.external/weights/ViT-B-32.pt"
{
  for suite in nominal recovery; do
    first=110
    variant=()
    if [[ "$suite" == recovery ]]; then
      first=210
      variant=(--recovery)
    fi
    for model in expert q1 q2; do
      python=.venv-q2-gpu/bin/python
      if [[ "$model" == q1 ]]; then python=.venv-q1-gpu/bin/python; fi
      "$python" -u evaluate.py "$model" "$out/$model" --device cuda \
        --first "$first" --layouts "$layouts" --max-steps "$steps" \
        --weights "$weights" "${variant[@]}" --out "$dest/${suite}_${model}"
    done
  done
} 2>&1 | tee "$dest/evaluation.log"
