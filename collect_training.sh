#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=${1:?Usage: ./collect_training.sh training_runs/NAME [--smoke]}
layouts=24
case "${2:-}" in
  --smoke) layouts=1 ;;
  "") ;;
  *) exit 2 ;;
esac
mkdir -p training_runs gpu_verification
exec 9>gpu_verification/gpu.lock
flock -n 9
mkdir "$out"
mkdir "$out/recordings"
cp recordings/*.npz "$out/recordings/"
time .venv-q2-gpu/bin/python -u collect.py "$out/recordings" \
  --first 300 --layouts "$layouts" --recovery \
  2> >(tee "$out/collect.stderr.log" >&2) | tee "$out/collection.jsonl"
