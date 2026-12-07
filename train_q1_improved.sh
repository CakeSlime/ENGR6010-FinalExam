#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:?Usage: ./train_q1_improved.sh new|resume RUN TOTAL_STEPS [cuda|cpu] [go2_stop|go2_stop_obstacle]}
out=${2:?Supply a run directory}
steps=${3:?Supply a total step limit}
device=${4:-cuda}
task=${5:-go2_stop}
case "$task" in
  go2_stop|go2_stop_obstacle|go2_stop_obstacle_mid|go2_stop_curriculum) ;;
  *) echo "Unknown Q1 training task: $task" >&2; exit 2 ;;
esac
case "$device" in
  cuda) nvsmi=True ;;
  cpu) nvsmi=False ;;
  *) echo "Expected cuda or cpu" >&2; exit 2 ;;
esac
if [[ ! "$steps" =~ ^[1-9][0-9]{0,5}$ ]] || (( steps > 250000 )); then
  echo "Use a total step limit from 1 to 250000." >&2
  exit 2
fi
source env.sh
mkdir -p gpu_verification
exec 9>gpu_verification/gpu.lock
flock -n 9
python=.venv-q1-gpu/bin/python
case "$mode" in
  new)
    if (( steps < 100 )); then
      echo "Use at least 100 steps for a new run to fill replay and verify losses." >&2
      exit 2
    fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    ;;
  resume)
    "$python" - "$out" "$steps" "$task" <<'PY'
import pickle
import sys
from pathlib import Path

import yaml

run = Path(sys.argv[1])
config = yaml.safe_load((run / "config.yaml").read_text())
if (config["task"], config["batch_size"], config["batch_length"]) != (sys.argv[3], 2, 32):
    raise SystemExit("Resume requires the original Q1 task and sequence configuration")
checkpoints = run / "ckpt"
latest = checkpoints / "latest"
name = latest.read_text().strip() if latest.is_file() else ""
checkpoint = checkpoints / name
if not name or not (checkpoint / "done").is_file():
    complete = sorted(path.parent for path in checkpoints.glob("*/done"))
    if not complete:
        raise SystemExit("No completed checkpoint to resume")
    checkpoint = complete[-1]
    pointer = checkpoints / ".latest-recovery"
    pointer.write_text(checkpoint.name)
    pointer.replace(latest)
# This checkpoint is an artifact from the trusted local training run.
step = pickle.loads((checkpoint / "step.pkl").read_bytes())
if step >= int(sys.argv[2]):
    raise SystemExit(f"Checkpoint step {step} already meets the requested limit")
print(f"Resuming checkpoint at step {step} to requested total {sys.argv[2]}")
PY
    if [[ "${Q1_CHECK_REPLAY:-0}" == 1 ]]; then
      "$python" verify_q1_replay.py "$out" --quarantine-uncommitted
    fi
    ;;
  *) echo "Expected new or resume" >&2; exit 2 ;;
esac
metrics_offset=$("$python" - "$out/metrics.jsonl" <<'PY_METRICS'
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file() or not path.stat().st_size:
    print(0)
else:
    with path.open("a+b") as file:
        file.seek(-1, 2)
        if file.read(1) != b"\n":
            # Keep a partial record, but isolate it from the next append.
            file.write(b"\n")
        file.seek(0, 2)
        print(file.tell())
PY_METRICS
)
log=$(mktemp "$out/train.XXXXXX.log")
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70
export JAX_COMPILATION_CACHE_DIR="$PWD/.external/jax-cache"
save_every=30
log_every=2
{
  time "$python" -u train_q1.py --configs size1m --task "$task" --seed 6010 \
    --logdir "$out" --run.steps "$steps" --run.envs 1 --run.train_ratio 8 \
    --batch_size 2 --batch_length 32 --report_length 16 --agent.opt.warmup 100 \
    --replay.size 30000 --run.save_every "$save_every" --run.log_every "$log_every" \
    --run.report_every 0 --run.usage.nvsmi "$nvsmi" --jax.platform "$device" --jax.compute_dtype float32 \
    --jax.prealloc False --logger.outputs jsonl
  "$python" - "$out/metrics.jsonl" "$metrics_offset" <<'PY'
import json
import math
import sys

with open(sys.argv[1], "rb") as file:
    file.seek(int(sys.argv[2]))
    values = [value for line in file for key, value in json.loads(line).items()
              if key.startswith("train/loss/")]
if not values or not all(map(math.isfinite, values)):
    raise SystemExit("Missing or nonfinite logged training losses")
print(f"Checked {len(values)} finite logged training losses")
PY
} 2>&1 | tee "$log"
