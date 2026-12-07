#!/usr/bin/env bash
# Run from the project checkout. A fresh run uses the full overnight schedule.
set -Eeuo pipefail
cd "$(dirname "$0")"

if [[ ${1:-} != "--worker" ]]; then
    mode=${1:-new}
    out=${2:-training_runs/q1_overnight_$(date +%Y%m%d-%H%M%S)}
    profile=${3:-}
    device=${4:-cuda}
    variant=${5:-online}
    case "$profile" in
        ""|--smoke|--segmented|--segmented-smoke) ;;
        *) echo "Unknown run profile: $profile" >&2; exit 2 ;;
    esac
    if [[ $# -gt 5 || ( "$mode" != new && "$mode" != resume ) ||
          ( "$device" != cpu && "$device" != cuda ) ||
          ( "$variant" != online && "$variant" != expert && "$variant" != expert-obstacle &&
            "$variant" != expert-obstacle-mid && "$variant" != expert-curriculum ) ]]; then
        echo "Usage: $0 new|resume RUN [--smoke|--segmented|--segmented-smoke] [cuda|cpu] [online|expert|expert-obstacle|expert-obstacle-mid|expert-curriculum]" >&2
        exit 2
    fi
    if [[ "$profile" != --segmented* && ( "$device" != cuda || "$variant" != online ) ]]; then
        echo "CPU and expert replay require a segmented profile." >&2
        exit 2
    fi
    if [[ "$mode" == new ]]; then
        mkdir -p "$(dirname "$out")"
        mkdir "$out"
        printf '%s\n' "${profile:---full}" > "$out/profile"
        printf '%s\n' "$variant" > "$out/variant"
    else
        [[ -s "$out/profile" ]] || { echo "Run profile missing: $out" >&2; exit 2; }
        if [[ "$(cat "$out/profile")" != "${profile:---full}" ]]; then
            echo "Resume requires the original run profile." >&2
            exit 2
        fi
        saved_variant=online
        if [[ -f "$out/variant" ]]; then saved_variant=$(cat "$out/variant"); fi
        if [[ "$variant" != "$saved_variant" ]]; then
            echo "Resume must use the original replay variant: $saved_variant" >&2
            exit 2
        fi
    fi
    exec 8> "$out/.pipeline.lock"
    flock -n 8 || { echo "This pipeline is already running: $out" >&2; exit 1; }
    echo "Run directory: $out"
    set +e
    timeout --signal=TERM --kill-after=15s 21585s \
        bash "$0" --worker "$out" "$profile" "$device" "$variant" >> "$out/pipeline.log" 2>&1
    status=$?
    printf '%s pipeline exit %s\n' "$(date -Is)" "$status" >> "$out/pipeline.log"
    printf '%s\n' "$status" > "$out/exit_code.tmp"
    mv "$out/exit_code.tmp" "$out/exit_code"
    exit "$status"
fi

out=$2
profile=$3
device=$4
replay_variant=$5
training_task=go2_stop
if [[ "$replay_variant" == expert-obstacle ]]; then training_task=go2_stop_obstacle; fi
if [[ "$replay_variant" == expert-obstacle-mid ]]; then training_task=go2_stop_obstacle_mid; fi
trap 'code=$?; printf "%s FAILED line %s (exit %s)\n" "$(date -Is)" "$LINENO" "$code" >&2; exit "$code"' ERR
source env.sh
mkdir -p gpu_verification "$out/stages"
python=.venv-q1-gpu/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70
export JAX_COMPILATION_CACHE_DIR="$PWD/.external/jax-cache"
export MPLBACKEND=Agg

if [[ "$replay_variant" == expert-curriculum ]]; then training_task=go2_stop_curriculum; fi

segmented=false
eval_device=cuda
no_gifs=()
if [[ "$profile" == --segmented* ]]; then
    segmented=true
    eval_device=cpu
    no_gifs=(--no-gifs)
    export Q1_CHECK_REPLAY=1
    mkdir -p "$out/segments"
fi
if [[ "$profile" == --segmented ]]; then
    targets=(5000 10000 20000)
    if [[ "$replay_variant" == expert-curriculum ]]; then targets=(5000 10000); fi
    nav_layouts=2
    nav_steps=200
    forecast_layouts=6
elif [[ "$profile" == --smoke || "$profile" == --segmented-smoke ]]; then
    targets=(110 150)
    nav_layouts=1
    nav_steps=4
    forecast_layouts=1
else
    targets=(5000 25000 75000 150000)
    nav_layouts=2
    nav_steps=200
    forecast_layouts=6
fi
echo "$(date -Is) targets: ${targets[*]}"
if [[ "$device" == cuda ]]; then
    timeout --kill-after=5s 25s nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    timeout --kill-after=5s 60s flock -n gpu_verification/gpu.lock "$python" -u verify_gpu.py q1
fi

if [[ ! -d "$out/validation" ]]; then
    collection=$(mktemp -d "$out/.validation.XXXXXX")
    if [[ "$segmented" == true ]]; then
        baseline=training_runs/q1_overnight_20261204-220831/validation
        (cd "$baseline"; sha256sum --quiet --check SHA256SUMS)
        cp "$baseline/"*.npz "$baseline/SHA256SUMS" "$baseline/collection.jsonl" "$collection/"
    else
        (
            exec 9>gpu_verification/gpu.lock
            flock -n 9
            "$python" -u collect.py "$collection" --first 720 --layouts "$forecast_layouts"
            "$python" -u collect.py "$collection" --first 732 --layouts "$forecast_layouts" --recovery
        ) | tee "$collection/collection.jsonl"
        (cd "$collection"; sha256sum -- *.npz > SHA256SUMS)
    fi
    mv "$collection" "$out/validation"
fi
(cd "$out/validation"; sha256sum --quiet --check SHA256SUMS)

checkpoint_step() {
    "$python" - "$1" <<'PY'
import pickle
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "ckpt"
latest = root / "latest"
name = latest.read_text().strip() if latest.is_file() else ""
checkpoint = root / name
if not name or not (checkpoint / "done").is_file():
    completed = sorted(path.parent for path in root.glob("*/done"))
    if not completed:
        print(0)
        raise SystemExit
    checkpoint = completed[-1]
    pointer = root / ".latest-recovery"
    pointer.write_text(checkpoint.name)
    pointer.replace(latest)
with (checkpoint / "step.pkl").open("rb") as file:
    print(pickle.load(file))
PY
}

for target in "${targets[@]}"; do
    stage="$out/stages/$target"
    mkdir -p "$stage"
    if [[ -f "$stage/complete" ]]; then
        echo "$(date -Is) already evaluated step $target"
        continue
    fi

    if [[ ! -d "$stage/checkpoint" ]]; then
        mode=new
        if [[ -d "$out/train" ]]; then
            mode=resume
            if [[ "$(checkpoint_step "$out/train")" == 0 ]]; then
                # Preserve an interrupted initialization for inspection.
                incomplete=$(mktemp -d "$out/incomplete-start.XXXXXX")
                mv "$out/train" "$incomplete/train"
                mode=new
            fi
        fi
        actual=$(checkpoint_step "$out/train")
        while (( actual < target )); do
            next=$target
            if [[ "$segmented" == true ]]; then
                if [[ "$profile" == --segmented ]]; then
                    next=$(( (actual / 5000 + 1) * 5000 ))
                    if (( next > target )); then next=$target; fi
                fi
                seconds=600
                if [[ "$device" == cpu ]]; then seconds=900; fi
                export Q1_EXPERT_LAYOUTS=0
                if [[ "$replay_variant" != online && "$mode" == new ]]; then
                    Q1_EXPERT_LAYOUTS=12
                    if [[ "$profile" == --segmented-smoke ]]; then Q1_EXPERT_LAYOUTS=1; fi
                fi
                segment_started=$(date -Is)
                echo "$segment_started segment $actual -> $next on $device"
                if "$python" -u q1_segment_guard.py "$seconds" 120 "$out/train/metrics.jsonl" \
                    ./train_q1_improved.sh "$mode" "$out/train" "$next" "$device" "$training_task"; then
                    "$python" verify_q1_replay.py "$out/train" --step "$next" \
                        | tee "$out/segments/$next.json"
                else
                    code=$?
                    echo "Segment failed ($code). Resume this run with the same replay variant, optionally on CPU." >&2
                    if [[ "$device" == cuda ]]; then
                        timeout 5s journalctl -k --since "$segment_started" --no-pager                             | grep -iE 'NVRM.*Xid|oom-kill' || true
                    fi
                    exit "$code"
                fi
            else
                ./train_q1_improved.sh "$mode" "$out/train" "$next"
            fi
            actual=$(checkpoint_step "$out/train")
            if (( actual != next )); then
                echo "Expected exact checkpoint $next, found $actual" >&2
                exit 1
            fi
            mode=resume
        done
        if (( actual != target )); then
            echo "Expected a complete checkpoint at step $target, found $actual." >&2
            exit 1
        fi
        if [[ "$segmented" == true && ! -s "$out/segments/$target.json" ]]; then
            "$python" verify_q1_replay.py "$out/train" --step "$target"                 | tee "$out/segments/$target.json"
        fi
        snapshot=$(mktemp -d "$stage/.snapshot.XXXXXX")
        mkdir "$snapshot/ckpt"
        cp "$out/train/config.yaml" "$snapshot/"
        name=$(cat "$out/train/ckpt/latest")
        cp -a "$out/train/ckpt/$name" "$snapshot/ckpt/"
        printf '%s\n' "$name" > "$snapshot/ckpt/latest"
        mv "$snapshot" "$stage/checkpoint"
    fi

    echo "$(date -Is) evaluating step $target"
    (
        exec 9>gpu_verification/gpu.lock
        flock -n 9
        if [[ ! -f "$stage/forecast.json" ]]; then
            work=$(mktemp -d "$stage/.forecast.XXXXXX")
            "$python" -u forecast.py "$stage/checkpoint" "$out/validation" \
                --all-layouts --platform "$eval_device" --out "$work/forecast.json"
            mv "$work/forecast.json" "$stage/forecast.json"
        fi
        for suite in nominal recovery; do
            if [[ -f "$stage/$suite/results.json" ]]; then continue; fi
            first=110
            variant=()
            if [[ "$suite" == recovery ]]; then first=210; variant=(--recovery); fi
            work=$(mktemp -d "$stage/.${suite}.XXXXXX")
            "$python" -u evaluate.py q1 "$stage/checkpoint" --device "$eval_device" \
                --first "$first" --layouts "$nav_layouts" --max-steps "$nav_steps" \
                "${variant[@]}" "${no_gifs[@]}" --out "$work/results"
            mv "$work/results" "$stage/$suite"
        done
    ) 2>&1 | tee -a "$stage/evaluation.log"
    touch "$stage/complete"
    "$python" summarize_q1_overnight.py "$out"
done
"$python" summarize_q1_overnight.py "$out"
echo "$(date -Is) completed all checkpoints"
