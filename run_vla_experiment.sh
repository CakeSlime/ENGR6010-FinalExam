#!/usr/bin/env bash
# Bounded simulator-only VLA model selection and held-out evaluation.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mode=${1:?Specify dev or final}
out=${2:?Specify a new local run directory}
python=.venv-q2-gpu/bin/python
base=training_runs/vla_500_20261204-211308/q2
recordings=${VLA_RECORDINGS:-training_runs/20261204-202519/recordings}
mkdir -p "$out"
exec 9>"$out/.vla.lock"
flock -n 9
case "$mode" in
  dev)
    if [[ ! -s "$out/base_dev/results.json" ]]; then
      timeout -k 10s 420s "$python" -u vla_experiment.py evaluate \
        "$base" "$out/base_dev" --suite dev --evidence
    fi
    timeout -k 10s 420s "$python" -u vla_experiment.py collect "$base" "$out/corrective"
    timeout -k 10s 600s "$python" -u train_q2.py \
      "$recordings" .external/weights/ViT-B-32.pt "$out/head_corrective" \
      --device cuda --epochs 300 --stride 3 --dense-tail 16 --learning-rate .001 \
      --corrective "$out/corrective" --init-head "$base/head.pt"
    for model in base corrective; do
      path=$base
      if [[ "$model" == corrective ]]; then path="$out/head_corrective"; fi
      for threshold in .5 .8 .98 .999; do
        if [[ "$model" == base && "$threshold" == .5 ]]; then continue; fi
        echo "Development model=$model threshold=$threshold"
        timeout -k 10s 420s "$python" -u vla_experiment.py evaluate "$path" \
          "$out/${model}_dev_${threshold#.}" --suite dev --threshold "$threshold"
      done
    done
    "$python" - "$out" "$base" <<'PY'
import json
import sys
from pathlib import Path

root, baseline = map(Path, sys.argv[1:])
trials = []
for report in sorted(root.glob("*dev*/results.json")):
    rows = json.loads(report.read_text())
    expected = {(seed, color, recovery) for start, recovery in ((110, False), (210, True))
                for seed in range(start, start + 6) for color in ("red", "blue")}
    actual = {(row["layout"], row["target"], row["recovery"]) for row in rows}
    if len(rows) != 24 or actual != expected:
        raise ValueError(f"Unmatched development trials: {report}")
    settings = json.loads((report.parent / "settings.json").read_text())
    correction = report.parent.name.startswith("corrective_")
    trials.append(dict(
        checkpoint=str(root / "head_corrective" if correction else baseline),
        source=report.parent.name, threshold=settings["threshold"],
        arrivals=sum(row["reason"] == "arrival" for row in rows),
        collisions=sum(row["reason"] == "collision" for row in rows),
        final_mean_m=sum(row["final_error_m"] for row in rows)/len(rows),
    ))
best = min(trials, key=lambda x: (-x["arrivals"], x["collisions"], x["final_mean_m"]))
with (root / "selection.json").open("x") as output:
    json.dump(dict(selected=best, sweep=trials), output, indent=2)
print("Locked development selection:", best)
PY
    ;;
  final)
    readarray -t selection < <("$python" - "$out/selection.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    selected = json.load(f)["selected"]
print(selected["checkpoint"])
print(selected["threshold"])
PY
)
    [[ ${#selection[@]} == 2 ]]
    for suite in fresh fresh-text; do
      for model in selected baseline; do
        dest="$out/${model}_$suite"
        if [[ -s "$dest/results.json" && -s "$dest/settings.json" ]]; then continue; fi
        if [[ -e "$dest" ]]; then
          attempt=$(mktemp -d "$out/interrupted-eval.XXXXXX")
          mv "$dest" "$attempt/"
        fi
        path=$base
        threshold=.5
        if [[ "$model" == selected ]]; then
          path=${selection[0]}
          threshold=${selection[1]}
        fi
        timeout -k 10s 600s "$python" -u vla_experiment.py evaluate "$path" "$dest" \
          --suite "$suite" --threshold "$threshold" --evidence
      done
    done
    ;;
  *) echo "Use dev or final." >&2; exit 2 ;;
esac
