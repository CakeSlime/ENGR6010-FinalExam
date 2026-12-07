# Q1 DreamerV3 simulation evidence

The unweighted reference and selected 3× LiDAR obstacle-weighted model both trained for 20,000 environment transitions with 2,500 optimizer updates. Both runs seeded replay with 24 scripted simulator demonstrations. Each navigation record here comes from the checkpoint's learned policy. The simulated expert supplied the known action sequence for forecast scoring.

[Selection and hashes](selection.json) records the development scores, checkpoint hashes and frozen fresh layouts. The rule ranked arrivals first, then collisions, final position error and obstacle-class forecast errors. The selected model had no arrivals and eight timeouts on development. The 2× checkpoint interpolated between the aggregate and obstacle error of the other variants, and the 3× stopping curriculum supplied positive terminal feedback in training. Neither produced a measured development arrival.

[Development diagnostics](development_diagnostics.json) gives training durations and replay composition, reward and action distributions, matched trajectory statistics, critic values, CPU inference latency and action-sensitivity tests. The action-sensitivity alternative commands were scored against the actual recorded future to test whether matched controls help. The data contains no observed counterfactual futures under those alternative commands.

[Fresh metrics](fresh_metrics.json) and the [trial comparison](../../figures/q1_fresh_comparison.png) summarize the untouched nominal and recovery sets. The [seeded reference trials](baseline_fresh_navigation.json) and [selected trials](selected_fresh_navigation.json) give all outcomes.

| Fresh metric | Unweighted 1× | Selected 3× | Persistence |
| --- | ---: | ---: | ---: |
| Arrivals / collisions / timeouts | 0 / 12 / 8 | 0 / 11 / 9 | — |
| Mean final goal error (m) | 1.009 | 0.958 | — |
| Mean distance traveled (m) | 2.152 | 2.161 | — |
| Maximum consecutive qualifying stop decisions | 1 | 2 | — |
| Posterior MAE, all rays / obstacle rays (m) | 0.497 / 1.706 | 0.676 / 0.853 | — |
| Aggregate forecast MAE at 1 / 5 / 15 steps (m) | 0.476 / 0.507 / 0.560 | 0.671 / 0.661 / 0.752 | 0.046 / 0.131 / 0.298 |
| Obstacle forecast MAE at 1 / 5 / 15 steps (m) | 1.791 / 1.895 / 2.025 | 0.924 / 1.065 / 1.032 | 0.336 / 0.927 / 1.950 |

The selected model reduced nominal collisions from five to three, while recovery collisions increased from seven to eight. It entered the goal zone more often and came closer to sustaining the required stop. Neither model reached three consecutive qualifying stop decisions. The selected world model's advantage remained specific to obstacle returns. Persistence had lower aggregate forecast error at every horizon.

The [simulator demonstrations](../../demonstrations/q1/) show fixed first-red examples for both suites. The extra selected-model layout 1302 clip replays logged learned commands and verifies the original simulated path and outcome. That trial came within 0.012 m of the goal, held for at most one decision, and collided. No learned arrival occurred in the fresh set. The complete local traces, forecasts and source GIFs are under `training_runs/q1_mission_final/`.

## Reproduce the frozen comparison

Use the installed Q1 environment and the checkpoints identified in `selection.json`. Set `baseline` and `selected` to the checkpoint directories if their packages were moved.

```bash
source env.sh
export CUDA_VISIBLE_DEVICES=""
export JAX_PLATFORMS=cpu
mkdir -p training_runs
run=$(mktemp -d training_runs/q1_fresh_reproduction.XXXXXX)
cp submission/evidence/q1/selection.json "$run/"
baseline=$(python3 -c 'import json; print(json.load(open("submission/evidence/q1/selection.json"))["baseline"]["checkpoint"])')
selected=$(python3 -c 'import json; print(json.load(open("submission/evidence/q1/selection.json"))["selected"]["checkpoint"])')
.venv-q1-gpu/bin/python collect.py "$run/known_action" --first 1300 --layouts 5
.venv-q1-gpu/bin/python collect.py "$run/known_action" --first 1400 --layouts 5 --recovery

for model in baseline selected; do
  checkpoint="$baseline"
  if [[ "$model" == selected ]]; then checkpoint="$selected"; fi
  output="$run/${model}_fresh"
  .venv-q1-gpu/bin/python trace_q1.py "$checkpoint" "$output" \
    --nominal 1300 1301 1302 1303 1304 --recovery 1400 1401 1402 1403 1404 \
    --gif nominal:1300:red --gif recovery:1400:red
  .venv-q1-gpu/bin/python forecast.py "$checkpoint" "$run/known_action" \
    --all-layouts --platform cpu --out "$output/forecast.json"
done

.venv-q1-gpu/bin/python summarize_q1_fresh.py "$run"
```

The nominal and recovery sets retain the simulator's original arrival rule. A collision or timeout is a failure even if endpoint error is small. No hardware was operated for this experiment.
