# Q1 DreamerV3 improvement status

## Confirmed findings

- The 6,000-step GPU run had **0/8** arrivals. The recovered extended checkpoint saved at step **16,440** and had **0/4** nominal arrivals, all timeouts. The run reportedly stopped near 16,590. Saved scan MAE at horizons 1, 5 and 15 was **0.451, 0.457 and 0.530 m** versus persistence at **0.046, 0.061 and 0.261 m**.
- Upstream's driver stores the policy request on the observation before the transition. Its RSSM conditions the next posterior on that previous request. In 29 recovered replay chunks, 7,933 of 16,440 forward requests were negative. The actuator clipped them to zero. At every adjacent, non-reset pair within a chunk, the next observation's previous-action fields agreed with the clipped command. This confirms a many-to-one action mapping, rather than an action/observation indexing error in replay.
- Arrival requires three consecutive decisions within 0.16 m, with measured planar speed below 0.07 m/s and commanded forward speed below 0.01 m/s. The old reward gave distance progress, a time cost and a terminal arrival bonus. The approach had no explicit slowing or hold signal. The revised affine mapping makes a uniform policy request satisfy the forward-command threshold over about 4.5% of its range. Near-goal resets and graded stopping feedback address this exploration tradeoff.
- The pinned decoder uses `symlog_mse`. Its MSE loss transforms only the target, and `pred()` returns the transformed-space mean. One inverse symlog is correct. The existing horizon convention also matched DreamerV3: assimilate observations through time `t`, imagine first with action `t`, and score imagined index `h−1` against observation `t+h`. The old window loop could omit the last eligible window. New scoring includes that window and respects the actual decoder symlog flag.
- LiDAR rays are clipped to 4 m and normalized to [0,1]. Misses use 1. The recovered chunks contain 538,528 ceiling-valued rays out of 591,840 (91.0%). The reconstruction objective sums symlog squared error across the 43-vector, so aggregate reconstruction loss can hide performance on the relatively sparse obstacle returns. The error distribution and weak forecasts warrant separate scan validation. The vector layout, units and reconstruction objective were kept fixed in this experiment. Old recordings store executed commands. For signed legacy trajectories, these cannot recover the exact negative action whenever a zero command was executed. The forecast datasets here use expert actions, which are already in the native range.
- The recovered replay contains 83 reset flags and 82 episode ends. The old training already randomized layouts, target and some starts, but had no near-goal reset curriculum. Use 32 transitions (3.2 simulated seconds) to cover more approach and deceleration history than the recovered run's 16. Keep the upstream replay context of one, batch size two and train ratio eight. The 15-step imagination horizon remains fixed. A 64-step batch would further reduce update frequency per environment step at the same ratio. Its value should be assessed only after a 32-step run produces useful closed-loop and forecast evidence.

## Changes

- New task `go2_stop` declares the native action space as forward [0,1] and yaw [−1,1]. The pinned normalization wrapper maps policy/replay forward [−1,1] affinely to [0,1]. Examples are −1 → 0 m/s, 0 → 0.11 m/s and +1 → 0.22 m/s. Replay stays in policy coordinates and the previous-action observation stays in executed native coordinates. Forecasting inverts the affine mapping for recorded commands. Evaluation applies the same mapping when loading this task. Existing checkpoints retain their original action convention.
- Training adds near-goal approach starts on 20% of resets, alongside nominal and perturbed starts. It penalizes forward effort near the target, ramping below 0.24 m, and adds 0.1 per increase in the hold count with a corresponding penalty on losing the hold. The evaluator uses the original reward and success criteria. No expert logic is used by the learned policy.
- Forecasting supports a separately collected validation directory through `--all-layouts`. It reports both model and persistence MAE in metres and fails on absent windows or nonfinite forecasts.
- The script bounds the run to the supplied cumulative step limit, up to 250,000. Q1 uses synchronous replay writes before marking a checkpoint complete. Resume validates the task and sequence size, loads the latest completed checkpoint and can repair a missing or incomplete latest pointer when a completed snapshot exists. Periodic checkpoints save the agent, optimizer, step and replay. Simulator and RNG state are reinitialized on resume. Reported training losses are checked during the run and logged losses are checked at exit.

## Smoke results

- Action-map round trips and wrapped simulator observations passed. Across 135 adjacent, non-reset pairs in the final smoke replay, the next observation's previous action matched the affine mapping of the preceding policy request.
- A simulator stop test produced arrival on the third qualifying decision with and without shaping. The shaping added 0.1 per hold increment for a zero command.
- A synthetic 22-action trajectory produced the one valid window, including correct previous actions, first imagined action and horizon targets. The pinned MSE output round-tripped normalized targets of 0, 0.25 and 1 through one inverse symlog.
- The final CUDA configuration trained to step 110 and resumed to step 150. It recorded 40 finite logged loss values across both invocations. The training commands took 16.8 and 12.9 seconds respectively. A temporary-copy test recovered a missing latest pointer and correctly refused to rerun when the checkpoint already met the target step.
- Six new independently seeded layouts produced 12 trajectories, split evenly between nominal and recovery starts. All expert collections arrived. Both the recovered checkpoint and an early smoke checkpoint produced finite forecasts over 37 windows. On this larger set, the **recovered** checkpoint scored **0.470 / 0.466 / 0.522 m** versus persistence at **0.045 / 0.142 / 0.298 m**. The four-step learned-policy navigation smoke loaded and exercised the new action mapping. These smoke runs do not establish improved navigation or forecast accuracy.
- Logs and data are under `training_runs/q1_improvement_smoke/`. Original checkpoint and evidence checksums passed. No lengthy training, physical operation or push was performed.

## Commands

Run from the workspace in Ubuntu. A 12,000-step first experiment is the proposed budget. Production checkpoints save about every 30 seconds and at the final step. See [end-of-day status](END_OF_DAY_STATUS.md) for the overnight multi-checkpoint run.

```bash
cd ~/Documents/ENGR6010/ENGR6010-Final-Exam
mkdir -p training_runs
run="training_runs/q1_stop_$(date +%Y%m%d-%H%M%S)"
nohup ./train_q1_improved.sh new "$run" 12000 > "$run.job.log" 2>&1 < /dev/null &
printf 'PID %s\nRun %s\nLog %s\n' "$!" "$run" "$run.job.log"
tail -f "$run.job.log"
```

After an interruption, set `run` to the printed directory, confirm the earlier process is gone, and resume to the same cumulative budget. Use a higher cumulative budget to extend a finished run. A single experiment directory must use the same code throughout.

```bash
nohup ./train_q1_improved.sh resume "$run" 12000 \
  > "$run.resume.$(date +%Y%m%d-%H%M%S).log" 2>&1 < /dev/null &
```

Use the 12 collected trajectories for comparisons or collect a larger independent set at fresh seeds. This collection uses the scripted expert only to generate evaluation observations and commands.

```bash
source env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70
export JAX_COMPILATION_CACHE_DIR="$PWD/.external/jax-cache"
validation=training_runs/q1_improvement_smoke/validation

# Optional 48-trajectory validation set. Use a fresh directory.
# validation=$(mktemp -d training_runs/q1_forecast_set.XXXXXX)
# .venv-q1-gpu/bin/python collect.py "$validation" --first 720 --layouts 12
# .venv-q1-gpu/bin/python collect.py "$validation" --first 732 --layouts 12 --recovery

out=$(mktemp -d "$run/eval.XXXXXX")
flock -n gpu_verification/gpu.lock .venv-q1-gpu/bin/python forecast.py \
  "$run" "$validation" --all-layouts --platform cuda --out "$out/forecast.json"
flock -n gpu_verification/gpu.lock .venv-q1-gpu/bin/python evaluate.py \
  q1 "$run" --device cuda --first 110 --layouts 2 --out "$out/nominal"
flock -n gpu_verification/gpu.lock .venv-q1-gpu/bin/python evaluate.py \
  q1 "$run" --device cuda --first 210 --layouts 2 --recovery --out "$out/recovery"
```
