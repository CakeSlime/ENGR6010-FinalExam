# Final Q1 experiment

Deadline is December 8, 2026 at 5 PM CST. This is one matched DreamerV3 comparison against the completed expert-seeded baseline. The full candidate run requires manual launch.

## Evidence from the seeded baseline

The run at `training_runs/q1_seeded_20261205-202527/` exited 0. It used the same 24 held-out trajectories and 74 forecast windows per checkpoint. All MAEs below are in metres. Each triple gives **all rays / obstacle returns / maximum-range rays**. Collision counts are shown separately for the four nominal and four recovery trials.

| Step | Current posterior | Horizon 1 | Horizon 5 | Horizon 15 | Arrivals | Collisions nominal / recovery |
|---|---|---|---|---|---|---|
| 5,000 | 0.584 / 1.796 / 0.479 | 0.544 / 1.871 / 0.425 | 0.581 / 1.922 / 0.465 | 0.606 / 2.030 / 0.471 | 0/8 | 3/4 and 3/4 |
| 10,000 | 0.565 / 1.746 / 0.463 | 0.533 / 1.820 / 0.417 | 0.554 / 1.860 / 0.442 | 0.588 / 2.027 / 0.451 | 0/8 | 3/4 and 4/4 |
| 20,000 | 0.499 / 1.693 / 0.395 | 0.480 / 1.802 / 0.361 | 0.500 / 1.866 / 0.383 | 0.552 / 2.017 / 0.413 | 0/8 | 3/4 and 2/4 |
| Persistence | — | 0.039 / 0.284 / 0.017 | 0.125 / 0.826 / 0.065 | 0.292 / 1.898 / 0.139 | — | — |

The final checkpoint reduced collision count compared with the earlier seeded checkpoints, while its mean endpoint error rose from 0.760 m at 5,000 to 0.868 m at 20,000. Posterior obstacle error stayed above 1.69 m even after the model saw the current scan. This supports targeting reconstruction before trying longer predictions.

Maximum-range rays represented 90.20%, 89.93% and 89.86% of replay at the three stages. The initial 1,476 expert rows had only 8.54% obstacle returns. Their value was in adding successful approaches, and they left the ray imbalance essentially intact. Equal per-ray weighting gives maximum-range targets most of the reconstruction terms. The class error gap and the replay imbalance motivate a controlled reweighting test. They leave the relative gradient contributions and the causes of the navigation failures open.

## The one change

The opt-in `go2_stop_obstacle` task uses the same 43-feature input, two-action output, simulator, shaped training reward, success and collision rules, and 24-episode expert initialization. The `expert-obstacle` runner variant starts from the same initialization seed and uses a separate directory. It retains the size1m RSSM, learned policy, imagined actor–critic updates and all other weights and schedules.

The pinned decoder uses a symlog-space squared error per channel. The adapter in `q1_obstacle_loss.py` reuses that error and changes only the vector reduction. Among the first 36 channels, give valid returns below the 4 m ceiling a raw weight of 3 and maximum-range rays a weight of 1. Divide the weights by their per-scan mean, so their sum stays 36. The remaining seven channels keep weight 1. An all-maximum-range or all-return scan uses the original weights. In a scan with 10% returns the return group receives about 25% of LiDAR weight. This increases emphasis on distance measurements that change during motion while retaining a penalty for false obstacle predictions on clear rays.

The adapter delegates decoding and prediction to the original Ninjax module, which remains in the optimizer target list. In the pinned agent, encoder tokens and the previous replay action enter the RSSM posterior. The decoder reconstructs that posterior, and the reconstruction scalar contributes to the differentiated training loss. The posterior reconstruction gradients can therefore reach encoder, RSSM and decoder parameters. Forecasting still inverts symlog once and uses the same prior rollout. The prior prediction loss is unchanged.

## Verification

- Synthetic checks verified zero error at the exact symlog target, finite loss, zero target gradient, equality to the original weights on all-ceiling scans, unchanged auxiliary-channel gradients and the expected 3:1 hit-to-clear gradient ratio for equal residuals.
- An isolated reconstruction gradient on a real held-out context changed with the adapter and was finite and nonzero in the encoder, RSSM and decoder. Their L2 norms were 0.249, 1.893 and 11.746 with weighting. Perturbing the action before the first observation left the reset state identical, and perturbing the prior action for the next observation changed the RSSM deterministic state. The test log is `gpu_verification/q1_final_loss_gradients.log`.
- The CPU smoke in `training_runs/q1_obstacle_final_smoke/` seeded 118 expert rows, trained to 110, resumed in a fresh process, and reached 150 with all 268 replay rows and 14 optimizer updates. Both checkpoints were evaluated and the pipeline exited 0 with 24 finite logged training losses. All 261 saved parameter and optimizer keys, shapes and dtypes matched the unweighted smoke configuration. A resume with the unweighted task was rejected before training.
- The comparison tool matched both short smoke stages and rejected mismatched windows or navigation trials in its fixtures. Existing evidence and the preserved VLA checkpoint passed checksum verification. The capped navigation smoke does not measure success or improvement.

## Run and compare

Run the documented **20,000-step CPU** experiment. It checkpoints every 5,000 transitions in fresh processes and evaluates steps 5,000, 10,000 and 20,000. The baseline pipeline finished in about 18 minutes on this laptop. The candidate keeps the 120-second no-progress watchdog, 15-minute CPU segment cap, synchronous replay writes and resume validation. The validation manifest, trial layouts and 200-transition navigation limit are unchanged.

```bash
cd "$HOME/Documents/ENGR6010/ENGR6010-Final-Exam"
mkdir -p training_runs
run="training_runs/q1_final_obstacle_$(date +%Y%m%d-%H%M%S)"
nohup ./run_q1_overnight.sh new "$run" --segmented cpu expert-obstacle > "$run.launch.log" 2>&1 < /dev/null &
printf 'PID %s | %s\n' "$!" "$run"
tail -f "$run/pipeline.log"
```

After an interruption, wait for the previous process to exit, set `run` to its printed path, then resume with the same task. A resume with a mismatched objective is rejected.

```bash
nohup ./run_q1_overnight.sh resume "$run" --segmented cpu expert-obstacle > "$run.resume.$(date +%Y%m%d-%H%M%S).log" 2>&1 < /dev/null &
```

The pipeline writes `forecast.json` and navigation tables under each `stages/STEP/` directory. Compare at any finished matching step. The comparison script checks identical forecast window keys, ray counts and persistence scores, and identical navigation trial identities.

```bash
baseline=training_runs/q1_seeded_20261205-202527
comparison=$(mktemp "$run/comparison.XXXXXX.md")
python3 compare_q1_runs.py "$baseline" "$run" > "$comparison"
cat "$comparison"
```

For a separate repeat evaluation of the final snapshot:

```bash
source env.sh
checkpoint="$run/stages/20000/checkpoint"
out=$(mktemp -d "$run/reevaluation.XXXXXX")
flock -n gpu_verification/gpu.lock .venv-q1-gpu/bin/python forecast.py "$checkpoint" "$run/validation" --platform cpu --all-layouts --out "$out/forecast.json"
flock -n gpu_verification/gpu.lock .venv-q1-gpu/bin/python evaluate.py q1 "$checkpoint" --device cpu --no-gifs --first 110 --layouts 2 --out "$out/nominal"
flock -n gpu_verification/gpu.lock .venv-q1-gpu/bin/python evaluate.py q1 "$checkpoint" --device cpu --no-gifs --first 210 --layouts 2 --recovery --out "$out/recovery"
```

Compare obstacle posterior and forecast errors first, then check aggregate and maximum-range errors for regressions. Report arrivals and collisions separately and retain the persistence baseline. Use the matched results for the exam even if the candidate remains unsuccessful. The smoke checkpoints serve only to verify execution.
