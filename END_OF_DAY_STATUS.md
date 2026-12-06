# End-of-day status

December 4, 2026. The exam deadline is December 8, 2026 at 5:00 PM CST. The overnight run is prepared for manual launch.

## Launch the overnight experiment

Run this single command in the laptop's Ubuntu terminal. It prints the process ID and run directory. Leave the laptop powered and awake.

```bash
cd "$HOME/Documents/ENGR6010/ENGR6010-Final-Exam" && mkdir -p training_runs && run="training_runs/q1_overnight_$(date +%Y%m%d-%H%M%S)" && { nohup ./run_q1_overnight.sh new "$run" > "$run.launch.log" 2>&1 < /dev/null & printf 'PID %s | %s\n' "$!" "$run"; }
```

The experiment keeps `go2_stop`, size1m, two 32-transition sequences per batch, float32 and train ratio eight. It trains to **150,000 cumulative transitions** with frozen checkpoint evaluations at **5,000, 25,000, 75,000 and 150,000**. The prior warmed Q1 smoke measured about 32 transitions/s, which projects to about 78 minutes of simulation training. Short startup and evaluation overheads leave a planning estimate of **1½–2 hours** if throughput holds. The complete invocation, including validation collection and evaluation, has a six-hour wall-clock cap. It sends TERM 15 seconds before the cap and KILL at the cap if needed.

Each stage uses the same 24 independently collected forecast trajectories and compares against persistence at horizons 1, 5 and 15. Closed-loop evaluation uses both targets on nominal layouts 110–111 and recovery layouts 210–211, with the original arrival rules and 200-step trial limit. A separate GPU lock prevents simultaneous project workloads. Any failed command, missing exact-step checkpoint, or missing or nonfinite training losses stops the pipeline and leaves the evidence collected so far.

### Monitor and resume

Set `run` to the printed path in a new terminal if needed. Follow progress in `tail -f "$run/pipeline.log"`. After the job exits, `cat "$run/exit_code"` gives the final status. Zero means complete. GNU timeout usually returns 124 for its deadline and may return 137 if escalation to KILL was required.

Once the original process has stopped, resume the same directory with this command. The resume invocation gets its own six-hour cap.

```bash
nohup ./run_q1_overnight.sh resume "$run" > "$run.resume.$(date +%Y%m%d-%H%M%S).log" 2>&1 < /dev/null &
```

The active training directory `train/` retains the latest completed agent, optimizer, step and replay, with periodic checkpoints about 30 seconds apart and an exact checkpoint at each stage boundary. Resume uses this directory and reinitializes simulator state. Completed stages are skipped. If evaluation was interrupted, committed artifacts are reused and unfinished outputs are written to fresh temporary directories. A partial final metrics line is isolated before new records are appended. The stage checkpoint copies are retained for evaluation. Continue training from `train/`, which also holds replay.

| Output under the run directory | Contents |
|---|---|
| `pipeline.log`, `train/train.*.log`, `train/metrics.jsonl` | Progress, errors, training metrics and timing |
| `validation/` | Fixed sensor trajectories, collection log and SHA-256 manifest |
| `stages/STEP/checkpoint/` | Frozen evaluator checkpoint and configuration |
| `stages/STEP/forecast.json` | Per-window forecast and persistence errors |
| `stages/STEP/{nominal,recovery}/` | Navigation results and GIFs |
| `summary.json` and three PNGs | Aggregates, LiDAR MAE, navigation outcomes and training losses |

## Verification completed tonight

- The action round-trip and executed-command observation checks passed. A synthetic forecast case verified the final eligible window and h=1/5/15 targets, and the pinned decoder round-tripped normalized scan values with one inverse symlog. The simulator still required three qualifying decisions for arrival with and without shaping.
- The final CUDA smoke completed in about 111 seconds with NVIDIA driver 580.196.07. It saved exact checkpoints at 110 and 150, loaded the 110-step checkpoint to continue, and exited 0. Both checkpoints produced forecasts on four separate trajectories and eight capped navigation trials in total. All three plots were readable. These smoke trials verify execution and have no navigation success interpretation.
- The first smoke generated both sets of artifacts but exited while the shell script was being edited. Resume skipped the completed stages, and the fresh final script rerun completed cleanly. A sandboxed GPU preflight failure also propagated its nonzero code to the status file.
- The successful run and plots are in `training_runs/q1_overnight_final_smoke/`. The full overnight experiment has not been started.

## Current results and preservation

| Experiment | Recorded result | Checkpoint |
|---|---|---|
| Q1 6,000-step GPU run | 0/8 arrivals | `training_runs/20261204-202519/q1/ckpt/` |
| Q1 recovered 16,440-step run | 0/4 nominal arrivals. Earlier LiDAR MAE at 1, 5 and 15 steps was 0.451, 0.457 and 0.530 m, versus persistence at 0.046, 0.061 and 0.261 m. | `training_runs/dreamer_cuda_fix_20261204-205429/q1/ckpt/` |
| Q2 spatial VLA, 500 epochs | **7/8 development** (4/4 nominal, 3/4 recovery) and **12/20 fresh environments** (7/10 nominal, 5/10 recovery) | `training_runs/vla_500_20261204-211308/q2/head.pt` |

Rechecking the recovered Q1 checkpoint on 12 independently collected trajectories gave MAE 0.470, 0.466 and 0.522 m versus persistence at 0.045, 0.142 and 0.298 m. Details of the action correction, stopping reward, and forecast alignment are in [Q1 improvement status](Q1_IMPROVEMENT_STATUS.md). The prior checksum manifest still verifies. The VLA head SHA-256 is `26c84b4cf9baeaceb71f43bb2c9881fc4117779b8c5461ab77e1a3d16fc677df`. Its full metrics and trial outputs remain local.

## Go2 preparation and GitHub readiness

- [Go2 supervised checklist](GO2_SUPERVISED_CHECKLIST.md) describes the sensor contract, stationary checks, calibration, offline proposal review and prerequisites for separately approved motion. `shadow_go2.py` loaded both the improved Q1 checkpoint and the saved VLA checkpoint on CPU and produced finite proposals from saved simulator data. No physical sensor connection or command was made.
- GitHub returned no branch refs at the read-only check. The laptop directory has no local Git repository. [Training instructions](TRAINING_INSTRUCTIONS.md) show how to initialize it, attach `origin`, and preview staging. The ignore rules exclude local environments, nested dependencies, caches, credential paths and generated runs. Exact exceptions retain the selected VLA checkpoint, metrics and four compact evaluation tables for review. The largest reviewed candidate was an existing 8 MB Dreamer checkpoint. The targeted text scan found no common plaintext credential patterns. Nothing was staged or pushed.

## Tomorrow's priorities

1. Check the pipeline exit code and compare arrival counts and final errors by checkpoint and suite. Compare LiDAR MAE against persistence on the same trajectories before selecting a Q1 checkpoint.
2. Keep the VLA checkpoint fixed for the next review. Use the saved failure cases to select scenes for offline shadow testing.
3. Review the author-identifying reports and release candidates, then confirm staging and push separately. Start any Go2 work with the stationary checklist and the lab supervisor.
