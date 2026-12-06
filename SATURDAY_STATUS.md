# Saturday status

December 5, 2026. The exam is due December 8 at 5 PM CST. Existing checkpoints, evaluations and the GPU environments were preserved.

## What the overnight run established

The logs in `training_runs/q1_overnight_20261204-220831/` stopped advancing at step **19,330** and later recorded timeout **124**. The kernel journal records a Python GPU **Xid 31** at **22:18:22 CST**, with `FAULT_PDE ACCESS_TYPE_VIRT_READ`. The last completed snapshot was step **18,840** with 2,344 optimizer updates. It loaded successfully on CPU and its 31 replay chunks contained 18,840 valid rows. The NVIDIA userspace and kernel versions match at 580.196.07. The existing JAX, jaxlib and CUDA plugin are 0.4.33. Their installed CUDA runtime is 12.9.79 and the pinned compiler wheel is 12.2.140. The fault shows a GPU MMU access failure. The failing kernel and root cause remain unresolved. There was no accompanying out-of-memory indication in the inspected interval. Fresh processes limit the lifetime of each CUDA context. [NVIDIA Xid catalog](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html)

| Preserved evidence | Result |
|---|---|
| Corrected Q1 step 5,000 | 0/8 arrivals |
| Recovered Q1 step 18,840 | 0/4 nominal and 0/4 recovery, with three collisions in each suite |
| Recovered Q1 scan forecast | 24 trajectories, 74 windows. At horizons 1, 5 and 15, MAE was 0.4923, 0.4850 and 0.5527 m against persistence at 0.0393, 0.1252 and 0.2919 m. See the archived `latest_eval.WCzJlC/` directory. |
| Spatial VLA, 500 epochs | 7/8 development and 12/20 fresh environments. Head and results remain in `training_runs/vla_500_20261204-211308/`. |

The recovered replay had 89.9% maximum-range rays. Of 18,840 actor requests, 8,675 exceeded the nominal action box in at least one component. The upstream Gaussian bounds its mean and can sample beyond the box. The RSSM saturates those samples before consuming them, and the environment clips and maps the same requests. The saved next-observation previous-command channels matched executed commands across adjacent and linked replay rows.

## Changes and CPU benchmark

- The new segmented profile uses fresh Python processes at **5,000-transition boundaries**, preserving agent weights, optimizer, step and replay on disk. It stops after **120 seconds without a metrics update**, or after **10 minutes per CUDA segment** or **15 minutes per CPU segment**, plus process termination grace. CUDA failures stop the invocation and preserve the run for manual CPU resume. Auto-retry is disabled.
- Segment checks verify the exact saved step, finite model and optimizer arrays, replay shape and flags, and applied-action alignment. Resume quarantines chunks written after the checkpoint's completion marker. The bytes remain available for inspection. CPU navigation evaluation skips GIF rendering, and uses the same physics and success criteria. All comparison stages copy and verify the archived 24-trajectory forecast set.
- On a copy of the 18,840-step checkpoint, CPU training reached **19,240**, with 50 additional optimizer updates and **64 finite loss entries**. It took **35.6 s** including startup, and the median warmed rate was **25.0 environment steps/s**. Outputs are in `training_runs/q1_saturday_cpu_benchmark/`. A 20,000-step CPU run projects to about 13 minutes of warmed training, plus startup, collection and evaluations. No driver or system Python changes were made.

## World-model diagnostics

The recovered 18,840-step checkpoint was rescored on the exact archived **24 trajectories and 74 windows**. The same-time posterior reconstruction assimilates the current observation before decoding. Forecast rows decode after applying the recorded action sequence. Class MAEs pool absolute errors over rays in the corresponding target class. A valid return is below 4 m, and the other class is at the 4 m ceiling.

| Scoring point | All-ray MAE, model / persistence (m) | Obstacle MAE, model / persistence (m) | Max-range MAE, model / persistence (m) |
|---|---:|---:|---:|
| Posterior at the current observation | 0.4832 / — | 1.7589 / — | 0.3723 / — |
| Horizon 1 | 0.4923 / 0.0393 | 1.8637 / 0.2839 | 0.3695 / 0.0173 |
| Horizon 5 | 0.4850 / 0.1252 | 1.9666 / 0.8259 | 0.3576 / 0.0649 |
| Horizon 15 | 0.5527 / 0.2919 | 2.1147 / 1.8978 | 0.4044 / 0.1394 |

The current posterior already has 1.76 m MAE on obstacle returns. The navigation and forecast problems therefore merit measuring observation reconstruction before testing longer prediction horizons. New per-window class fields and the once-per-window posterior diagnostic preserve the existing aggregate forecast fields. The diagnostic rows and log are under `training_runs/q1_saturday_forecast_diagnostics/`.

Expert seeding generates genuine MuJoCo trajectories from distinct training seeds, with both target colors and nominal/recovery starts. Each row stores the current observation and arrival reward from the preceding transition, plus the expert action issued from that state. Episode flags and terminal rows follow Dreamer’s driver layout. Shaped reward uses the same Q1 training function. The current agent computes the recurrent context using the actual expert actions and the online actor takes over after initial replay loading. DreamerV3 imagination, reconstruction and actor–critic updates are retained. The 20,000-step trial uses 12 layouts (24 training episodes) for the initial seed, then learns online.

The seed adds complete approaches and stops to the replay distribution. The experiment keeps the room, observation vector and loss weights fixed to isolate this change. If obstacle reconstruction remains poor, compare a separate obstacle-rich training curriculum or a class-balanced reconstruction weighting with the same held-out data. Keep near- and max-range metrics visible so gains in one class cannot hide regressions in the other.

## Smoke verification

- The CUDA online and CPU expert-seeded pipelines each trained in two fresh processes, saved exact checkpoints at 110 and 150, passed replay validation, evaluated both checkpoints and exited 0. The CPU seed produced two completed expert episodes with 118 rows and 54 eligible training sequences. The resumed checkpoint contained all 118 seed rows and 150 online rows, with 14 optimizer updates. Only four decisions per navigation trial were allowed in these execution checks.
- The stalled-process fixture exited 124 and its child process was stopped. A separate resume fixture isolated an incomplete post-checkpoint replay file, preserved its bytes, and revalidated the committed checkpoint.
- The diagnostic CPU rerun reproduced all 222 archived forecast and persistence aggregate rows exactly. Synthetic alignment and class-count checks passed. The VLA checkpoint checksum and the existing evidence manifest also passed.
- The short CUDA smoke tests process restart and checkpointing. Long-duration Xid recurrence remains untested. The proposed 20,000-step experiment is ready for manual launch.

## Launch the next experiment

Start the bounded **20,000-step expert-seeded trial** in a new directory. It evaluates checkpoints at **5,000, 10,000 and 20,000**. CPU is the recommended starting device given the verified fallback and the GPU stall history. The online-only control uses a different directory and the same evaluation settings.

```bash
cd "$HOME/Documents/ENGR6010/ENGR6010-Final-Exam"
mkdir -p training_runs
run="training_runs/q1_seeded_$(date +%Y%m%d-%H%M%S)"
nohup ./run_q1_overnight.sh new "$run" --segmented cpu expert > "$run.launch.log" 2>&1 < /dev/null &
printf 'PID %s | %s\n' "$!" "$run"
tail -f "$run/pipeline.log"
```

For CUDA, replace `cpu` with `cuda` at launch. For an unseeded control, use a fresh directory and replace `expert` with `online`. If interrupted once the earlier PID has exited, set `run` to the printed path and resume the original replay variant. This command can resume a CUDA-started expert run on CPU.

```bash
nohup ./run_q1_overnight.sh resume "$run" --segmented cpu expert > "$run.resume.$(date +%Y%m%d-%H%M%S).log" 2>&1 < /dev/null &
```

Look for `exit_code`, `segments/*.json`, `summary.json`, the plots and each stage's forecast and navigation JSON. Keep any future reward, architecture, or observation change in a separate run. Compare posterior reconstruction and obstacle-return MAE before increasing the imagination or evaluation horizon.


## Stationary Go2 preparation

[GO2_SUPERVISED_CHECKLIST.md](GO2_SUPERVISED_CHECKLIST.md) now consolidates the station layout, pinned group reader and source checks, expected capture files and offline replay contract. The separate lab checkout and its existing SDK2/DDS environment are needed. The pinned runner opens the control-disabled link and records stationary diagnostics and a still frame. Use the VLA still-frame procedure for the initial Q2 screen.

Q1 still needs calibrated 36-ray coverage, source timestamp alignment, measured body velocity, a registered base-frame goal and the previous accepted command. The diagnostic runner does not provide that synchronized export. Physical capture and calibration remain for the supervised lab session. The current collision record restricts Q1 to offline shadow use.
