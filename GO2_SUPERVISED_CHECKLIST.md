# Go2 supervised testing checklist

The preliminary interface is `shadow_go2.py`. It loads existing checkpoints and scores local JSONL recordings in order on CPU. It opens no robot connection and writes proposal records to standard output. The proposals are in simulator command units and are evidence for review. The instructor or lab supervisor controls any later hardware commissioning.

## Stationary sensor preflight

1. Confirm lab approval, the Go2 variant and firmware, and the approved SDK2/DDS Ethernet setup. Keep the robot stationary and give the lab operator the remote. Put both colored panels in view and record their dimensions, positions and intended standoff. Capture a second view after swapping only the panels.
2. Use the separate group checkout and its existing lab Python environment. The runner lives in that repository, and a search of the laptop's Documents directory found no local copy. The reviewed revision is `4d90e6007fa69a5068cd7fdb954333cfaaca3a2e`. It sets `Go2Link(control=False)` and `RealGo2Session(keys=False)`. The link's control-disabled branch bypasses teleoperation and stand-up. If the checked-out files differ, review them with the supervisor before running. A Wi-Fi-only setup needs its own reviewed sensor reader. [Pinned runner](https://github.com/CDJ7/Unitree-Dog-Claude-Dog-/blob/4d90e6007fa69a5068cd7fdb954333cfaaca3a2e/Phase_2_Investigator/scripts/real_check.py) · [Pinned link implementation](https://github.com/CDJ7/Unitree-Dog-Claude-Dog-/blob/4d90e6007fa69a5068cd7fdb954333cfaaca3a2e/Phase_2_Investigator/real_robot/session.py)

   From the verified group checkout, during the approved stationary session:

   ```bash
   git rev-parse HEAD
   cd Phase_2_Investigator
   python scripts/real_check.py --link go2 --seconds 8
   ```

3. Save terminal PASS/WARN/FAIL output and any `report.json`, `frame.jpg` and `map.png` under `outputs/real_check/<timestamp>/`. Retain failures and record the connection type, geometry, image resolution and observed faults. The check counts readable data and saves one frame plus aggregate diagnostics. Synchronized stream export requires a separate capture from successive source messages. Record available device times, sequence counters and host receipt times separately. The pinned buffers use host `monotonic()` receipt times. [Camera buffer](https://github.com/CDJ7/Unitree-Dog-Claude-Dog-/blob/4d90e6007fa69a5068cd7fdb954333cfaaca3a2e/go2_stream/camera.py) · [Odometry/LiDAR buffer](https://github.com/CDJ7/Unitree-Dog-Claude-Dog-/blob/4d90e6007fa69a5068cd7fdb954333cfaaca3a2e/go2_stream/lidar.py)
4. Use the saved camera image to prepare Q2 offline input. Q1 still requires aligned, timestamped pose and calibrated scan data, measured body velocity, the goal transformed into the base frame and the prior accepted command. The group session's velocity fields are zero placeholders. The 360-bin occupancy scan has unknown bins and needs a verified conversion to the trained 36-ray input. Keep unknown coverage distinct from a verified clear ray.

## Sensor export contract

Use text files with one JSON object per line and strictly increasing source `timestamp_s` values. Keep one synchronized episode per file. Preserve the raw capture, source timestamps, calibration and export settings alongside each file.

| Model | Additional JSON keys |
|---|---|
| Q1 DreamerV3 | `range_m` contains 36 ranges in metres at 10° intervals, starting straight ahead and increasing leftward in the base frame. Use 4 for a valid no-return ray, after confirming coverage out to 4 m. Keep recordings with unknown coverage or synchronization out of replay scoring. `goal_body_m` is [forward, left] displacement from base to the measured standoff point. `body_velocity` is [forward m/s, left m/s, yaw rad/s], with positive yaw leftward. `previous_applied` is the previous accepted [forward m/s, yaw rad/s] command, starting at [0, 0]. |
| Q2 spatial VLA | `frame` is the RGB image file path relative to the JSONL file. Use one target per invocation with `--target red` or `--target blue`. Verify front camera crop and facing against the simulation. |

Q1 expects the original training envelope of 0–0.22 m/s forward and ±0.45 rad/s yaw. These ranges describe model inputs and proposal units. The lab supervisor defines physical limits independently. The recurrent model uses the recorded previous command after the first packet. The reset masks that input on the first packet. For the affine Q1 task, a recorded forward zero maps to policy action −1. In legacy checkpoints, a recorded zero is supplied as policy action 0 because clipped negative requests cannot be reconstructed from the executed command. Preserve the capture cadence and assess the effect of departures from the simulator's 0.1 s decision interval. Validate missing and stale data upstream because a file replay cannot certify live freshness.

Store physical captures under the ignored `training_runs/` directory. In these commands, `q1_capture.jsonl` and `q2_capture.jsonl` stand for the exported recordings. Use the final Q1 run directory when its evaluation completes. The example currently refers to the saved 16,440-step model.

```bash
source env.sh
capture=training_runs/go2_capture
shadow=$(mktemp -d training_runs/go2_shadow.XXXXXX)
.venv-q1-gpu/bin/python shadow_go2.py q1 \
  training_runs/dreamer_cuda_fix_20261204-205429/q1 "$capture/q1_capture.jsonl" \
  --target red > "$shadow/q1_shadow.jsonl"
.venv-q2-gpu/bin/python shadow_go2.py q2 \
  training_runs/vla_500_20261204-211308/q2 "$capture/q2_capture.jsonl" \
  --target red > "$shadow/q2_red_shadow.jsonl"
.venv-q2-gpu/bin/python shadow_go2.py q2 \
  training_runs/vla_500_20261204-211308/q2 "$capture/q2_capture.jsonl" \
  --target blue > "$shadow/q2_blue_shadow.jsonl"
```

For a single still from the preflight, `inspect_frame.py` compares both Q2 target instructions without a timestamped export. Use the saved VLA head and local CLIP weights.

```bash
.venv-q2-gpu/bin/python inspect_frame.py "$capture/frame.jpg" \
  --head training_runs/vla_500_20261204-211308/q2/head.pt \
  --weights .external/weights/ViT-B-32.pt > "$shadow/q2_still_comparison.jsonl"
```

## Offline review and future commissioning

- [ ] Keep both policies in offline shadow mode for this session. Saturday's recovered overnight Q1 evaluation had 0/8 arrivals and six simulated collisions. Physical closed-loop autonomy remains unapproved for both models. [Original lab handoff](hardware_preflight.md)
- [ ] Measure the station positions and planned standoff from a marked start. Check sensor registration, sector order, scale, odometry yaw sign and camera facing against known geometry. Record marker swap and lighting conditions. Capture previous accepted commands from the lab logger for any approved operator-controlled recording.
- [ ] Replay frozen checkpoints offline. Compare Q1 range forecasts with persistence using synchronized records, and compare Q2 proposals for both instructions on the same frame and on a marker-swapped capture. Record invalid packets, wrong turns, stops and proposal latency separately from navigation success.
- [ ] Before any separately approved motion trial, demonstrate independent manual override, stop behavior, sensor freshness and command watchdog with the lab supervisor. Verify low physical speed and acceleration limits, obstacle protection and clearance. Stop and return to stationary tests on any dropout, unexpected direction or disagreement between logs and observation.
- [ ] Retain the model configs and checkpoint hashes, raw sensors, timestamps, synchronized footage, operator observations and outcome for every attempt. Record hardware outcomes independently from simulated scores. If the model or safety gates remain unverified, keep the demonstration in offline shadow mode.
