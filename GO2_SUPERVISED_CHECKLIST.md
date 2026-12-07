# Go2 supervised testing checklist

Start with the unified [lab quickstart](LAB_TEST_QUICKSTART.md) and [one-page print sheet](LAB_PRINTABLE_CHECKLIST.pdf).

The preliminary interface is `shadow_go2.py`. It loads existing checkpoints and scores local JSONL recordings in order on CPU. It opens no robot connection and writes proposal records to standard output. The proposals are in simulator command units and are evidence for review. The instructor or lab supervisor controls any later hardware commissioning.

## Stationary sensor preflight

1. Confirm the Go2 variant and firmware with the lab supervisor. Use the lab's approved SDK2/Cyclone DDS environment and Ethernet interface with the LiDAR already active. Keep the robot stationary with an operator holding the remote. Record the marked start, panel dimensions, placement, camera facing and planned standoff. Repeat the capture after swapping only the panels.
2. Use the group checkout as the source of the approved camera and DDS readers. The capture command verifies both Python files against the reviewed group revision `4d90e6007fa69a5068cd7fdb954333cfaaca3a2e`. It uses the JPEG camera client, deskewed cloud and sport-mode odometry readers. It explicitly disables the LiDAR startup switch and creates no motion client. It uses the existing lab interpreter with NumPy, PyYAML, OpenCV and the compatible SDK. The course simulation environments serve offline inference. A Wi-Fi-only setup requires its own reviewed sensor reader. [Pinned camera interface](https://github.com/CDJ7/Unitree-Dog-Claude-Dog-/blob/4d90e6007fa69a5068cd7fdb954333cfaaca3a2e/go2_stream/camera.py) · [Pinned DDS readers](https://github.com/CDJ7/Unitree-Dog-Claude-Dog-/blob/4d90e6007fa69a5068cd7fdb954333cfaaca3a2e/go2_stream/lidar.py)

   In the approved stationary lab session, activate the existing SDK interpreter first. Enter the verified group checkout and approved NIC at the prompts. `ip -brief address` lists local interfaces for review.

   ```bash
   cd "$HOME/Documents/ENGR6010/ENGR6010-Final-Exam"
   python -c 'import cv2, numpy, yaml; from unitree_sdk2py.core.channel import ChannelFactoryInitialize; from unitree_sdk2py.go2.video.video_client import VideoClient'
   read -r -p 'Verified group checkout path: ' group
   read -r -p 'Lab-approved SDK2 Ethernet interface: ' iface
   capture="training_runs/go2_capture_$(date +%Y%m%d-%H%M%S)"
   mkdir -p training_runs
   set -o pipefail
   timeout --signal=TERM --kill-after=4s 25s python capture_go2_stationary.py \
     --group-root "$group" --iface "$iface" --out "$capture" \
     --seconds 8 --max-age-s 1 |& tee "$capture.preflight.log"
   ```

3. Retain the log and any outputs under the new capture path. Expect `camera.jsonl` plus JPEGs, `lidar.jsonl` plus XYZ arrays, `odometry.jsonl` and `capture_summary.json`. Logs separate buffer sequences and host monotonic receipt times from recorded device timestamps where available. The camera buffer exposes host receipt times. The summary reports per-stream packets, skipped buffer samples, sample gaps, final freshness and nearest odometry receipt offsets. The one-second age threshold diagnoses this stationary capture. It does not establish actuation timing or device-clock synchronization. Missing streams, stale diagnostics or absent calibration require investigation. Keep the original [group preflight handoff](hardware_preflight.md) for historical context. Its original LiDAR configuration may request sensor power-on.
4. Use `camera.jsonl` directly for Q2 shadow scoring and review framing, target visibility, lighting and marker-swap behavior. Q1 still needs calibration and synchronization in the actual bay. Preserve complete raw messages or lab-logged device timing where available. Verify LiDAR height, registration and clear/unknown coverage before projecting to 36 base-frame rays. Verify the reported odometry velocity frame and yaw sign and convert to base-frame forward/left/yaw units. Register the surveyed standoff waypoint to the odometry frame. Include the independently logged previous accepted velocity for an approved motion trace. The exporter saves raw odometry values without substituting the group session's zero velocity placeholders. [SDK odometry message fields](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/idl/unitree_go/msg/dds_/_SportModeState_.py)

## Sensor export contract

Use text files with one JSON object per line and strictly increasing `timestamp_s` values on a documented clock. Keep one synchronized episode per file. Preserve the raw capture, source timestamps, calibration and export settings alongside each file. An explicit `--max-gap-s` rejects gaps above the approved diagnostic budget. `--validate-only` checks input without loading a model.

| Model | Additional JSON keys |
|---|---|
| Q1 DreamerV3 | `range_m` contains 36 ranges in metres at 10° intervals, starting straight ahead and increasing leftward in the base frame. Use 4 for a valid no-return ray, after confirming coverage out to 4 m. Keep recordings with unknown coverage or synchronization out of replay scoring. `goal_body_m` is [forward, left] displacement from base to the measured standoff point. `body_velocity` is [forward m/s, left m/s, yaw rad/s], with positive yaw leftward. `previous_applied` is the previous accepted [forward m/s, yaw rad/s] command, starting at [0, 0]. |
| Q2 spatial VLA | `frame` is the RGB image file path relative to the JSONL file. Use one target per invocation with `--target red` or `--target blue`. Verify front camera crop and facing against the simulation. |

Q1 expects the original training envelope of 0–0.22 m/s forward and ±0.45 rad/s yaw. These ranges describe model inputs and proposal units. The lab supervisor defines physical limits independently. The recurrent model uses the recorded previous command after the first packet. The reset masks that input on the first packet. For the affine Q1 task, a recorded forward zero maps to policy action −1. In legacy checkpoints, a recorded zero is supplied as policy action 0 because clipped negative requests cannot be reconstructed from the executed command. Preserve the capture cadence and assess the effect of departures from the simulator's 0.1 s decision interval. Validate missing and stale data upstream because a file replay cannot certify live freshness.

Store physical captures under the ignored `training_runs/` directory. In these commands, `q1_capture.jsonl` is the calibrated export and `camera.jsonl` comes from the stationary collector. The Q1 example uses the saved 16,440-step model. Substitute the selected Q1 checkpoint directory for the final comparison. The Q2 example uses the preserved baseline with its 0.5 stop threshold. For the selected VLA, take `portable_checkpoint` and `selected.threshold` from the `selection.json` identified in [the final status](FINAL_EXAM_STATUS.md). Use that model path and pass its threshold as `--q2-stop-threshold` in both target runs. The proposal file records each Q2 threshold and both models' per-sample inference latency.

```bash
source env.sh
capture=training_runs/go2_capture_YYYYMMDD-HHMMSS
shadow=$(mktemp -d training_runs/go2_shadow.XXXXXX)
.venv-q1-gpu/bin/python shadow_go2.py q1 \
  training_runs/dreamer_cuda_fix_20261204-205429/q1 "$capture/q1_capture.jsonl" \
  --target red --validate-only --max-gap-s 0.25
.venv-q1-gpu/bin/python shadow_go2.py q1 \
  training_runs/dreamer_cuda_fix_20261204-205429/q1 "$capture/q1_capture.jsonl" \
  --target red > "$shadow/q1_shadow.jsonl"
.venv-q2-gpu/bin/python shadow_go2.py q2 \
  training_runs/vla_500_20261204-211308/q2 "$capture/camera.jsonl" \
  --target red > "$shadow/q2_red_shadow.jsonl"
.venv-q2-gpu/bin/python shadow_go2.py q2 \
  training_runs/vla_500_20261204-211308/q2 "$capture/camera.jsonl" \
  --target blue > "$shadow/q2_blue_shadow.jsonl"
```

For a single still from the preflight, `inspect_frame.py` compares both Q2 target instructions at the baseline threshold without a timestamped export. Use the saved VLA head and local CLIP weights.

```bash
.venv-q2-gpu/bin/python inspect_frame.py "$capture/frame.jpg" \
  --head training_runs/vla_500_20261204-211308/q2/head.pt \
  --weights .external/weights/ViT-B-32.pt > "$shadow/q2_still_comparison.jsonl"
```

## Offline review and future commissioning

- [ ] Keep both policies in offline shadow mode for this session. Both 20,000-step Q1 candidates recorded 0/8 arrivals in the matched navigation suite. Physical closed-loop autonomy remains unapproved for both models. [Simulation experiment](FINAL_Q1_EXPERIMENT.md)
- [ ] Measure the station positions and planned standoff from a marked start. Check sensor registration, sector order, scale, odometry yaw sign and camera facing against known geometry. Record marker swap and lighting conditions. Capture previous accepted commands from the lab logger for any approved operator-controlled recording.
- [ ] Replay frozen checkpoints offline. Compare Q1 range forecasts with persistence using synchronized records, and compare Q2 proposals for both instructions on the same frame and on a marker-swapped capture. Record invalid packets, wrong turns, stops and proposal latency separately from navigation success.
- [ ] Before any separately approved motion trial, demonstrate independent manual override, stop behavior, sensor freshness and command watchdog with the lab supervisor. Verify low physical speed and acceleration limits, obstacle protection and clearance. Stop and return to stationary tests on any dropout, unexpected direction or disagreement between logs and observation.
- [ ] Retain the model configs and checkpoint hashes, raw sensors, timestamps, synchronized footage, operator observations and outcome for every attempt. Record hardware outcomes independently from simulated scores. If the model or safety gates remain unverified, keep the demonstration in offline shadow mode.
