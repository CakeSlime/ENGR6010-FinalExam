# Unitree Go2 lab quickstart

ENGR 6010 AI in Robotics · Tyler O’Donnell · December 7, 2026

Use local checks, approved stationary recording, offline analysis and evidence export in that order. The capture program uses the lab’s SDK2 camera and DDS sensor readers. The analysis programs replay files and save proposals. Physical motion requires separate supervised commissioning.

## Equipment and layout

Bring the laptop and charger, approved Go2 and remote, lab-approved Ethernet connection, red and blue matte panels, tape measure, removable floor marks and a phone or camera. Ask the supervisor for the robot variant and firmware, approved SDK2/DDS Python interpreter, Ethernet interface and reviewed group repository checkout. The lab supervisor confirms that the LiDAR is already active.

Clear the bay, keep the remote with the operator, and agree on emergency stopping. Keep the Go2 stationary. Arrange both colored panels in the front camera view. Record their dimensions and positions, the marked base pose, floor reference, camera height and lighting. Mark the physical standoff waypoint for each target in the surveyed frame. Change only the panel colors’ positions for the comparison view.

## 1. Local preflight

Run this first in Ubuntu Terminal. It opens no robot connection.

```bash
cd ~/Documents/ENGR6010/ENGR6010-Final-Exam && ./go2_lab.sh preflight
```

Enter the approved lab values. Use the full path to the existing lab SDK interpreter. This check verifies the source and local SDK imports without initializing DDS.

On the preparation laptop, the private reader snapshot is at `.external/go2_lab_group`. Use its full path after the supervisor confirms the pinned interface. On another checkout, use the lab’s reviewed copy instead. The snapshot supplies the readers and configuration. The lab Python still needs SDK2, Cyclone DDS, OpenCV, NumPy and PyYAML.

```bash
read -r -p 'Group repository folder: ' GO2_GROUP_ROOT
read -r -p 'Lab Python interpreter path: ' GO2_LAB_PYTHON
read -r -p 'Approved Ethernet interface: ' GO2_IFACE
export GO2_GROUP_ROOT GO2_LAB_PYTHON GO2_IFACE
./go2_lab.sh preflight
```

## 2. Stationary capture

**Lab approval required.** This bounded eight-second capture opens the approved camera and sensor interfaces. It disables the LiDAR power-on publisher and creates no motion client. Film the actual stationary robot, marker layout and terminal output.

```bash
lab="training_runs/go2_lab_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$lab/phone"
./go2_lab.sh capture "$lab/original"
```

After the operator swaps the markers while the robot remains stationary, run `./go2_lab.sh capture "$lab/marker_swap"`. Each capture saves camera JSONL and JPEGs, LiDAR JSONL and XYZ arrays, odometry JSONL, `capture_summary.json`, and a sibling preflight log. Copy approved uncut phone clips into `"$lab/phone"` and label their activities. Preserve errors and partial captures.

Review distinct samples, max gaps and final host receipt freshness. Review available device timestamps separately, even if host receipts advance. Repeated or regressed device timestamps need investigation. Camera time comes from host receipt. The measured receipt offsets do not establish device-clock synchronization.

## 3. Offline analysis

The wrapper selects frozen checkpoints from the project model manifest. Camera-only analysis runs VLA on the canonical red and blue instructions at the selected threshold. It uses the already prepared project environments and local frozen weights.

```bash
./go2_lab.sh analyze "$lab/original" "$lab/original_analysis"
./go2_lab.sh analyze "$lab/marker_swap" "$lab/swap_analysis"
```

Review `physical_results_summary.md`, the corresponding JSON and `go2_analysis.png`. Use the representative frame and optional raw LiDAR figure and camera GIF. Compare the red and blue proposal directions against the recorded marker positions on the same view. Opposite signed turns alone do not establish the correct choice.

### Q1 calibrated analysis

A sparse Cartesian cloud shows returns but cannot establish clearance where a ray is missing. The lab needs a verified horizontal projection with measured LiDAR height and extrinsics, a verified clock alignment, odometry velocity frame and yaw sign, the registered target waypoint, and the actual accepted-command trace. **If complete calibrated ranges or accepted commands are unavailable, preserve the raw capture and record Q1 analysis as pending.** Do not convert unknown rays to 4 m or invent command values.

| File | Required contents |
|---|---|
| `range36.jsonl` | Each row has `timestamp_s` and `range_m`, 36 finite metre values in [0, 4]. Ray 0 points forward and directions increase leftward every 10°. Use 4 only for a verified clear ray. |
| `commands.jsonl` | Each row has `timestamp_s` and logged `accepted` [forward m/s, yaw rad/s] within the model’s range. The first scan needs a recent recorded zero command before its timestamp. Each transition needs a logged accepted command at or just after its opening scan, within the synchronization limit. Consecutive retransmissions may agree. |
| `calibration.json` | `clock` = `host_monotonic_receipt`, `range_coverage_verified` = true when verified, `calibration_reference` = method and notes, `target` = surveyed color red or blue, `goal_odom_m` = measured [x, y], `velocity_frame` = `odom` or `body`, `yaw_sign` = tested +1 or −1, `step_tolerance_s` and `max_sync_gap_s` = approved positive tolerances below 0.1 s. |
| Recorder output | Preserve `odometry.jsonl` and `capture_summary.json`. Put calibrated records onto the verified shared host monotonic time basis. Keep the provenance and synchronization notes. |

Once these files exist, run the calibrated analysis into a new folder. Use the target associated with the surveyed goal. The 15-step forecast needs at least 23 consecutive observations near the model’s 0.1 s step.

```bash
./go2_lab.sh analyze "$lab/original" "$lab/calibrated_analysis" \
  --calibration "$lab/original/calibration.json" \
  --scan "$lab/original/range36.jsonl" \
  --commands "$lab/original/commands.jsonl" --target red
```

Expect `q1_input/q1_capture.jsonl`, alignment diagnostics, Q1 shadow proposals and, when a full window exists, `q1_forecast.json` and MAE versus persistence at 1, 5 and 15 steps. The analysis uses recorded accepted actions. For a stationary trace it measures stationary prediction. A separately approved human-controlled trace assesses measured motion and remains manual operation.

## 4. Footage and export

- **Q1:** Film the actual stationary robot, surveyed target and captured LiDAR/odometry evidence. Show forecast measurements only if calibrated inputs pass. Describe missing evidence plainly. Label separately approved human-controlled traces as manual operation.
- **Q2:** Film the original view, both spoken instructions and the marker swap. Compare the actual images and logged shadow proposals, including failures. A proposal is not a physical trial outcome.
- Keep raw sensor files, capture notes, calibration and accepted commands, proposal and failure logs, figures, the model manifest and original footage. Keep raw footage local for privacy review.

```bash
./go2_lab.sh export "$lab/original" "$lab/original_analysis" \
  "$lab/original_evidence.zip" --footage "$lab/phone"
```

## Troubleshooting and stopping

| Symptom | Action |
|---|---|
| SDK or source check fails | Use the supervisor’s SDK interpreter and reviewed group checkout. The project’s Q1 and Q2 environments serve offline analysis. |
| Missing NIC, DDS stream or camera | Ask the supervisor to confirm the approved cable, interface, SDK setup, variant, camera service and active LiDAR. Keep the robot stationary and retain the error log. |
| Stale data or unknown range coverage | Preserve the raw data and timing. Investigate device-time and calibration issues before analysis. |
| Inference or forecast fails | Read the model, alignment or forecast log in the new analysis directory. Verify checkpoint paths and local CLIP weights. Retry with a fresh output folder. |

Any future motion requires explicit operator authorization, independent manual override and emergency stopping, commissioned motion limits, communication and sensor checks, an independent watchdog and clear abort criteria. Abort on unexpected motion, stale streams, unverified override, a person entering the bay or disagreement between expected and measured motion. [Detailed checklist](GO2_SUPERVISED_CHECKLIST.md) · [One-page print sheet](LAB_PRINTABLE_CHECKLIST.pdf)
