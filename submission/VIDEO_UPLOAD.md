# ENGR 6010 demonstration videos

These captioned MP4s are the completed **simulation segments**. Both are silent, so the captions can stand alone or accompany your own narration. They preserve the historical clips in `demonstrations/`. No physical test or YouTube upload has occurred.

| Question | Simulation segment | Narration reference | Final YouTube URL |
| --- | --- | --- | --- |
| Q1 | [DreamerV3 simulation](videos/Q1_DreamerV3_Simulation.mp4) | [Q1 narration](../final_reports/ENGR6010_Q1_Video_Narration.md) | Pending |
| Q2 | [Vision-language-action simulation](videos/Q2_VLA_Simulation.mp4) | [Q2 narration](../final_reports/ENGR6010_Q2_Video_Narration.md) | Pending |

## Q1 upload draft

**Title**

ENGR 6010 Final Exam Q1 | DreamerV3 world modeling for Unitree Go2

**Description**

Tyler O’Donnell · Middle Tennessee State University · ENGR 6010 AI in Robotics

A DreamerV3 world model predicts LiDAR ranges and controls waypoint navigation in a MuJoCo Unitree Go2 simulation. This segment shows the 43-value observation, forward and yaw commands, measured and reconstructed rays, future forecasts and persistence, and an actual learned-policy overshoot and collision. Obstacle-weighted reconstruction reduced fresh obstacle-ray posterior MAE from 1.706 m to 0.853 m. Aggregate forecast error increased. The selected policy recorded 0 arrivals, 11 collisions and 9 timeouts in 20 fresh simulator trials.

Physical Go2 segment and measured evidence: add only after supervised testing. The simulation result provides no autonomous hardware approval.

Project repository: https://github.com/CakeSlime/ENGR6010-FinalExam

| Time | Chapter |
| --- | --- |
| 0:00 | Task and simulator |
| 0:05 | Observations and actions |
| 0:13 | Measured and reconstructed LiDAR |
| 0:24 | Measured future scans, model predictions and persistence |
| 0:36 | Frozen test results |
| 0:47 | Learned-policy overshoot and collision |
| 1:08 | Conclusion and physical status |

## Q2 upload draft

**Title**

ENGR 6010 Final Exam Q2 | Language-guided station inspection with Unitree Go2

**Description**

Tyler O’Donnell · Middle Tennessee State University · ENGR 6010 AI in Robotics

A simulated Go2 uses front-camera images and language to navigate to a red or blue inspection station. The frozen CLIP ViT-B/32 and learned action head produce forward, yaw and stop outputs. The segment shows successful learned trials for both colors, the same-image instruction test, the marker-swap probe and two observed timeout patterns. Corrective demonstrations and a development-selected stop threshold improved fresh canonical arrivals from 26/40 to 31/40. The selected model had zero collisions in that simulator suite. Both heads reached 1/20 with the tested new phrasings.

Physical Go2 segment and measured evidence: add only after supervised testing. Label stationary shadow proposals separately from issued commands or movement.

Project repository: https://github.com/CakeSlime/ENGR6010-FinalExam

| Time | Chapter |
| --- | --- |
| 0:00 | Task and learned policy |
| 0:05 | Red and blue successful learned trials |
| 0:18 | Same-image instruction and marker-swap probes |
| 0:29 | Corrective model improvements |
| 0:39 | Canonical timeout and premature stopping |
| 0:50 | Unseen instruction wording |
| 1:03 | Conclusion and physical status |

## Finish and verify the uploaded links

1. Append the actual approved physical footage when available. State whether the robot was stationary, manually controlled or physically operated under a separately approved test. Preserve the simulation captions and distinguish offline proposals from measured behavior.
2. Add your narration using the reference scripts and the timing tables above. Adjust chapter times if editing changes either simulation segment.
3. Upload the finished videos through your YouTube account using a visibility setting your instructor can access. Open each link in a signed-out browser and check playback and visibility.
4. Replace the pending slots above and in the [submission index](README.md). Add those same final URLs to the root [project README](../README.md), under the simulation and physical evidence links. Update the final submission checklist only after verifying playback.

## Provenance and rebuild

- Q1 replay footage and trial telemetry come from the archived [Q1 evidence](evidence/q1/README.md). The single plotted window is layout 1300 red at decision 7. Both models reproduced the archived errors for that window before rendering. [Unweighted rays](videos/sources/q1_baseline_scan.json) · [Obstacle-weighted rays](videos/sources/q1_selected_scan.json)
- The Q2 red, timeout and grounding footage comes from the archived [Q2 evidence](evidence/q2/). The blue arrival is a repeat of the scored layout 900 trial with the frozen corrective checkpoint. It arrived in 110 decisions with the same 0.0731346602 m endpoint error as the archived row. [Blue replay evidence](videos/sources/q2_fresh_900_blue_results.json)
- The local dates, thresholds and checkpoint hashes are recorded in the [model manifest](evidence/model_manifest.json). Graphics and footage are project-generated. [Simulation integration and source credits](../PUBLICATION_NOTES.md)

Rebuild both simulation segments into a new directory using the verified Q1 environment. The generator uses archived evidence and PyAV to make H.264 MP4s. It performs no model training and needs no robot connection.

```bash
.venv-q1-gpu/bin/python build_submission_videos.py --out /tmp/engr6010_video_rebuild
```
