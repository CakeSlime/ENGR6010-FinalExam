# ENGR 6010 YouTube upload

Use the two combined, captioned MP4 files. Each contains the original simulation segment and a labeled physical segment. The retained originals and the separate physical edits are linked in the [submission index](README.md). Captions carry the technical story. The [Q1 script](../final_reports/ENGR6010_Q1_Video_Narration.md) and [Q2 script](../final_reports/ENGR6010_Q2_Video_Narration.md) are ready for optional student narration.

## Q1 · DreamerV3

**Upload** [Q1_DreamerV3_Simulation_and_Physical.mp4](videos/Q1_DreamerV3_Simulation_and_Physical.mp4)

**Title** ENGR 6010 Final Exam Q1 | DreamerV3 world modeling for Unitree Go2

**Description** Tyler O’Donnell, Middle Tennessee State University. A MuJoCo Go2 learns an obstacle-weighted DreamerV3 world model and waypoint policy. The video shows a recorded collision, matched forecasts and the limits of the learned policy. The physical section shows stationary Go2 camera, LiDAR and odometry evidence and the measured sampling bottleneck. Physical forecast accuracy and autonomous navigation remain unverified. Project repository https://github.com/CakeSlime/ENGR6010-FinalExam

## Q2 · Vision–language–action

**Upload** [Q2_VLA_Simulation_and_Physical.mp4](videos/Q2_VLA_Simulation_and_Physical.mp4)

**Title** ENGR 6010 Final Exam Q2 | Language-guided station inspection with Unitree Go2

**Description** Tyler O’Donnell, Middle Tennessee State University. A frozen CLIP encoder and learned action head guide a simulated Go2 by station color. The selected policy achieved 31/40 fresh canonical arrivals, with zero canonical collisions, and 1/20 paraphrase arrivals. The physical section compares offline proposals on actual Go2 camera views. These figures show relative steering changes and zero stops on the 18 near-red frames. Physical motion control stayed disabled. Project repository https://github.com/CakeSlime/ENGR6010-FinalExam

## Upload and verify

1. In YouTube Studio, upload each combined MP4. Paste the corresponding title and description. Use the visibility allowed by the course and lab. An unlisted upload is usually appropriate when the instructor only needs playback by URL.
2. Open both watch URLs while signed out. Verify that the simulation and physical portions play and that the Go2 integration and shadow-inference labels are visible.
3. Replace both pending watch-URL slots in [the submission index](README.md#youtube-links). The root README links to that table. Commit and push the verified URL change before Canvas submission.
4. Submit the GitHub repository URL and the two official Word reports through the course assignment. Include the individual video URLs if the Canvas form asks for them.

## Rebuild the videos

The original simulator videos remain byte-for-byte copies of the previously verified files. Their archives and traces are under `submission/videos/sources/` and the corresponding simulation evidence folders. The physical videos use curated Go2 camera/sensor assets and screened external phone excerpts. [External media provenance](evidence/physical/external/README.md)

```bash
.venv-q1-gpu/bin/python build_submission_videos.py --out /tmp/engr6010_sim_video_rebuild
.venv-q1-gpu/bin/python build_physical_videos.py --out /tmp/engr6010_physical_rebuild \
  --work /tmp/engr6010_curated_camera_frames \
  --q1-phone submission/evidence/physical/external/go2_q1_phone.mp4 \
  --q2-phone submission/evidence/physical/external/go2_q2_phone.mp4
```
