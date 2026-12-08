# ENGR 6010 final submission status

Tyler O’Donnell · Middle Tennessee State University · Due December 8, 2026, 5 PM CST

## Completed deliverables

- Both official Word reports and their PDF viewing copies. The physical sections use the December 7 Go2 records and preserve the simulation failures. Q1 explicitly answers all three theoretical questions on slide 5. [Reports and evidence](submission/README.md)
- Offline presentation with 16 scenes, genuine stationary hardware views, actual LiDAR timing, the two marker comparisons, measured stopping scores, and a printable shortcut sheet. [Presentation](presentation/README.md)
- The unchanged simulation segments, two captioned physical segments, and two combined MP4s for upload. The combined versions replace pre-lab closing captions with the transition to the recorded physical evidence. [Videos, upload copy and narration](submission/VIDEO_UPLOAD.md)
- An official requirement-by-requirement mapping and course delivery checklist. The instructor’s acceptance of stationary hardware and shadow-mode footage as the real-dog portion remains unconfirmed. [Official requirements](final_reports/ENGR6010_Final_Exam_Requirements_Checklist.md) · [Delivery checklist](submission/FINAL_SUBMISSION_CHECKLIST.md)
- Frozen model manifests, a byte-identical selected Q1 inference snapshot, and the preserved corrective and reference VLA heads. [Checkpoint provenance](submission/evidence/model_manifest.json)

## Evidence and verification

- Q1 fresh reconstruction MAE for obstacle returns decreased from 1.706 m to 0.853 m. Every measured obstacle-forecast horizon improved and aggregate forecasts worsened. The selected policy produced 0/20 arrivals, 11 collisions and nine timeouts in fresh simulation. Real Go2 acquisition collected camera, raw/deskewed LiDAR and odometry. Raw delivery was about 4 Hz with camera off and 1.9 Hz with it on. The measured 10 Mb/s link received about 9.85 Mb/s, briefly negotiated 100 Mb/s eleven times, and logged four receive CRC errors. Network load plausibly contributed. Physical forecast scoring lacked consecutive 10 Hz data, verified calibration and accepted-action records.
- Q2 fresh canonical results were 26/40 for the reference and 31/40 for the corrective model (77.5%, zero collisions). Fresh paraphrase results were 1/20. On 74 additional physical frames, the two upright layouts produced relative instruction steering agreement on 37/37 paired frames, with opposite signs on 3/37. No red stop requests occurred on the 18 near frames. Inference was offline and took about 0.50 s per warmed prompt on CPU. The robot stayed stationary. [Physical sensor and shadow results](submission/evidence/physical/README.md)
- The operator confirmed that measured physical comparisons agreed where made. The submitted figures and tables use recoverable sensor or inference logs. Nominal design dimensions and standoffs remain nominal. Exact tape readings and independent calibration records were unavailable in the workspace.
- Read all eight original slides, including the embedded collection example and three theoretical questions. Rendered and visually inspected the Word reports through LibreOffice. Checked all 16 automated presentation tests, the dummy-window launch, the 16-scene export at 1280 × 720, and physical evidence layouts at 1280 × 720, 1366 × 768, 1920 × 1080 and 1920 × 1200.
- Decoded the simulation and physical videos and checked duration, frames and H.264 playback. Verified the full submitted simulation datasets, loaded the portable Q1 checkpoint with one finite simulated action, ran the offline mock Go2 regression suite, and verified the original physical-record checksums.
- Publication uses verified camera marker crops and derived plots. The original camera recordings, complete cloud payloads, absolute device timestamps, network identifiers and physical logs remain private. Evidence videos use the actual onboard camera and sensor stream. The public demonstrations now include reviewed, muted phone excerpts and the reports and presentation include cropped external photographs. [External media provenance](submission/evidence/physical/external/README.md)

## Repository and handoff

The local deliverable commit is `0d599d9941e3e53debfe67a2fce12c42ec136913`. The public repository is [CakeSlime/ENGR6010-FinalExam](https://github.com/CakeSlime/ENGR6010-FinalExam). The published deliverable tree is byte-identical to that local commit. [Verified GitHub deliverable commit](https://github.com/CakeSlime/ENGR6010-FinalExam/commit/c1379e084f3d959012928793609d540fb3411012)

1. Record optional narration from the two scripts. The captioned videos can also stand alone. Use the reviewed versions linked from the upload guide.
2. Upload both combined MP4s to YouTube, verify their playback in a signed-out browser, and fill both watch-link slots in the [submission index](submission/README.md#youtube-links).
3. Rehearse with `.venv-presentation/bin/python presentation/main.py --fullscreen --offline`. Section 4 jumps to physical evidence.
4. Submit the repository and official Word reports through the Canvas assignment. Include the verified video URLs if Canvas asks for separate links.
