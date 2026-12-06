# Project handoff

Open reports/ for the two Word drafts and PDF copies, demonstrations/ for the simulation videos, and hardware_preflight.md for the next lab session. See README.md for exact training and evaluation commands.

| Question | Simulation checkpoint | Evidence required from the lab |
|---|---|---|
| Q1 | Saved DreamerV3 state after 1,848 updates. Four held-out waypoint trials: 3 timeouts and 1 collision. Repeating the last scan beat the learned predictor at all three tested horizons. | Capture synchronized sensor and command data. Test predictions using supervised recorded motion; distinguish a physical prediction demonstration from autonomous navigation. A successful physical navigation trial is outstanding. |
| Q2 | Spatial CLIP-based policy completed 1 of 4 held-out trials; 3 timed out. The requested turn reversed for opposite instructions on the same image. | Capture both targets from the Go2 camera, test checkpoint outputs on those images, and verify the complete supervised command/stop interface before attempting closed-loop motion. |
| Baseline | Scripted expert completed all 4 matched simulation trials. | No physical baseline has been recorded. |

The learned policies have not earned autonomous hardware deployment. The current code calls only the simulator. The first lab action is the stationary sensor check. The resulting image, sensor report, hardware interface details and measured layout will determine the next adaptation. No extra hardware purchase is indicated yet.

The project has not been published to GitHub or YouTube. Create or connect the approved individual repository and verify the instructor can open it. Replace the physical-evidence sections of the reports after recording real trials, add verified video links, and run the final submission audit.
