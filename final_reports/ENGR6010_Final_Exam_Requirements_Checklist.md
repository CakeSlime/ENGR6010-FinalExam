# ENGR 6010 final exam requirements

Tyler O’Donnell · Middle Tennessee State University · December 8, 2026, 5 PM CST

The official Final Exam PowerPoint contains eight slides. Its task/input/action and collection examples guide model design. The direct deliverables appear on slides 5, 6, 7 and 8. The GitHub paths below are relative to [the project repository](https://github.com/CakeSlime/ENGR6010-FinalExam).

| Slide | Requirement | Status and supporting experiment | GitHub path | Remaining student action |
| --- | --- | --- | --- | --- |
| 2–3 | Train a DreamerV3 world model and define observations and outputs | Complete. 43-value vectors and two high-level actions, plus selected 20,000-step trained agent. Matched seeded and obstacle-weighted tests. | [Training](../train_q1.py) · [Q1 results](../submission/evidence/q1/README.md) | — |
| 4 | Collect data in simulation or real world | Complete via simulation. Expert seed and online replay use executed actions and aligned boundaries. Stationary physical data are separate. | [Q1 dataset](../submission/data/README.md) | — |
| 5.1 | Explain deterministic recurrent and stochastic categorical state versus one Gaussian | Complete. Report §4.1 and deck Scene 4. | [Q1 Word](ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell.docx) | — |
| 5.2 | Explain symlog and two-hot stabilization | Complete. Report §4.2 answers for the pinned heads and distinguishes per-logit bounds from full-network gradient stability. | [Q1 Word](ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell.docx) | — |
| 5.3 | Explain a 15-step imagined rollout and critic bootstrap | Complete. Report §4.3 and deck Scene 6. | [Q1 Word](ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell.docx) | — |
| 6 | Q1 collected data in repository folder | Complete. Expert seed and learned online replay with manifest and checksum verifier. | [Q1 training data](../submission/data/README.md) | — |
| 6 | Q1 training code and detailed README | Complete. CPU segmented procedure, matched forecasts, persistence, and frozen checkpoints. | [README](../README.md) · [Q1 experiment](../FINAL_Q1_EXPERIMENT.md) | — |
| 6 | Q1 Word report with organized charts | Complete. Simulation outputs, physical LiDAR/odometry and acquisition timing, and limitations. | [Word](ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell.docx) · [PDF](ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell.pdf) | Submit Word copy in Canvas if requested. |
| 6 | Q1 video showing simulation and real dog, linked from GitHub as YouTube | Simulation and genuine stationary Go2 camera/cloud/odometry evidence are in the combined MP4. The slide does not specify whether stationary hardware evidence satisfies the real-dog portion. The learned policy did not physically navigate. | [Combined MP4](../submission/videos/Q1_DreamerV3_Simulation_and_Physical.mp4) · [YouTube video](https://youtu.be/bso4cYVtg3A) | Include the link in Canvas if requested. |
| 7 | Identify a practical Go2 task and choose a VLA model | Complete. Color-directed inspection with frozen CLIP, spatial geometry and learned act/stop head. | [Q2 Word](ENGR6010_Final_Exam_Q2_VLA_Tyler_ODonnell.docx) · [Model](../train_q2.py) | — |
| 8 | Q2 collected data in repository folder | Complete. Expert and corrective demonstration data are separated and digest-verified. | [Q2 data](../submission/data/README.md) | — |
| 8 | Q2 training code and detailed README | Complete. Training and threshold selection, canonical and paraphrase tests, and offline grounding. | [README](../README.md) · [Training and evaluation](../run_vla_experiment.sh) | — |
| 8 | Q2 Word report with organized charts | Complete. Simulation and stationary offline physical results with actual camera regions, inferred proposals, and limits. | [Word](ENGR6010_Final_Exam_Q2_VLA_Tyler_ODonnell.docx) · [PDF](ENGR6010_Final_Exam_Q2_VLA_Tyler_ODonnell.pdf) | Submit Word copy in Canvas if requested. |
| 8 | Q2 video showing simulation and real dog, linked from GitHub as YouTube | Simulation plus genuine Go2 camera views and stationary shadow outputs are in the combined MP4. Acceptance of stationary shadow evidence as the real-dog portion is up to the instructor. Zero near-red stop requests and no physical navigation are reported accurately. | [Combined MP4](../submission/videos/Q2_VLA_Simulation_and_Physical.mp4) · [YouTube video](https://youtu.be/BGdFS7FU79E) | Include the link in Canvas if requested. |

The presentation is an additional offline demonstration. [Presenter guide](../presentation/PRESENTER_GUIDE.md) · [Physical evidence](../submission/evidence/physical/README.md) · [Canvas and upload steps](../submission/FINAL_SUBMISSION_CHECKLIST.md)
