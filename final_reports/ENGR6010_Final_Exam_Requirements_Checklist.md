# ENGR 6010 final exam requirements checklist

Tyler O’Donnell · Middle Tennessee State University

Due December 8, 2026, at 5:00 PM CST

This checklist maps the eight slides in *Final Exam.pptx* to the handoff. Slides 6 and 8 list the deliverables. Slides 2–5 and 7 specify the technical work. The project handoff and experiment notes document implementation and results. The PowerPoint is the official instruction source.

| Slides | Requirement | Local evidence | Status |
|---|---|---|---|
| 2–4 | Train a DreamerV3 world model and describe its inputs, outputs and data collection | [Q1 Word report](ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell.docx) and [Q1 evidence](../submission/evidence/q1/README.md) | Complete for simulation. The report documents the actual replay prefill, 32-step sequences and scene variation. |
| 5 | Answer the three DreamerV3 theory questions | [Q1 Word report](ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell.docx) | Complete. |
| 6 | Put Q1 training data in a GitHub folder | [Expert seed, online replay and manifest](../submission/data/README.md) | The selected-run corpus is packaged for publication. Verify availability at the final GitHub commit. |
| 6 | Include DreamerV3 training code and a detailed README on GitHub | [Training entry point](../train_q1.py), [segmented runner](../run_q1_overnight.sh) and [root README](../README.md) | Local code and documentation present. GitHub publication pending. |
| 6 | Provide a clear Word report with charts | [Q1 Word report](ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell.docx) | Simulation report complete. Physical results section awaits measurements. |
| 6 | Link a video showing simulation and the real dog on YouTube from the repo | [Q1 simulation video](../submission/videos/Q1_DreamerV3_Simulation.mp4) and [Q1 narration](ENGR6010_Q1_Video_Narration.md) | Simulation video ready. Actual Go2 footage, combined video and YouTube link pending. |
| 7 | Define a practical robot task and select a suitable VLA | [Q2 Word report](ENGR6010_Final_Exam_Q2_VLA_Tyler_ODonnell.docx) | Complete. The task is instruction-guided inspection of one of two color-marked stations. |
| 8 | Put Q2 training data in a GitHub folder | [Expert and corrective demonstrations and manifest](../submission/data/README.md) | The selected-run corpus is packaged for publication. Verify availability at the final GitHub commit. |
| 8 | Include VLA training code and a detailed README on GitHub | [Training entry point](../train_q2.py), [corrective experiment runner](../run_vla_experiment.sh) and [root README](../README.md) | Local code and documentation present. GitHub publication pending. |
| 8 | Provide a clear Word report with charts | [Q2 Word report](ENGR6010_Final_Exam_Q2_VLA_Tyler_ODonnell.docx) | Simulation report complete. Physical results section awaits measurements. |
| 8 | Link a video showing simulation and the real dog on YouTube from the repo | [Q2 simulation video](../submission/videos/Q2_VLA_Simulation.mp4) and [Q2 narration](ENGR6010_Q2_Video_Narration.md) | Simulation video ready. Actual Go2 footage, combined video and YouTube link pending. |

## Before submission

- [ ] Complete the supervised stationary Go2 preflight. Save the capture and shadow inference results and enter the measured outcomes in the physical sections. Identify stationary shadow testing as such in the video. [Supervised Go2 checklist](../GO2_SUPERVISED_CHECKLIST.md)
- [ ] Record the actual hardware footage available under lab approval. Label the hardware activity, supervision and measured outcomes accurately. The Q1 policy has zero fresh arrivals and eleven collisions in simulation and remains unapproved for autonomous hardware movement.
- [ ] Add the final YouTube URLs to each question’s README when the videos exist and verify viewer access.
- [ ] Include the final training data and both updated Word reports in the delivery. Verify the approved repository contents, links and access after publication. [Publication notes](../PUBLICATION_NOTES.md) · [Intended GitHub repository](https://github.com/CakeSlime/ENGR6010-FinalExam)
