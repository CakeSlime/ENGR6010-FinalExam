# ENGR 6010 final exam submission

| | Question 1 · DreamerV3 | Question 2 · Spatial VLA |
|---|---|---|
| Final Word report | [Q1 report](../final_reports/ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell.docx) | [Q2 report](../final_reports/ENGR6010_Final_Exam_Q2_VLA_Tyler_ODonnell.docx) |
| Simulation video | [Q1 MP4](videos/Q1_DreamerV3_Simulation.mp4) | [Q2 MP4](videos/Q2_VLA_Simulation.mp4) |
| Final YouTube video with physical segment | Pending physical footage and upload | Pending physical footage and upload |
| Narration | [Q1 script](../final_reports/ENGR6010_Q1_Video_Narration.md) | [Q2 script](../final_reports/ENGR6010_Q2_Video_Narration.md) |
| Collected training data | [Q1 expert seeding and online replay](data/README.md) | [Q2 expert and corrective demonstrations](data/README.md) |
| Reproduction and measured results | [Q1 results](../FINAL_EXAM_STATUS.md#q1--dreamerv3) · [Q1 checkpoints and trial data](evidence/q1/README.md) | [Q2 results](../FINAL_EXAM_STATUS.md#q2--spatial-vision-language-action-policy) · [Q2 selection](evidence/q2/selection.json) |

The [model manifest](evidence/model_manifest.json) records the frozen checkpoint paths and SHA-256 hashes. The [exam requirements checklist](../final_reports/ENGR6010_Final_Exam_Requirements_Checklist.md) maps the official slide requirements to evidence. Follow the [final delivery checklist](FINAL_SUBMISSION_CHECKLIST.md) and [video upload instructions](VIDEO_UPLOAD.md) after collecting physical footage. [GitHub repository](https://github.com/CakeSlime/ENGR6010-FinalExam)

The [Python presentation](../presentation/README.md) uses the same frozen experiments and recorded media for offline demonstrations. It includes a [presenter guide](../presentation/PRESENTER_GUIDE.md) and a [printable keyboard sheet](../presentation/KEYS.pdf).

Physical testing remains pending. The [lab quickstart](../LAB_TEST_QUICKSTART.md), [printable checklist](../LAB_PRINTABLE_CHECKLIST.pdf) and [supervised checklist](../GO2_SUPERVISED_CHECKLIST.md) cover stationary capture and offline model proposals.

## Figures

- [Architecture diagrams](figures/model_architectures.png) show inputs, learned components and action outputs for both questions.
- [Q1 training and forecasts](figures/q1_training_and_forecasts.png) compares reconstruction training losses, episode returns and held-out LiDAR forecast MAE. The forecast charts include persistence.
- [Q1 fresh comparison](figures/q1_fresh_comparison.png) shows outcomes, endpoint error, and the matched forecast tradeoff.
- [Q1 trajectories](figures/q1_navigation.png) shows recorded learned-policy paths and goals.
- [Q2 training and navigation comparisons](figures/q2_training_and_results.png) shows threshold selection on development layouts and the frozen comparisons on fresh scenarios.
- [Q2 representative trajectories](figures/q2_navigation.png) show the first success and first failure in the selected fresh suite.
- [Q2 instruction and marker swap](figures/q2_instruction_and_marker_swap.png) shows the original camera frame and the physically swapped simulator scene alongside the two instruction-conditioned turn commands.

[Model manifest](evidence/model_manifest.json), [Q1 trial evidence](evidence/q1/README.md), [Q2 frozen selection](evidence/q2/selection.json), and [Q2 trace summary](evidence/q2/trace_summary.json) provide the machine-readable results.

- [Q1 selected policy overshoots and collides](demonstrations/q1/selected_3x_nominal_1302_red.gif). See the Q1 evidence guide for the matched reference and other failures.
- [Q2 arrival](demonstrations/q2/fresh_900_red.gif) and [Q2 timeout](demonstrations/q2/fresh_905_blue.gif) are examples from the selected canonical suite.
- [Q2 paraphrase timeout](demonstrations/q2/fresh-text_1100_red.gif) and [Q2 paraphrase arrival](demonstrations/q2/fresh-text_1203_blue.gif) illustrate the weaker language transfer.

The full tables are the performance record. All clips above show simulation. Earlier report drafts are in `reports/`.
