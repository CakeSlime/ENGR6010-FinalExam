# Simulation evidence

The parent [final exam status](../FINAL_EXAM_STATUS.md) identifies the selected checkpoints and reports the complete simulation suites. The [Go2 checklist](../GO2_SUPERVISED_CHECKLIST.md) covers stationary capture and offline replay. Physical robot evidence is still pending.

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

The full tables are the performance record. No physical motion evidence is represented in these clips. The `reports/` directory at the repository root holds earlier drafts.
