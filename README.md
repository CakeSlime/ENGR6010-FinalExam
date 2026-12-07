# ENGR 6010 · Language-guided inspection with a Unitree Go2

**Tyler O’Donnell · AI in Robotics final exam**

A physically actuated MuJoCo Go2 inspects one of two colored stations. Q1 receives a numerical waypoint and learns a DreamerV3 world model and navigation policy. Q2 receives an RGB image and a text instruction and learns a spatial vision-language-action policy. Both use the same simulated gait controller and success criteria.

| Deliverable | Location |
|---|---|
| Final reports, videos and exam checklist | [Submission index](submission/README.md) |
| Interactive exam presentation | [Python presentation and launch instructions](presentation/README.md) |
| Collected training data and provenance | [Dataset index and verification](submission/data/README.md) |
| Selected checkpoints, scores and commands | [Experiment results](FINAL_EXAM_STATUS.md) · [Checkpoint manifest](submission/evidence/model_manifest.json) |
| Stationary Go2 lab evidence | [Measured sensor and shadow results](submission/evidence/physical/README.md) |
| Demonstration uploads | [YouTube link slots](submission/README.md#youtube-links) |

The selected Q1 policy halved fresh obstacle reconstruction MAE from 1.706 to 0.853 m, with worse aggregate forecasts, 0/20 arrivals and 11 collisions in simulation. The selected Q2 policy achieved 31/40 fresh canonical arrivals versus 26/40 for the reference, with zero canonical collisions and 1/20 paraphrase arrivals.

On the stationary Go2, camera, LiDAR and odometry acquisition worked. Delivered clouds fell short of DreamerV3’s 10 Hz input cadence. The VLA shadow test showed 37/37 relative steering agreements with only 3/37 opposite yaw signs and zero stops on 18 near-red frames. Physical motion stayed disabled.

## Model and task

| | Q1 DreamerV3 | Q2 spatial VLA |
|---|---|---|
| Inference input | 36 normalized LiDAR rays, 2 local goal coordinates, 3 velocities, 2 previous applied commands | Front RGB and a text instruction |
| Learning | Recurrent state-space model with categorical latents, observation/reward/continuation heads, and imagined actor–critic | Frozen CLIP ViT-B/32 image and language encoders plus a 49,027-parameter action head using marker geometry |
| Outputs | Forward motion and yaw | Forward motion, yaw and a learned stop probability |
| Main evidence | Matched posterior and 1/5/15-step forecasts, persistence, and autonomous simulation traces | Teacher-labeled simulation training, development stop calibration, and fresh nominal/recovery and paraphrase trials |

Both use forward commands up to 0.22 m/s and yaw commands up to ±0.45 rad/s in simulation. Decisions are 0.1 simulated seconds apart. Arrival requires three consecutive decisions within 0.16 m of the designated stopping point, planar speed below 0.07 m/s, and forward command below 0.01 m/s. Contact or a fall terminates the episode first, and the limit is 200 decisions. The scripted teacher supplies training demonstrations and a reference. The learned checkpoints use their own policy commands during evaluation.

## Reproduce

On this laptop the isolated environments already exist. On a clean Linux checkout, use Python 3.12, Git and an EGL-capable rendering stack. The setup script fetches exact source commit IDs and verifies the downloaded CLIP weight checksum.

```bash
bash setup_gpu.sh
source env.sh
```

Use segmented **CPU** training for Q1. The RTX 4000 Ada encountered a long-run CUDA Xid 31 fault, and CPU checkpoint resume and training were verified. Use PyTorch **CUDA** for Q2. Test outputs go into fresh directories so earlier evidence stays intact.

- The [frozen portable Q1 inference snapshot](submission/checkpoints/dreamerv3_selected/) uses the original selected config and agent. The [model manifest](submission/evidence/model_manifest.json) records the original location and hashes. Q1 procedure and original weighted ablation are in [FINAL_Q1_EXPERIMENT.md](FINAL_Q1_EXPERIMENT.md). The final handoff documents the additional 2× ablation and stop-practice experiment.
- Use the collected files or regenerate Q2 training data in a fresh directory with `./collect_training.sh training_runs/vla_reproduction_data`. Use `VLA_RECORDINGS=training_runs/vla_reproduction_data/recordings` when running `run_vla_experiment.sh`. See the [dataset index](submission/data/README.md) for the exact offline split and corrective labels.
- [PUBLICATION_NOTES.md](PUBLICATION_NOTES.md) identifies matched validation files, model provenance and upstream licenses. [GPU_SETUP_STATUS.md](GPU_SETUP_STATUS.md), [SATURDAY_STATUS.md](SATURDAY_STATUS.md), and [TRAINING_INSTRUCTIONS.md](TRAINING_INSTRUCTIONS.md) record development and smoke tests.

## Attribution

- Go2 MJCF, meshes, and gait controller use the pinned [syswonder Go2 MuJoCo integration](https://github.com/syswonder/robot-unitree-go2-mujoco/tree/d6e54647541fb7b048db5d9817457ee11d0e2cf9).
- DreamerV3 uses the pinned [Hafner et al. implementation](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). The local changes include the station task, expert replay seeding, and an optional obstacle-weighted observation reduction.
- Image and instruction embeddings use [OpenAI CLIP](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6). The local implementation trains its own navigation and stop head.
- The pinned group Go2 reader referenced in the checklist informed stationary capture preparation. Group sources and the pretrained CLIP weights remain in their respective upstream locations. See [publication notes](PUBLICATION_NOTES.md).
