# Repository contents and provenance

## Checkpoints and matched simulation evidence

The tracked checkpoints are project-trained simulation artifacts. The Q1 snapshot directory passed to `evaluate.py` or `forecast.py` contains the model configuration and the complete checkpoint pointer and payload. The Q2 run directory contains the action head, model type and training metrics. Load checkpoints only from trusted project revisions.

| Checkpoint | Directory passed to evaluation | SHA-256 of the model payload |
|---|---|---|
| Q1 pilot | `runs/q1_pilot` | `b577a2dd9865ee6ca52d17a35ab9f85886309ed2d5de0279e02bda6ff5f50bca` |
| Q1 initial trained | `runs/q1_trained` | `fd4299697c457cb3e18eece97bd39e6ef3ff789e9daf1cced49dfceab7458951` |
| Q1 expert-seeded 20,000 steps | `training_runs/q1_seeded_20261205-202527/stages/20000/checkpoint` | `024c24f1a1c9c33e4f133212ecc07b094806da8eaeabf19871ab2bf014c7e6a9` |
| Q1 obstacle-weighted 20,000 steps | `training_runs/q1_final_obstacle_20261205-210118/stages/20000/checkpoint` | `73d046681978098aa7f2437e8b3900b787d33065a7de11f01f32a4af9c9f7982` |
| Q2 reference, 500 epochs | `training_runs/vla_500_20261204-211308/q2` | `26c84b4cf9baeaceb71f43bb2c9881fc4117779b8c5461ab77e1a3d16fc677df` |

The Q2 reference run retains all four machine-readable evaluation suites, including the 7/8 development and 12/20 fresh-environment totals.

The matched Q1 forecast set contains 24 simulated expert trajectories from nominal layouts 720–725 and recovery layouts 732–737. Both 20,000-step runs used that byte-identical set. Verify its SHA-256 manifest before scoring.

```bash
source env.sh
validation=training_runs/q1_overnight_20261204-220831/validation
(cd "$validation" && sha256sum -c SHA256SUMS)
checkpoint=training_runs/q1_final_obstacle_20261205-210118/stages/20000/checkpoint
out=$(mktemp -d)
.venv-q1-gpu/bin/python forecast.py "$checkpoint" "$validation" \
  --all-layouts --platform cpu --out "$out/forecast.json"
.venv-q1-gpu/bin/python evaluate.py q1 "$checkpoint" --device cpu \
  --first 110 --layouts 2 --no-gifs --out "$out/nominal"
.venv-q1-gpu/bin/python evaluate.py q1 "$checkpoint" --device cpu \
  --first 210 --layouts 2 --recovery --no-gifs --out "$out/recovery"
```

## Local artifacts

- The complete experiment directories remain on the training laptop. Unselected snapshots, rolling replay from later runs, duplicate validation copies, GPU diagnostics, transient logs, Python caches, and downloaded dependencies stay local. The selected stage snapshots support inference, and continuing a particular run requires the corresponding full local training directory.
- Set up a clean clone with `bash setup_gpu.sh` and then `source env.sh`. The setup script retrieves pinned dependencies and verifies the OpenAI pretrained weight checksum. It creates project-specific environments.
- `FINAL_Q1_EXPERIMENT.md` documents the CPU segmented training commands and matched comparisons. `TRAINING_INSTRUCTIONS.md` documents simulation collection and evaluation. New runs use fresh directories to preserve earlier evidence.

## External software and materials

- DreamerV3 is loaded from the pinned Hafner et al. upstream source at `e01491fad6434b2245a3b8ca201dd7faedcc458c`. The upstream source checkout retains the MIT license. [DreamerV3 source and license](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c)
- The VLA uses OpenAI CLIP at `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6` under its upstream MIT license. The frozen ViT-B/32 checkpoint is downloaded to `.external/weights` by the setup script. [CLIP source and license](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6)
- The MuJoCo Go2 integration is loaded from `syswonder/robot-unitree-go2-mujoco` at `d6e54647541fb7b048db5d9817457ee11d0e2cf9`. Its notice identifies inherited MIT code, Apache-2.0 Go2 integration code, and BSD-3-Clause Unitree MJCF and meshes. The original license and component notices remain in the downloaded checkout. [Go2 source and notices](https://github.com/syswonder/robot-unitree-go2-mujoco/tree/d6e54647541fb7b048db5d9817457ee11d0e2cf9)
- The earlier team Go2 repositories are references for interface review. The individual submission generates its own station layouts and simulation trajectories and does not bundle the team repositories or course handout.

## Final evidence selection

The final VLA head, its metrics and model type are in `submission/checkpoints/vla_corrective/`. The selected operating threshold is 0.98, recorded with the frozen selection and hash in `submission/evidence/q2/selection.json`. Both Q1 snapshots used for the fresh comparison retain their original tracked paths. [The model manifest](submission/evidence/model_manifest.json) provides their exact hashes and configurations.

The submission includes curated simulator evaluations and the actual selected-model training data in [the dataset index](submission/data/README.md). Q1 training replay contains expert seeding and online model experience. Q2 has expert demonstrations and corrective roll-ins labeled by the teacher. Full evaluation traces, local working copies, and unused checkpoints remain under `training_runs/`. The commands in [the final experiment ledger](FINAL_EXAM_STATUS.md) recreate evaluation scenarios. The ChatGPT Work ZIP and Git bundle stay local, alongside future physical captures.

The public payload consists of Tyler O’Donnell’s individual code, project-trained weights, simulated training and evaluation data, figures, videos, reports and supporting documentation. The exam deck, professor-provided materials, group source checkouts, credentials, dependency caches and physical captures stay outside that payload. The original upstream licenses and notices stay with their independently fetched dependencies. [Repository target](https://github.com/CakeSlime/ENGR6010-FinalExam)
