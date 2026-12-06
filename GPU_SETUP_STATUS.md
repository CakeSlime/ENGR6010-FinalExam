# ENGR 6010 GPU setup status

Deadline is December 8, 2026 at 5:00 PM CST. This setup is for the local simulation only.

## Workspace audit

- The laptop runs native Ubuntu 24.04.5 and Python 3.12.3. Host `nvidia-smi` reported the RTX 4000 Ada, 12,282 MiB of VRAM, driver 580.173.02 and CUDA driver compatibility 13.0. The restricted command sandbox hides the NVIDIA devices and blocks direct package downloads. Host execution is required for installation and GPU verification.
- `setup_sim.sh` installs CPU environments and checks out pinned Go2, DreamerV3 and CLIP source. `env.sh` points both Python environments at those sources and selects EGL for headless rendering. MuJoCo physics and the Go2 gait controller run on the CPU. The GPU runs model computations and the EGL camera renderer reported the RTX 4000 Ada.
- Q1 wraps upstream DreamerV3 size1m. It uses a 43-feature vector (36 range rays, two waypoint offsets, three velocities and two previous commands), a categorical RSSM, prediction heads and an imagined actor/critic with horizon 15. Saved configs select CPU, float32, two sequences per batch, 32-step windows and one environment. The pilot requested 1,600 steps at train ratio 8. The longer run requested 2,600 at ratio 48. Both use 642,542 optimized parameters. Loading a saved run now supports a device override without editing its config.
- Q2 freezes CLIP ViT-B/32 and feeds three image crops and an instruction embedding into the action head. The 39,235-parameter pilot uses CLIP features alone. The 49,027-parameter spatial variant adds instruction-weighted red/blue marker geometry. Both predict bounded forward and yaw commands plus a stop logit. The original trainers moved CLIP to CUDA automatically when available but left the action heads, supervision and optimizer on CPU. Both trainers now accept an explicit device and place the trainable head and batches on that device. Defaults retain every eighth frame plus the last and 200/500 epochs for pilot/spatial. Q2 selects checkpoints using offline validation velocity MAE plus stop error.
- `collect.py` generates simulator-only expert recordings. Q2 groups examples by layout using layout ID modulo 6 and uses only arrival episodes. `forecast.py` conditions on eight preceding observations and recorded actions, then predicts 1-, 5- and 15-step range scans. It supports a separate output file and protects existing scores.

## Verified historical results

All navigation trials below used held-out layouts 110 and 111, red and blue targets.

| Saved evaluation | Arrivals | Timeouts | Collisions |
|---|---:|---:|---:|
| `runs/q1_pilot/heldout/results.json` | 0/4 | 2 | 2 |
| `runs/q1_trained/heldout/results.json` | 0/4 | 3 | 1 |
| `runs/q2/heldout/results.json` | 0/4 | 4 | 0 |
| `runs/q2_spatial/heldout/results.json` | 1/4 | 3 | 0 |
| `runs/expert/heldout/results.json` | 4/4 | 0 | 0 |

Q1's longer run averaged 0.512, 0.473 and 0.530 m scan MAE at 1, 5 and 15 steps. Persistence averaged 0.046, 0.061 and 0.261 m on the same forecast windows. The Q2 spatial checkpoint's offline test scored 0.076 normalized velocity MAE and 92.1% stop accuracy on 38 sampled frames, seven of which were stops. The training split had 21 stops in 147 frames and validation had four in 37. Its three timeouts finished 0.177, 0.280 and 0.188 m from a goal with a 0.16 m acceptance radius. The saved instruction swap reverses yaw for red versus blue and reverses both turns after mirroring the frame.

## GPU dependencies

| Environment | Configuration |
|---|---|
| `.venv-q1-gpu` | JAX and jaxlib 0.4.33 with the CUDA 12 plugin, NumPy 1.26.4, MuJoCo 4.1.0 and pinned CPU-checkpoint support packages |
| `.venv-q2-gpu` | PyTorch 2.6.0+cu126, torchvision 0.21.0+cu126, NumPy 2.5.5, MuJoCo 4.1.0 and pinned CLIP source and weights |

The CUDA 12 wheels provide their runtime dependencies in the environments and match the checkpoint framework versions. The NVIDIA driver supports CUDA 12 applications through backward compatibility. Sources include the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html), [DreamerV3's pinned requirements](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/requirements.txt), [PyTorch's official 2.6.0 wheel matrix](https://pytorch.org/get-started/previous-versions/#v260) and the [NVIDIA CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/).

## Reproduce the installation and verification

Run these commands in an Ubuntu terminal from the project root. Use fresh names for additional smoke runs.

```bash
bash setup_gpu.sh
bash smoke_gpu.sh q1 gpu_verification/q1_recheck
bash smoke_gpu.sh q2 gpu_verification/q2_recheck
```

The smoke script uses a lock to run one GPU pipeline at a time. Q1 disables JAX preallocation and sets its memory fraction to 70%. Q2 keeps CLIP frozen and processes image crops in batches of 12. The script records sampled device-wide memory and utilization, dependency versions, checkpoint inference and short optimizer runs under `gpu_verification/`.

## Training strategy for approval

- Q1 likely needs more diverse experience and more reliable scan prediction. Compare the current reward and action mapping with a variant that avoids the unused negative-forward range. Measure action saturation, near-goal stop requests and collisions. Use more varied starts and safe simulator-only clutter curriculum after verifying the simple task, and compare forecasts against persistence before increasing model size. Keep the original Q1 checkpoint and replay as references.
- Q2's small dataset and expert-only observation distribution leave little recovery experience. Add perturbed starts and expert corrections from drifted simulated states, and sample approach and stop transitions more densely. Calibrate the stop decision using closed-loop validation and log premature stops, marker visibility and oscillation. Retain the separate layout splits. Use a fresh set of seeds for the final test after using 110/111 to diagnose the original failures.
- GPU acceleration helps compute but cannot establish closed-loop improvement. Compare the expert, original policies and any new policies on identical layouts and arrival criteria. Record final distance, collision and timeout counts alongside success.

## Measured Q1 verification

- JAX reported `cuda:0` and a JIT matrix multiplication returned the expected values on that device. MuJoCo 4.1.0 initialized, reset the simulator, rendered a 96 × 160 RGB frame with EGL and executed simulation steps.
- Loaded both saved Q1 checkpoints on CUDA. Each completed 11 finite-action simulator decisions. The pilot and longer checkpoint produced approximately 46.7 and 42.8 warmed decisions/s over ten decisions each, including the simulator step.
- Validated 24 demonstration files with 1,518 aligned frames, actions and rewards. Verified observation/timestamp lengths, finite values, strictly increasing timestamps, normalized command bounds and successful-episode split coverage. Validated 46 Dreamer replay files with 4,300 rows including the bundled Q1 example, checking observations, actions, rewards and reset/terminal array shapes.
- The 120-step run used size1m, one environment, float32, batch size 2, sequence length 16 and train ratio 8. The runner placed both policy and training on `cuda:0`. It logged 16 finite training loss entries. At step 100, it logged 34.8 simulation decisions/s and 278.1 training sequence elements/s. Elapsed training command time was 26.7 s including initialization and compilation. Device-wide memory peaked at a sampled 427 MiB out of 12,282 MiB during the Q1 smoke suite. These short observations leave room for testing longer sequences and additional environments separately.
- The first Q1 check entered while pip was still installing and failed to import MuJoCo. The completed installation and rerun passed. The final lock pins the upstream-recommended CUDA 12.2 compiler wheel and the tested CUDA runtime package versions. See `gpu_verification/q1/smoke.log`, `gpu.csv`, `dependencies.txt` and `train/metrics.jsonl` within the Q1 output directory.

## Measured Q2 verification

- PyTorch 2.6.0+cu126 detected CUDA and returned the correct matrix multiplication result on the RTX 4000 Ada. MuJoCo 4.1.0 reset the scene and rendered the RGB camera in the Q2 environment too.
- Both saved Q2 heads loaded with the checksum-verified CLIP ViT-B/32 encoder and each returned finite actions for 11 simulator decisions. The pilot and spatial policies reached about 43.6 and 40.8 warmed decisions/s, respectively, including rendering and stepping.
- The spatial GPU smoke used stride 32 and three epochs. It processed 81 sampled frames across the three splits, including 53 training frames. CUDA training losses were 1.5663, 1.5143 and 1.4724. Model setup and feature extraction took 2.40 s, about 34 sampled frames/s including setup, and the three-epoch optimizer and validation stage took 0.11 s. PyTorch peaked at 375.5 MiB allocated and 394 MiB reserved. Device-wide memory peaked at a sampled 799 MiB across the Q2 smoke suite. Leave CLIP batches at 12 and spend the available headroom on denser frame coverage before increasing encoder complexity.
- The original pilot trainer also completed one CUDA epoch with finite loss 1.6176. The smoke tests check execution and numerical stability. The held-out navigation scores in this document refer to the saved CPU experiments. See `gpu_verification/q2/smoke.log`, `gpu.csv`, `dependencies.txt` and `train/metrics.json` within the Q2 directory.

## Reproduction checks

- The final pinned installation script was rerun successfully. Both environments passed `pip check`, and the local CLIP file passed SHA-256 verification. The environments occupy about 5.4 GiB (Q1) and 5.1 GiB (Q2) on disk.
- The Q1 CUDA forecast rerun produced all 36 expected rows and confirmed persistence beat the trained model at the three reported horizons. Per-window MAE differed from the CPU result by at most 0.00045 m. The new output is `gpu_verification/q1/forecast.json`. The initial Q1 smoke saved its last checkpoint at step 100. The final script rerun, `gpu_verification/q1_recheck/`, saved step 120 and logged 56 finite loss entries. It reached 34.2 decisions/s and 328.3 training sequence elements/s at step 120, with a sampled peak of 427 MiB and 14.9 s elapsed for the training command with a warm compilation cache.
- The read-only audit checksum manifest verified the existing files under `runs/`, `recordings/`, `Q1_DreamerV3/`, `Q2_VLA/` and `reports/` after testing. Logs and new smoke artifacts are in `gpu_verification/`. The project continues to use the existing driver, system Python and wheel-supplied CUDA packages. The original CPU requirements were preserved. No GitHub push, physical robot command or long training run was performed.

## Training commands for use after approval

Run from the project root. Each training command acquires the same GPU lock as the smoke tests. Launch them sequentially. Start Q1 with the measured smoke configuration and a 5,000-transition budget to test a longer run under the same memory settings. Start Q2 with frozen CLIP, its existing crop batch size of 12, denser frame sampling and an offline validation checkpoint. Treat these as new pilots and compare closed-loop behavior before scaling further.

```bash
source env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.70
export JAX_COMPILATION_CACHE_DIR="$PWD/.external/jax-cache"
mkdir -p gpu_verification
q1_run=$(mktemp -d runs/q1_gpu.XXXXXX)
flock -n gpu_verification/gpu.lock .venv-q1-gpu/bin/python -u train_q1.py \
  --configs size1m --task go2_stations --seed 6010 --logdir "$q1_run/train" \
  --run.steps 5000 --run.envs 1 --run.train_ratio 8 \
  --batch_size 2 --batch_length 16 --report_length 16 --agent.opt.warmup 100 \
  --run.save_every 15 --run.log_every 5 --run.report_every 300 \
  --jax.platform cuda --jax.compute_dtype float32 --jax.prealloc False \
  --logger.outputs jsonl
flock -n gpu_verification/gpu.lock .venv-q1-gpu/bin/python forecast.py \
  "$q1_run/train" recordings --platform cuda --out "$q1_run/forecast.json"
flock -n gpu_verification/gpu.lock .venv-q1-gpu/bin/python evaluate.py \
  q1 "$q1_run/train" --device cuda --first 110 --layouts 2 --out "$q1_run/heldout"
```

```bash
source env.sh
mkdir -p gpu_verification
q2_run=$(mktemp -d runs/q2_gpu.XXXXXX)
clip_weights="$PWD/.external/weights/ViT-B-32.pt"
flock -n gpu_verification/gpu.lock .venv-q2-gpu/bin/python -u train_q2.py \
  recordings "$clip_weights" "$q2_run/train" --device cuda --epochs 100 --stride 4
flock -n gpu_verification/gpu.lock .venv-q2-gpu/bin/python evaluate.py \
  q2 "$q2_run/train" --device cuda --weights "$clip_weights" \
  --first 110 --layouts 2 --out "$q2_run/heldout"
```
