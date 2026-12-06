# Language-guided inspection with a Unitree Go2

ENGR 6010 final exam · Tyler O’Donnell · simulation development package

The red and blue panels occupy a shared lab bay. Q1 receives a numerical waypoint, 0.70 m before the requested panel along the room x-axis. Q2 receives a front camera image and “Inspect the red station” or “Inspect the blue station.” Both drive a physically actuated twelve-joint MuJoCo Go2 with high-level forward and yaw commands. All supplied trials are simulation. For the next lab session, open hardware_preflight.md.

## Reproduction

Use Linux or WSL with Python 3.12, Git and an EGL-capable rendering stack. The two lockfiles reproduce the CPU environment. They are intentionally isolated from the lab's SDK installation. First-time setup downloads the simulator assets, official model source and Python wheels; allow several GB of free space. CLIP retrieves its published ViT-B/32 checkpoint (~338 MiB) on first use.

```bash
bash setup_sim.sh
source env.sh
.venv-q1/bin/python evaluate.py q1 runs/q1_trained --first 210 --out runs/q1_recheck
.venv-q2/bin/python evaluate.py q2 runs/q2_spatial --first 210 --out runs/q2_recheck
```

Evaluation creates per-episode GIFs and a JSON table inside the selected run's heldout folder. Use --out with a new directory to preserve existing evidence. The standard tests used layouts 110 and 111. A different seed gives different locations.

### Q1 · DreamerV3

train_q1.py wraps the authors' unmodified trainer. The encoder accepts 43 floats: 36 range rays (range divided by 4 m), two body-relative goal offsets (divided by 4 m), three body velocities (m/s, m/s, rad/s) and two previous normalized commands. The RSSM predicts a categorical latent conditioned on deterministic recurrent memory. Observation, reward and continuation heads train alongside the imagined actor/critic. The upstream size1m configuration here has 642,542 optimized parameters. Imagination horizon is 15.

The physics advances by 0.1 s per decision. Forward action is clipped to [0,1] and scaled by 0.22 m/s; yaw is clipped to [-1,1] and scaled by 0.45 rad/s. The actor may propose a negative forward value; the applied forward command is then zero. The upstream replay stores actor requests and the vector includes the actual previous normalized command. If using replay for another model, take care to distinguish requests and applies. Episodic rewards are five times waypoint progress in metres minus 0.005 per decision, plus 2 for arrival or minus 2 for collision/fall. Timeout at 200 transitions is a truncation. Arrival requires three consecutive observations within 0.16 m of waypoint, low measured speed and a near-zero forward request. The demonstration expert uses goal geometry, which is excluded from Q2 policy input.

```bash
.venv-q1/bin/python train_q1.py --configs size1m --task go2_stations --logdir runs/q1_new --run.steps 2600 --run.envs 1 --run.train_ratio 48 --batch_size 2 --batch_length 32 --report_length 16 --agent.opt.warmup 100 --run.save_every 8 --run.log_every 10 --run.report_every 300 --jax.platform cpu --jax.compute_dtype float32 --jax.prealloc False --logger.outputs jsonl
.venv-q1/bin/python forecast.py runs/q1_new recordings
.venv-q1/bin/python evaluate.py q1 runs/q1_new --first 110 --layouts 2
```

The upstream logger saves periodic snapshots; the saved agent counters identify the exact checkpoint evaluated. Forecast evaluation uses eight context observations, then imagines with the recorded action sequence. It never passes the future scan to the encoder. Decoder predictions are inverse-symlog transformed before scoring. Errors on 36 rays at horizons 1, 5 and 15 are reported in metres against repeating the final observed scan. The exams' suggested 5,000-step prefill and 64-step windows were reduced for these CPU pilots; richer randomized clutter remains a subsequent experiment. Training and test layouts use the same two-panel scene family.

### Q2 · vision-language-action imitation learning

collect.py records matched expert episodes. recordings/*.npz contains image/action pairs and episode metadata. T RGB frames are aligned to T applied commands and rewards, with T+1 observations and timestamps. The final reason distinguishes termination from truncation. The 12 layouts are divided by layout ID modulo 6: 0–3 for training, 4 for validation and 5 for test. The pilot uses every eighth frame and the last frame. Adjacent frames and siblings from one layout stay in one split.

train_q2_pilot.py freezes CLIP ViT-B/32 and learns spatial fusion, bounded velocity outputs and a stop classifier. train_q2.py additionally measures the two marker colors' visible centroids and extents. It uses similarity to the two allowed instruction embeddings to weight those features and learns the corresponding motion. This version assumes two known marker colors and a known command vocabulary. It uses CLIP crops, instruction embeddings and a learned action head; supervised geometry features are explicitly part of the design. Inference never receives the target waypoint or simulator state. Offline action error uses normalized units. Closed-loop success is independently judged with the same arrival test used for Q1.

```bash
.venv-q2/bin/python collect.py new_recordings --layouts 12
.venv-q2/bin/python train_q2.py new_recordings ViT-B/32 runs/q2_new
.venv-q2/bin/python evaluate.py q2 runs/q2_new --first 110 --layouts 2
.venv-q2/bin/python evaluate.py expert runs/expert_new --first 110 --layouts 2
```

## Attribution and provenance

- Go2 XML, meshes, physically actuated scripted gait and Python controller: syswonder/robot-unitree-go2-mujoco, commit d6e54647541fb7b048db5d9817457ee11d0e2cf9. This is the simulator pinned by Tyler’s individual Test 2 project. Upstream licenses and robot-specific notices accompany the checkout.
- Go2 SDK integration reference: CDJ7/Unitree-Dog-Claude-Dog-, Phase_2_Investigator/real_robot. This development package creates its own two-station scene and collects new data.
- DreamerV3 implementation: danijar/dreamerv3, e01491fad6434b2245a3b8ca201dd7faedcc458c. CLIP: openai/CLIP, d05afc436d78f1c48dc0dbf8e5980a9d471f35f6; ViT-B/32 SHA-256 40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af.
- This AI-assisted implementation is for Tyler to reproduce, review and explain. Q1 and Q2 weights in this package come from the recorded simulation runs. The hardware trials and YouTube links are pending.

For a local, read-only camera test after collecting frame.jpg, run .venv-q2/bin/python inspect_frame.py frame.jpg. Positive yaw requests a left turn. The real robot should stay under operator control during preflight.
