# ENGR 6010 final exam status

**Tyler O’Donnell · December 7, 2026**
Deadline December 8, 2026 at 5:00 PM CST.

## Selected simulation checkpoints

| Question | Frozen checkpoint | Held-out result |
|---|---|---|
| Q1 | `training_runs/q1_final_obstacle_20261205-210118/stages/20000/checkpoint` | 0/20 arrivals, 11 collisions and 9 timeouts. Obstacle posterior MAE 0.853 m versus 1.706 m for the unweighted reference. |
| Q2 | `submission/checkpoints/vla_corrective/` with stop threshold 0.98 | 31/40 canonical arrivals versus 26/40 for the preserved reference. See the separate paraphrase test below. |

The [model manifest](submission/evidence/model_manifest.json) identifies exact file hashes and links the scores. Use the scored suites for performance claims and the selected clips as illustrations.

## Application

The Go2 is asked to approach and inspect one of two colored panels. The stopping waypoint sits 0.70 m before the target panel in the room frame. Q1 addresses range-based prediction and waypoint navigation with an explicit goal. Q2 addresses visual and language grounding from a front-camera image and an instruction. The same MuJoCo Go2 and scripted gait execute the learned policy’s high-level commands. The goal geometry is used by the simulator, the Q1 observation, the training teacher, and the evaluator. Q2 inference receives the image and text.

Arrival requires three consecutive decisions within 0.16 m of the requested waypoint, planar speed below 0.07 m/s, and forward command below 0.01 m/s. Contact and falls terminate first. Trials time out at 200 decisions. All results in this report are from simulation.

## Q1 · DreamerV3

The pinned size1m agent learns 642,542 optimized parameters. The encoder consumes 43 values: 36 range rays, a 2-D base-frame goal, 3 body velocities and 2 previous applied commands. A recurrent state-space model combines the observation with the previous action. Its categorical latent and recurrent state feed scan, reward and continuation heads. The actor and critic train in latent imagination over 15 steps. The station owns physics and clipping. The normalized forward action is mapped affinely into the native forward-only range, with the same map in replay, evaluation and forecast input.

CPU experiments use float32, batch size 2, sequence length 32, train ratio 8, and fresh processes every 5,000 decisions. Each new seeded experiment begins with 24 simulated expert episodes, 1,476 replay rows and 708 eligible sequences. Online decisions then come from DreamerV3. The replay stores expert commands with the corresponding RSSM context and retains completed chunks through checkpoint resume. The 2× and 3× variants change only the relative reconstruction weight of obstacle returns, normalizing each scan’s total ray weight to 36. The stop-practice variant additionally starts 35% of episodes inside the goal radius for the first 5,000 steps and 15% for the next 5,000, alongside ordinary starts. This change applies only during training.

- The weighted 20,000-step development policy kept moving while avoiding collisions. It traveled 2.450 m on average against 2.143 m for unweighted. Its measured forward speed averaged 0.094 versus 0.099 m/s, and its mean absolute yaw rate was 0.464 versus 0.478 rad/s. The weighted policy had more LiDAR clearance (mean minimum 0.565 versus 0.329 m), but worse mean endpoint error (1.324 versus 0.868 m). Both attained at most one of the three required stopping decisions in the traced development trials.
- Neither of the original 20,000-step runs recorded an online training arrival. Their initial expert data fell to 6.87% of final replay rows. Expert transitions averaged +0.110 reward against about −0.016 unweighted and −0.015 weighted online. The unweighted policy made 191 near-goal stops in 1,199 nearby decisions. The weighted policy made 219 in 1,329. Sampled actor requests often saturated their action bounds, and the learned critic varied little across states along the traced trials.
- The RSSM reacts to actions, but that sensitivity did not guarantee accurate dynamics. Holding the latent sampling key fixed, the 3× model gave aggregate MAE 0.674/0.664/0.763 m at 1/5/15 steps under recorded commands. The no-motion input gave 0.674/0.674/0.725 m when compared against the same observed future. The action sensitivity probe is a counterfactual input comparison against the recorded trajectory. It does not establish what MuJoCo would have done under the altered actions.
- On the prior development traces, warm CPU policy-call latency was about 1.25 ms median and 1.55 ms p95 for the 3× checkpoint. That excludes simulator stepping, RGB generation and plotting. Prior long-duration GPU training encountered Xid 31, so the final experiments used the verified segmented CPU path.

### Matched development results

All scan errors are in metres. Forecast columns are in horizon order 1/5/15. Training time sums the bounded trainer invocations, including their startup, and excludes evaluation.

| Q1 checkpoint | Arrivals | Collisions | Mean final error | Obstacle posterior | Aggregate forecast | Obstacle forecast | Updates / training |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unweighted seeded 20,000 | 0/8 | 5/8 | 0.868 | 1.693 | 0.480/0.500/0.552 | 1.802/1.866/2.017 | 2,500 / 14.88 min |
| 3× obstacle 20,000 | 0/8 | 0/8 | 1.324 | 0.870 | 0.674/0.664/0.763 | 0.946/1.036/1.040 | 2,500 / 14.68 min |
| 2× obstacle 20,000 | 0/8 | 3/8 | 0.899 | 1.227 | 0.586/0.575/0.685 | 1.340/1.455/1.572 | 2,500 / 14.83 min |
| 3× with stop practice 10,000 | 0/8 | 6/8 | 0.613 | 1.026 | 0.755/0.752/0.821 | 1.039/1.123/1.326 | 1,250 / 11.60 min |

The 24 matched scan trajectories and 74 windows gave persistence MAE 0.039/0.125/0.292 m. The 2× run interpolated the forecast tradeoff and reduced collisions relative to the unweighted control. The stop-practice run had three positive online terminal rewards and reached a smaller development endpoint error, with six collisions and zero arrivals at 10,000 steps. The selection was locked before opening fresh scenarios, using arrivals, collisions, endpoint error and obstacle MAE in that order. The 3× 20,000-step model won on development collisions. Its stronger obstacle reconstruction came with worse maximum-range and aggregate forecast error. This is the selected Q1 model for the final evidence. Every development trial timed out.

### Frozen fresh results

The fresh seeds were 1300–1304 nominal and 1400–1404 recovery, for 20 trials per model. The selection and checkpoint hashes were fixed before collecting the test set. The scripted teacher completed all 20 separate known-action collection trials (1,198 transitions, 57 forecast windows).

| Metric | Unweighted seeded 20k | Selected 3× obstacle 20k | Persistence |
|---|---:|---:|---:|
| Navigation arrivals | 0/20 | 0/20 | — |
| Navigation collisions | 12/20 | 11/20 | — |
| Navigation timeouts | 8/20 | 9/20 | — |
| Mean final target error (m) | 1.009 | 0.958 | — |
| Current obstacle reconstruction MAE (m) | 1.706 | 0.853 | — |
| Aggregate forecast MAE h1/h5/h15 (m) | 0.476/0.507/0.560 | 0.671/0.661/0.752 | 0.046/0.131/0.298 |
| Obstacle forecast MAE h1/h5/h15 (m) | 1.791/1.895/2.025 | 0.924/1.065/1.032 | 0.336/0.927/1.950 |
| Maximum-range forecast MAE h1/h5/h15 (m) | 0.363/0.383/0.412 | 0.650/0.625/0.724 | 0.021/0.060/0.130 |

The selected model improved obstacle reconstruction and forecast error, while overall scan prediction and max-range predictions worsened. Fresh collisions fell by one overall, with nominal collisions moving from five to three and recovery collisions from seven to eight. The selected policy traveled 2.161 m per trial compared with 2.152 m for the reference. Its closest-and-stopped count rose from 14 to 22 decisions, and its best arrival hold rose from one to two. The failure at layout 1302 red came within 0.012 m before overshooting and colliding. This remains a demonstration of prediction tradeoffs and learned-policy failure, with no autonomous deployment approval.

[Q1 per-trial evidence](submission/evidence/q1/README.md) contains the hashes, models, ray-class metrics, timing and trajectory slices. The selected `agent.pkl` SHA-256 is `73d046681978098aa7f2437e8b3900b787d33065a7de11f01f32a4af9c9f7982`.

## Q2 · Spatial vision-language-action policy

Frozen CLIP ViT-B/32 has 151,277,313 parameters. The policy encodes three crops and the instruction, multiplies learned projections, and weights measured red and blue marker geometry using the text embeddings. A 49,027-parameter head predicts forward and yaw velocity and a stop logit. The preserved 500-epoch head was evaluated at the original 0.50 sigmoid threshold. It reached 7/8 on its original development layouts and 12/20 on its original fresh layouts. Its offline test had normalized velocity MAE 0.0979 and stop accuracy 89.24%.

Tracing the preserved head on the expanded 24-trial development set showed 17 arrivals. All seven timeouts requested stop while outside the radius. First-stop distances for failures ranged from 0.176 to 0.325 m, and some terminal stop probabilities exceeded 0.99. None of the 24 traces entered the wrong waypoint radius. These are closed-loop symptoms, and the temporally dependent confidence samples do not constitute an independent calibration test.

The corrective experiment warm-starts the same head and keeps CLIP frozen. It adds 36 simulator roll-ins with 2,398 frames from layouts 800–817. The expert supervising each observed state supplied 256 stop labels. In 1,608 frames the teacher action differed from the action executed by the mixed policy/noisy-teacher roll-in, and both are stored separately. The optimiser used 300 epochs, learning rate 0.001, stride 3 and dense final 16 frames. Its train/validation/offline-test split had 2,309/582/588 samples. The objective used velocity MSE plus the original weighted binary stop loss. Corrective offline test MAE was 0.0914 and stop accuracy 86.56%. The language-ablated MAE was 0.2293.

The deployment threshold was selected jointly with the head on development only, by most arrivals, then fewest collisions, then lowest mean final target error. Both the original and corrective heads were considered at 0.50, 0.80, 0.98 and 0.999. The corrective head at **0.98** won with **21/24 development arrivals** versus 17/24 for the original at 0.50. Mean endpoint error fell from 0.155 to 0.127 m. The original head alone scored 16/24 at 0.98, so the operating point is specific to the corrective model. The frozen choice is compared to the unmodified reference on the same new layout seeds and text conditions. The fresh canonical instructions use the trained phrasing. The separate paraphrase suite supplies new actual text embeddings with the same two target colors. The goal and success criterion are identical across suites.

On the selected checkpoint’s first fresh canonical frame, the red and blue instructions requested yaw **+0.446** and **−0.427 rad/s**. Physically swapping the colored panels in the simulator flipped those requests to **−0.429** and **+0.444 rad/s**, with both markers detected in both frames. This single controlled sign test demonstrates language and image dependence for these trained colors. The fresh canonical suite had zero visits to the opposite waypoint radius. The nine selected timeouts each included at least one stop request outside the arrival radius, so near-target handling remains a limitation. Selected canonical inference took 11.45 ms median across per-episode medians with the concurrent CPU evaluation workload. This timing excludes rendering and physics.

The fresh canonical comparison used layouts 900–909 and recovery layouts 1000–1009, red and blue at every layout. The corrective operating point improved arrivals from **26/40 (65%) to 31/40 (77.5%)**. Nominal arrivals increased from 15/20 to 17/20 and recovery arrivals from 11/20 to 14/20. Mean target error fell from 0.155 to 0.137 m. The remaining failures were timeouts and neither model collided in this suite. This closed-loop improvement falls short of the 80% canonical fresh target.

The paraphrase test used nominal layouts 1100–1104 and recovery layouts 1200–1204. Both the reference and selected head reached **1/20**. Mean endpoint error was 0.360 and 0.358 m respectively. On one fixed frame the corrective head retained the correct marker-color weights (above 0.9996) for both paraphrases, while the learned commands shifted. For example, the red paraphrase raised normalized forward output from 0.338 to 0.796 and reduced yaw from 0.990 to 0.269. The language branch recognized the color on that frame, while the policy actions generalized poorly to wording beyond the training templates. Report the canonical results and this limitation separately.

The first final-evaluation shell exited at its tail after writing all four trial tables. A subsequent run of the stable script verified the completed outputs and exited 0. Full data remain in `training_runs/vla_mission/`.

## Physical testing and official requirements

No physical Go2 sensor connection, command, or motion was made. [The supervised checklist](GO2_SUPERVISED_CHECKLIST.md) provides the exact stationary command and the group source hashes checked by the capture adapter. It uses the lab’s approved SDK2/DDS network setup and records camera, LiDAR, and pose/velocity with receipt and available device timing. The code has been verified with fake advancing and stalled streams. Offline Q1/Q2 inference produced valid JSONL from simulated inputs. The selected VLA threshold is supplied explicitly to shadow evaluation.

A supervised lab session still needs the actual Go2 variant and firmware, approved interface and SDK environment, calibrated camera and LiDAR extrinsics, measured body velocities, source-clock alignment and verified conversion to the 36-ray frame. Q1 additionally needs a registered goal and previous accepted command. Physical behavior and autonomous authorization remain outstanding.

The professor’s original prompt and grading rubric were unavailable in the existing workspace and connected sources searched. A requirements-to-evidence crosswalk is pending those materials. Please supply the original prompt and rubric so the remaining official requirements can be mapped without guessing.

## Repository and handoff

The reviewed initial commit is `fa7cd5234710c23b7f7222ad3659437e2df44179`. Its verified local bundle and SHA-256 sidecar are under `training_runs/reviewed_git_backup/`. Commit `8f9d8aa` added the exact matched forecast set and publication notes. A clean clone at that revision reproduced all 222 archived forecast rows. Local experiment and hardware tools are in commit `2fcefa0`.

The public push to the configured GitHub origin was blocked by automatic approval review because the initial committed payload includes named reports, model weights and simulation data. The exact payload confirmation is pending. The local repository and bundle are retained, and no public push occurred. [Publication notes](PUBLICATION_NOTES.md) document pinned third-party attribution, local artifacts, and reproduction.

[Simulation evidence index](submission/README.md) links the figures, measured tables, and clips. Earlier report drafts remain in `reports/`. The compact local ChatGPT Work handoff at `training_runs/ENGR6010_Final_Exam_ChatGPT_Work_20261207.zip` includes this status, figures, selected machine-readable data, clips, source references, and archival copies of those drafts.

## Exact reproduction commands

Run from the repository root with the existing isolated environments and pinned dependencies. New run directories and temporary evaluation outputs preserve prior results.

```bash
source env.sh
q1=training_runs/q1_final_obstacle_20261205-210118/stages/20000/checkpoint
q1_out=$(mktemp -d training_runs/q1_recheck.XXXXXX)
.venv-q1-gpu/bin/python forecast.py "$q1" training_runs/q1_overnight_20261204-220831/validation \
  --all-layouts --platform cpu --out "$q1_out/forecast.json"
.venv-q1-gpu/bin/python trace_q1.py "$q1" "$q1_out/fresh_navigation" \
  --nominal 1300 1301 1302 1303 1304 --recovery 1400 1401 1402 1403 1404

selection=submission/evidence/q2/selection.json
q2=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["portable_checkpoint"])' "$selection")
threshold=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["threshold"])' "$selection")
q2_out=$(mktemp -d training_runs/q2_recheck.XXXXXX)
.venv-q2-gpu/bin/python vla_experiment.py evaluate "$q2" "$q2_out/canonical" \
  --device cuda --suite fresh --threshold "$threshold" --evidence
.venv-q2-gpu/bin/python vla_experiment.py evaluate "$q2" "$q2_out/paraphrases" \
  --device cuda --suite fresh-text --threshold "$threshold" --evidence
```

To regenerate the fresh Q1 forecast set, collect layouts 1300–1304 with `collect.py OUT --first 1300 --layouts 5` and layouts 1400–1404 into the same fresh directory with `collect.py OUT --first 1400 --layouts 5 --recovery`. Both use the local simulator and EGL. Pass that directory to `forecast.py` in place of the matched validation set.

To reproduce training rather than only evaluate the checkpoints:

```bash
./run_q1_overnight.sh new training_runs/q1_reproduce_3x --segmented cpu expert-obstacle
./run_q1_overnight.sh new training_runs/q1_reproduce_2x --segmented cpu expert-obstacle-mid
./run_q1_overnight.sh new training_runs/q1_reproduce_practice --segmented cpu expert-curriculum

./collect_training.sh training_runs/vla_reproduction_data
VLA_RECORDINGS=training_runs/vla_reproduction_data/recordings \
  ./run_vla_experiment.sh dev training_runs/vla_reproduction
./run_vla_experiment.sh final training_runs/vla_reproduction
```

Finish the exam with these comparisons, the official rubric crosswalk once supplied, and the separate stationary sensor capture. Preserve the unsuccessful examples alongside the useful tests.
