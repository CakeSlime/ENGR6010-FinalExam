# Technical reference

**Autonomous Intelligent Inspection Using the Unitree Go2**

Tyler O’Donnell · ENGR 6010 AI in Robotics · Middle Tennessee State University

The task is to approach a stand-off waypoint in front of one of two inspection stations. Q1 receives an explicit goal and a LiDAR-style range scan. Q2 receives a front-camera image and an instruction naming the target color. Both learned policies supply high-level commands to the same simulated Go2 gait controller. The comparative results here come from MuJoCo. [Experiment ledger](../FINAL_EXAM_STATUS.md) · [Model and evidence index](../submission/README.md)

## Q1 · DreamerV3 world model

### Signals and training

| Signal | Meaning |
|---|---|
| Observation, 43 values | 36 horizontal LiDAR rays at 10° spacing and a 4 m range ceiling, 2 body-relative goal coordinates, 3 body velocities, and 2 previous applied commands. The ranges and goal offsets are divided by 4 before encoding. |
| Action, 2 values | Forward request and signed yaw request. The selected task clips policy requests to [−1, 1] and maps forward affinely to [0, 1]. The simulator scales these native requests by 0.22 m/s and 0.45 rad/s. |
| Reward and continuation | A shaped scalar rewards progress and successful stopping, with penalties for collision or fall. A separate head predicts continuation. The training flags distinguish terminal events from a time-limit truncation. |
| Timing | One policy decision every 0.1 s in the simulator. The selected checkpoint trains on 32-decision replay sequences and imagines 15 future decisions. |
| Training inputs | 24 completed scripted expert episodes, 1,476 seed replay rows, followed by 20,000 learned-policy rows. The selected agent has 642,542 optimized parameters. |

Each replay row holds the present observation and the next action request. The observation's last two entries record the already applied previous action. The expert episodes initialize genuine recurrent context from the expert commands. Performance trials use learned-policy actions, with scripted teacher trajectories used separately to provide known-action forecast inputs. The professor's slides suggested a 5,000-step random prefill and 64-step sequences as example settings. This run uses the seed and sequence settings above. [Observation and reward code](../station.py) · [Replay seeds](../q1_expert_replay.py) · [Training data and configuration](../submission/data/README.md)

### 1 · Why deterministic memory and stochastic categorical state?

The recurrent state-space model, or **RSSM**, maintains two complementary quantities. The deterministic vector **hₜ** compresses observation and action history. Given the same previous state and command, the recurrent update returns the same vector. The stochastic state **zₜ** represents uncertain local structure through a distribution. This configuration uses 512 recurrent values and 32 categorical groups with four choices per group. A sample is one active category in each group. Multiple groups can represent combinations of latent properties.

One Gaussian vector is a viable modeling alternative. A unimodal Gaussian has one density mode, so representing several distinct scene explanations may require richer parameterization. A deterministic history plus categorical samples makes persistent memory and alternative interpretations explicit. It also supports repeated open-loop sampling from the same history. The explanatory animation uses a small educational state. The actual agent learns the latent categories without named semantics.

- The encoder turns the observed vector into features. The posterior **q(zₜ | hₜ, xₜ)** uses these current features together with recurrent history. The prior **p(zₜ | hₜ)** can sample the next latent state without the future observation and is used during imagination.
- **KL divergence** measures the mismatch between two distributions. With categorical distributions, **D_KL(q ‖ p) = Σᵢ qᵢ log(qᵢ/pᵢ)**. In the pinned RSSM the dynamics objective moves the prior toward a stop-gradient posterior. The representation objective moves the posterior toward a stop-gradient prior. The losses share the same KL direction and route gradients differently. A free-nats floor reduces the incentive to erase small information differences.
- The observation decoder reconstructs all 43 input channels from the latent state. The reward and continuation heads also read latent features. In the chosen experiment, the reconstruction loss gives obstacle-hit rays 3× the relative weight of clipped or no-return rays, before renormalizing the LiDAR weights to sum to 36. Other observation channels keep their original contribution. [DreamerV3 RSSM at the pinned revision](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/rssm.py) · [Local weighting adapter](../q1_obstacle_loss.py)

### 2 · How do symlog and two-hot targets stabilize learning?

**Symlog** compresses large magnitudes while keeping the sign and the neighborhood around zero. **symlog(x) = sign(x) ln(1 + |x|)** and **symexp(y) = sign(y) (exp(|y|) − 1)**. A magnitude of 1 maps to about 0.693, while a magnitude of 100 maps to about 4.615. The observation head trains scaled features against symlog targets. For scored LiDAR forecasts, apply one inverse transform and multiply the normalized ranges by 4 m. Compression reduces the influence of large-target residuals in regression and does not prove that gradients through the full network are bounded.

**Two-hot** encodes a scalar target as a probability distribution over the two adjacent bins. In an educational example with neighboring bins 2 and 6, a target of 3 gives weights 0.75 at 2 and 0.25 at 6, because the weighted bin mean is 3. The actual reward and value heads use 255 symexp-spaced bin locations. Cross-entropy on the probability targets gives a logit gradient of **pᵢ − yᵢ**, whose magnitude is at most one per logit. Large scalar targets therefore do not directly produce unbounded scalar regression residuals at those heads. The reward and value heads decode the probability-weighted bin values in the original units. The observation head instead uses symlog MSE. [Pinned heads](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/embodied/jax/heads.py) · [Pinned output distributions](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/embodied/jax/outs.py) · [Forecast implementation](../forecast.py)

### 3 · Why train the actor and critic in short latent rollouts?

Starting at a posterior inferred from replay, the **actor** proposes a command, the world model advances a latent step, and the reward and continuation heads predict immediate outcomes. The **critic** estimates discounted value beyond the short rollout. Bootstrapping makes the training target reflect later reward without requiring an accurate simulation of every later decision. The actor adjusts its command distribution to favor advantageous latent trajectories. The critic learns from imagined returns.

The selected 15-step rollout covers 1.5 seconds of simulator time. Repeated model predictions accumulate error, and a 1,000-step imagination would demand both greater computation and accuracy far beyond the tested forecast range. Training starts from many real replay states. During learned-policy evaluation, each actual next observation can update the posterior again. Any uncertainty animation is illustrative. The measured experiment reports forecast errors at selected horizons, with no calibrated interval around each ray. [DreamerV3 agent and imagined actor–critic](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/agent.py) · [DreamerV3 paper](https://arxiv.org/abs/2301.04104)

### How to read the evidence

**MAE** is the average of `|predicted range − measured range|` in metres. Compare aggregate, obstacle-return and ceiling-class errors separately. Classes follow the measured ranges. A measured value below 4 m belongs to the obstacle-return class. A measured value at 4 m represents the ceiling or a no-return ray. **Persistence** predicts that each current measured ray stays unchanged at all future horizons. Static scenes and many ceiling rays make this a strong baseline.

The scan demo uses matched recorded arrays from one known-action window in layout 1300 red. The current reconstruction is assessed after observing the scan. The 1-, 5- and 15-step forecasts use the same initial context and recorded future actions for both agents, then compare each horizon with its corresponding measured future scan. The suite metrics below aggregate 57 windows across 20 separately collected trajectories. Teacher collection and learned navigation are separate experiments. [Unweighted scan](../submission/videos/sources/q1_baseline_scan.json) · [Weighted scan](../submission/videos/sources/q1_selected_scan.json) · [Fresh measurements](../submission/evidence/q1/fresh_metrics.json)

| Fresh forecast metric, metres | Unweighted | Obstacle-weighted | Persistence |
|---|---:|---:|---:|
| Current obstacle reconstruction | 1.706 | 0.853 | — |
| Aggregate MAE at 1 / 5 / 15 steps | 0.476 / 0.507 / 0.560 | 0.671 / 0.661 / 0.752 | 0.046 / 0.131 / 0.298 |
| Obstacle MAE at 1 / 5 / 15 steps | 1.791 / 1.895 / 2.025 | 0.924 / 1.065 / 1.032 | 0.336 / 0.927 / 1.950 |
| Maximum-range MAE at 1 / 5 / 15 steps | 0.363 / 0.383 / 0.412 | 0.650 / 0.625 / 0.724 | 0.021 / 0.060 / 0.130 |

The weighted model improved obstacle reconstruction and obstacle forecasts relative to the reference. Aggregate forecast error increased. The selected learned policy had **0/20 arrivals, 11 collisions and 9 timeouts**. The unweighted reference also had 0/20 arrivals, with 12 collisions and 8 timeouts. In the representative selected layout 1302 red trial the path passed within 0.0122 m, overshot, and collided. Arrival requires staying within 0.16 m, moving below 0.07 m/s planar speed and commanding less than 0.01 m/s forward for three consecutive decisions. Collisions and falls take precedence. [Per-trial evidence and replay](../submission/evidence/q1/README.md)

## Q2 · Vision–language–action policy

**CLIP** contrasts matching and nonmatching image–text pairs during pretraining. Here the frozen CLIP ViT-B/32 supplies separate 512-dimensional image and text features. Three spatial crops preserve location cues. Color-mask centroids and extent provide explicit spatial geometry. The action head conditions crop projections on the text and uses the text's similarity to the two canonical instruction embeddings to weight measured marker geometry. The head has 49,027 trainable parameters and outputs a bounded forward command, signed yaw and stop logit. It does not need the simulator's target coordinate during inference. [CLIP paper](https://proceedings.mlr.press/v139/radford21a.html) · [Head and trainer](../train_q2.py) · [Evaluation and grounding](../vla_experiment.py)

**Imitation learning** fits teacher commands from each image and instruction. The project trains a velocity loss and a weighted binary stop-classification loss. The initial run uses 72 scripted expert episodes. The corrective model warm-starts that head, adds 36 mixed-policy roll-ins and asks the teacher which command it would apply at each visited state. The executed roll-in action and target teacher action differ in 1,608 of 2,398 corrective frames. This broadens coverage to off-reference views the learned policy encounters. The replay includes separate actual and label actions. [Dataset manifest and splits](../submission/data/README.md)

**Stop threshold.** A sigmoid converts the logit to a score in [0,1]. When the score exceeds the model's selected threshold, the executor requests zero forward motion and zero yaw. The 500-epoch reference uses 0.50. Joint head and threshold selection used development rollouts, where the corrective head at 0.98 achieved 21/24 arrivals versus 17/24 for the reference at 0.50. A stop score is model confidence under the observed input and training objective. It is not a certified probability that the physical robot is safe to stop or move. [Frozen selection](../submission/evidence/q2/selection.json)

**Closed-loop evaluation** lets each command change the next camera observation. Compounding errors in steering or stopping can push the robot outside the training views. Offline held-out velocity MAE measures agreement with teacher actions and stop accuracy measures label agreement at the default classification threshold. Offline stop accuracy fell from 89.24% to 86.56% after correction, while fresh canonical arrivals improved from **26/40 to 31/40 (77.5%)**. The selected canonical suite had zero collisions and nine timeouts. This thresholded closed-loop improvement and the offline comparison describe different tests. Both heads achieved **1/20** with held-out paraphrases. The nominal and recovery starts, scene layouts and instructions are documented separately. [Trace summary](../submission/evidence/q2/trace_summary.json) · [Selected canonical results](../submission/evidence/q2/selected_fresh_results.json) · [Selected paraphrase results](../submission/evidence/q2/selected_fresh-text_results.json)

**Grounding probe.** On the same simulated camera frame, the recorded red and blue commands proposed respectively +0.446 and −0.427 rad/s yaw. Swapping the markers in the simulated scene changed those values to −0.429 and +0.444 rad/s. This controls the visual input within each pair and changes the instructed goal. It is evidence of dependence on both modalities in these cases. The paraphrase results bound the claims about transfer to new wording. The reported 11.45 ms median across fresh canonical episode medians measures saved policy calls, excluding rendering and physics. If the presentation runs a new isolated model call, its displayed latency refers to that new measurement. [Recorded grounding probe](../submission/evidence/q2/fresh_grounding.json) · [Latency and outcomes](../submission/evidence/q2/trace_summary.json)

## Sim-to-real and evidence labels

Robot and simulator sensors differ in coverage, pose, calibration, latency, timestamps, and failure modes. Real camera color can shift with exposure or lighting. The simulator's 4 m ray ceiling has a defined meaning and cannot safely stand in for a missing device packet. A valid physical Q1 observation requires a goal in the calibrated body frame, synchronized range and motion, and the previously accepted command. Q2 requires verified front-camera input. Use physical shadow mode as sensor and model integration evidence, with model outputs logged as proposals. Verified physical movement and policy safety are separate questions for supervised commissioning.

The presentation consumes local archival evidence only and never operates a Go2. Any supported genuine physical results must be labeled from the verified capture workflow. Pending results and simulated mock inputs must remain clearly distinguished. [Lab quickstart](../LAB_TEST_QUICKSTART.md) · [Supervised physical checklist](../GO2_SUPERVISED_CHECKLIST.md)

## Presentation design attribution

The interface and demonstrations are original to this project. Read-only review of Aidan J. Martin's reading assignments informed the use of progressive reveals, matched experiments, explicit measurement labels, presenter-controlled playback, and headless layout checks. [Optical Flow](https://github.com/aidanjmartin/ENGR6010_Exam1/tree/main/reading_assignments/ra1_optical_flow) · [GrabCut](https://github.com/aidanjmartin/ENGR6010_Exam1/tree/main/reading_assignments/ra2_grabcut) · [Model-Less Control](https://github.com/aidanjmartin/ENGR6010_Exam1/tree/main/reading_assignments/ra3_model_less_control)
