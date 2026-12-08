# Presenter guide

**Autonomous Intelligent Inspection Using the Unitree Go2**

Tyler O’Donnell · ENGR 6010 AI in Robotics · Middle Tennessee State University

Plan about **14 minutes** at the pace below. Use the recorded demonstrations for the main talk. Start in fullscreen with `--offline`. Space or Right advances one build or scene. Left reverses, R restarts the current animation and P holds the current frame. The numbers below are shown in the footer. [Keyboard sheet](KEYS.pdf)

| # | Time | Visual and talking point | What to do |
|---|---:|---|---|
| 01 | 0:25 | Show the simulator camera. Inspection requires a repeatable sensor view. Approaching the correct station without hitting it and then stopping is the engineering problem. | Space |
| 02 | 0:45 | Point from Go2 start to the 0.70 m standoff and 0.16 m arrival zone. Q1 gets the waypoint explicitly. Q2 must infer which station from the image and instruction. | Space |
| 03 | 0:45 | Point to the 36 range rays, two goal coordinates, three body velocities and two previous native actions. The learned actor requests forward and yaw at 10 Hz. | S isolates returns. D shows how signed policy output maps to forward-only motion. |
| 04 | 0:55 | Follow the recurrent state across the arrows. The deterministic state carries history. The categorical state gives alternatives conditioned on that history. Both feed reconstruction, reward and continuation. | A shows posterior with the scan. S removes observation access in the prior. D shows the split-gradient KL objective and why a single Gaussian can be a poor match for separated alternatives. |
| 05 | 0:55 | Compare the signed curve and two neighboring bins. Symlog compresses magnitudes. Interpolation preserves scalar resolution. Bounded per-logit gradients do not guarantee a bounded complete network gradient. | Tap A twice to go negative or S several times to grow magnitude. Tap D to change the bin interpolation. |
| 06 | 0:55 | The actor proposes actions in latent space. Reward and continuation give short-term predictions. The critic bootstraps beyond step 15. The fan illustrates compounding uncertainty. | R replays the rollout. S shows branches. D identifies the estimate of subsequent value. |
| 07 | 0:50 | Expert-seeded replay begins with 24 episodes. The learned policy supplies 20,000 online decisions. Read the matched development table and explain the 3× obstacle weight. | Highlight the selected row. It was fixed before fresh testing. |
| 08 | 1:00 | Compare the same measured scan window and different reconstruction/forecast arrays. The table scores fresh windows separately. Obstacle reconstruction fell from 1.706 to 0.853 m while maximum-range performance and aggregate forecast degraded. | W for reconstruction, then A/S/D for 1/5/15 steps. Point to the persistence column. |
| 09 | 0:55 | Replay the selected learned policy. Layout 1302 red reached 0.012 m of the waypoint, overshot and collided. Passing near the goal is insufficient for the three-decision stop rule. | A and R for the collision. P near the goal. State 0/20 arrivals, 11 collisions and nine timeouts. |
| 10 | 0:50 | Trace front RGB plus text through frozen CLIP, three crops, color-mask geometry and the learned 49,027-parameter forward/yaw/stop head. | Space builds the fusion and action columns. |
| 11 | 0:55 | Explain expert imitation and why policy mistakes expose new views. Corrective labels came from the teacher at those visited states. The 0.98 threshold won on development. | Space twice for corrective roll-ins and development threshold table. |
| 12 | 0:55 | On one recorded image, red and blue turn in opposite directions. When the observed panels swap, the same instruction requests the opposite turn. Latency in this view is for the recorded CPU policy call. | C changes text. M swaps images. B selects the original or corrective head. O restores recorded playback. |
| 13 | 0:50 | Compare 26/40 with 31/40 fresh canonical arrivals, with no canonical collisions. The paraphrase suite is separate and both reached 1/20. Offline action agreement cannot measure a trajectory that changes the next view. | B changes the details column. Space shows paraphrases. |
| 14 | 0:55 | Replay successful red and blue trials. Show a timeout from stopping outside tolerance. After the accepted timeout, compare a paraphrase failure. | T cycles red success, blue success, canonical timeout, paraphrase timeout. P to freeze a near-goal frame. |
| 15 | 1:35 | Show Go2 raw points and odometry. Compare 4 Hz raw camera-off, 1.9 Hz camera-on and 10 Hz required. Under the upright swap, 37/37 pairs had relative steering agreement, with only 3 opposite signs. Red near requested zero stops in 18 frames. | S for observed points, D to replay receipt timing and M then N for the actual camera comparisons. E shows outside views of the stationary setup. O is optional. |
| 16 | 0:30 | Summarize the obstacle-reconstruction trade-off, canonical VLA gain and wording gap. State what the supported evidence can establish. | End here. Q exits. |

## Optional technical discussion

- **Why 15 imagined steps?** At 0.1 s per decision it is about 1.5 s. Recursive world-model errors compound. Continuation handles predicted episode termination, and the critic supplies the bootstrapped value beyond the modeled segment.
- **Does symlog guarantee stable gradients?** No. Sign-preserving compression reduces large regression residuals. Two-hot cross-entropy has bounded derivatives with respect to each logit. Full-network gradients still depend on the learned model and its Jacobians.
- **Why can the weighted model forecast obstacles better yet have higher MAE overall?** The class weights change the optimization trade-off. Maximum-range readings dominate the validation rays. Larger error there raises aggregate MAE even as obstacle error falls.
- **Where did the expert appear?** The Q1 expert initialized replay and supplied known actions for forecast tests. Closed-loop navigation used learned actor outputs. Q2 uses teacher labels on expert and corrective roll-in observations.
- **Why does a low action MAE not guarantee navigation?** Each policy command changes later images and position. Errors compound, and an early stop can lock the policy outside the 0.16 m arrival radius.
- **Can I show new inference?** Start without `--offline` and press L on scene 12. The app measures the fixed input on the local CPU worker and identifies that output as a new measurement. O is the reliable recorded view. The measured simulator trial counts stay the same.

[Theory and experimental references](TECHNICAL_REFERENCE.md) · [Evidence and reports](../submission/README.md)
