# Five-minute walkthrough for the simulation checkpoint

**First minute — task.** Show the two panels in the camera image. For Q1 the waypoint is supplied numerically. For Q2 the dog sees an image and hears which color to inspect. We reused the Go2 model and scripted locomotion. The new learning happens at the navigation level. The same physical props serve both questions.

**Second minute — Q1.** Open figures/q1.png. Read the left plot as the optimization objective and the right plot as metres of scan prediction error. Explain why a 4 m ray that hits nothing is easy to predict by repeating its last value. Identify one forecast horizon where the learned model helps or falls short. Open forecast.py and show where future actions enter imagination and where observed scans are withheld for scoring.

**Third minute — Q2.** Open the simulation video and runs/q2_spatial/instruction_swap.jsonl. With an identical camera image, the red instruction requests a right turn while blue requests a left turn. Mirroring the frame reverses both signs. The two known colors are an explicit simplifying assumption. CLIP encodes the crops and instructions, and a learned head translates the fused features into motion and stop predictions.

**Fourth minute — experiments.** Show the table of closed-loop trials in each report. The reference controller knows the waypoint. The VLA only sees images and text. Briefly explain one timeout where the dog approached the correct station but missed the preset stopping tolerance. Distinguish the inspected simulation videos from future physical evidence.

**Fifth minute — hardware and limitations.** Explain that a model request must pass an independent real-time clearance, freshness, stop and operator-override check before the dog can move. The physical sensor session is outstanding. State the actual number of successful trials and explain which part needs more data.

## Likely questions

- **What did the world model learn?** It learns dynamics in a latent state that predicts observable features, reward and continuation. Check forecast error and its simple persistence baseline to see how well those learned dynamics transfer to held-out trajectories.
- **Why keep the actor separate from locomotion?** The existing gait translates forward/yaw requests into actuated leg motion. The final exam can then measure navigation and visual grounding without retraining balance.
- **Where does language affect the action?** Inspect the frozen text embedding, spatial crop fusion, and the instruction weights applied to the marker measurements in train_q2.py. The same-frame swap tests both target identity and turn direction.
- **What does a success require?** Three consecutive observations within 0.16 m of the specified stopping point, low measured planar speed and a near-zero forward command. Contact, fall and timeout are recorded separately.
- **Which evidence comes from the real dog?** At this checkpoint none. The data, trained-policy metrics, and clips supplied here originate from MuJoCo.
