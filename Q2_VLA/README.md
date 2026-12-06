# Q2 · Trained station inspection

The full demonstration data is in recordings/. The data folder here includes a red/blue pair from the same layout. The first observation is identical for both targets except for goal-related quantities in the Q1 vector. Only RGB and instruction are passed to the VLA. See collect.py for the physics expert and train_q2.py for encoder freezing, marker features, language fusion, imitation loss and split logic. evaluate.py scores complete episodes. inspect_frame.py accepts a real JPEG or simulated episode, runs both commands on the original and mirrored frames, and prints four proposed velocities. It opens no robot connection.

Use bash setup_sim.sh and source env.sh from the root for environment setup. To process your lab photo locally:

```bash
.venv-q2/bin/python inspect_frame.py frame.jpg
```

Recordings cover 12 layouts and a fixed set of marker colors. Matte colored paper on two opaque supports is a physical proxy, so verify appearance with the stationary Go2 camera. Run directories retain both the initial neural head and the version augmented with marker geometry. The report describes frozen and trained components, held-out sample counts, errors and complete trial outcomes.
