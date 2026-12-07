# Q1 narration · DreamerV3 world modeling

Tyler O’Donnell · ENGR 6010 AI in Robotics · Read over the captioned combined MP4.

| Segment | Narration |
| --- | --- |
| Simulation opening | “The task is to approach a named inspection station and hold a useful camera position. DreamerV3 receives 36 LiDAR ranges, a relative waypoint, body velocity and the previous action. It predicts observations, reward and continuation and trains an actor and critic in short imagined rollouts.” |
| Simulation evidence | “Obstacle weighting reduced fresh obstacle reconstruction error from 1.706 to 0.853 meters. Obstacle forecasts improved, while aggregate forecasts worsened and persistence remained stronger overall. The selected policy had zero arrivals, 11 collisions and nine timeouts in 20 fresh navigation trials.” |
| Simulation failure replay | “The learned policy passed very near the goal. Arrival required holding within tolerance for three decisions, so the recorded overshoot and collision remain a failure.” |
| Physical opening | “On the stationary real Go2, SDK2 over Ethernet delivered genuine camera images, raw and deskewed point clouds and odometry. These are actual sensor records.” |
| Physical timing and close | “The raw stream delivered about four clouds per second with the camera off and 1.9 with it on. DreamerV3 needs about ten. Network load plausibly contributed. Without consecutive calibrated scans and accepted-action records, I report no physical forecast score. The learned policy never drove the real robot.” |
