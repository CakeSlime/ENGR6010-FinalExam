# Q2 narration · Vision–language–action policy

Tyler O’Donnell · ENGR 6010 AI in Robotics · Read over the captioned combined MP4.

| Segment | Narration |
| --- | --- |
| Simulation opening | “This policy uses a front image and a station instruction. Frozen CLIP encodes the three image crops and the text. A learned head uses those features together with red and blue marker geometry to predict forward speed, yaw and a stop score.” |
| Simulation evidence | “Corrective demonstrations and a development-selected stop threshold raised fresh canonical performance from 26 to 31 of 40, with zero collisions. Only one of 20 new-wording trials arrived. The simulation footage includes both successes and failures.” |
| Physical marker swap | “The frozen policy ran offline on real stationary Go2 camera frames. In the two upright layouts, the left marker's prompt gave a more leftward proposal in all 37 pairs. Only three pairs produced opposite directions. The response changes with the instruction, but it does not reliably choose the proper direction.” |
| Far and near comparison | “The near red view requested zero stops in 18 frames. Blue background pixels still activated the mask without a designated blue station. The two physical objects differed in shape and the warmed CPU calls took about half a second each.” |
| Close | “These velocities and stop scores are recorded proposals. Motion control was disabled, so physical navigation and stopping remain unverified.” |
