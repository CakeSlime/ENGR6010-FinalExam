# Q1 · Predictive navigation with DreamerV3

Start with the project README for isolated CPU environments. At the project root, train_q1.py connects upstream DreamerV3 to the 43-feature Go2 task in station.py; forecast.py scores 1-, 5- and 15-step open-loop forecasts; evaluate.py reloads the learned actor for physical simulation. Configurations, losses, actor counters, policy videos and saved weights belong to the same named run. The student's contributions include the task adapter, sensor and action definitions, reward design and evaluation. The locomotion controller and DreamerV3 algorithm come from the credited upstream repositories.

The data folder contains a real replay chunk from the longer MuJoCo training run. Complete saved chunks belong to runs/q1_trained/replay. Upstream keys include vector, action, reward, reset/terminal flags and model bookkeeping. Within this replay format, observation and reward describe the current state and the action on that row is issued next. The separate demonstration NPZ format associates the action on row t with the transition to observation t+1. Use a trusted local checkpoint only when loading model state.

See reports for the Word report and figures. Check demonstrations for annotated simulated footage. Physical-dog recording and YouTube links require the lab session.
