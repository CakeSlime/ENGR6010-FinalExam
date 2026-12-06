"""Launch the pinned upstream DreamerV3 runner on the Go2 station environment."""

import os
from pathlib import Path

import elements
import numpy as np
import embodied
from dreamerv3 import main as upstream
from station import COLORS, Station


IMPROVED_TASK = "go2_stop"
OBSTACLE_TASK = "go2_stop_obstacle"
AFFINE_TASKS = (IMPROVED_TASK, OBSTACLE_TASK)
NATIVE_LOW = np.array([0.0, -1.0], np.float32)
NATIVE_HIGH = np.ones(2, np.float32)


def policy_to_native(action):
    """Match the pinned NormalizeAction wrapper for the improved task."""
    return (np.clip(action, -1, 1) + 1) / 2 * (NATIVE_HIGH - NATIVE_LOW) + NATIVE_LOW


def native_to_policy(action):
    return 2 * (action - NATIVE_LOW) / (NATIVE_HIGH - NATIVE_LOW) - 1


class StationEnv(embodied.Env):
    def __init__(self, seed, diverse=False, improved=False):
        self.sim = Station()
        self.rng = np.random.default_rng(seed)
        self.done = True
        self.diverse = diverse
        self.improved = improved

    @property
    def obs_space(self):
        return {
            "vector": elements.Space(np.float32, (43,)),
            "reward": elements.Space(np.float32),
            **{k: elements.Space(bool) for k in ("is_first", "is_last", "is_terminal")},
        }

    @property
    def act_space(self):
        return {
            "action": elements.Space(
                np.float32, (2,), NATIVE_LOW if self.improved else -1,
                NATIVE_HIGH if self.improved else 1,
            ),
            "reset": elements.Space(bool),
        }

    def step(self, action):
        first = self.done or bool(action["reset"])
        if first:
            seed = int(self.rng.integers(2**31))
            color = self.rng.choice(COLORS)
            recovery = self.diverse and self.rng.random() < 0.65
            near_goal = self.improved and self.rng.random() < 0.2
            x = self.sim.reset(seed, color, recovery=recovery, near_goal=near_goal)
            reward, reason = 0.0, ""
        else:
            x, reward, reason = self.sim.step(action["action"], shape_stop=self.improved)
        self.done = bool(reason)
        return dict(
            vector=x,
            reward=np.float32(reward),
            is_first=bool(first),
            is_last=self.done,
            is_terminal=self.done and reason != "timeout",
        )

    def close(self):
        self.sim.close()


def make_env(config, index, **kwargs):
    env = StationEnv(
        config.seed + index, diverse=config.task in ("go2_diverse", *AFFINE_TASKS),
        improved=config.task in AFFINE_TASKS,
    )
    return upstream.wrap_env(env, config)


if __name__ == "__main__":
    upstream.make_env = make_env
    make_agent = upstream.make_agent
    local_clock = embodied.LocalClock
    seed_agent = None

    def checked_agent(config):
        global seed_agent
        if config.task == OBSTACLE_TASK:
            from q1_obstacle_loss import make_obstacle_agent

            agent = make_obstacle_agent(make_agent, config)
            print("Q1 reconstruction: obstacle returns receive 3x relative LiDAR weight")
        else:
            agent = make_agent(config)
        if config.task in AFFINE_TASKS:
            # The pinned runner uses the same clock type for logs and saves.
            # Flush both at the requested boundary, even before their next tick.
            def final_step_clock(every, first=False):
                clock = local_clock(every, first)

                def due(step=None, skip=None):
                    if every > 0 and not skip and step is not None:
                        if int(step) >= config.run.steps:
                            return True
                    return clock(step, skip)

                return due

            embodied.LocalClock = final_step_clock
            train = agent.train

            def checked_train(carry, data):
                carry, outputs, metrics = train(carry, data)
                for key, value in metrics.items():
                    if key.startswith("loss/") and not np.isfinite(value).all():
                        raise FloatingPointError(f"Nonfinite Dreamer training loss: {key}")
                return carry, outputs, metrics

            agent.train = checked_train
            seed_agent = agent
        return agent

    make_replay = upstream.make_replay

    def durable_replay(config, *args, **kwargs):
        replay = make_replay(config, *args, **kwargs)
        if config.task in AFFINE_TASKS:
            replay.save_wait = True
            layouts = int(os.environ.get("Q1_EXPERT_LAYOUTS", "0"))
            if layouts:
                if (Path(config.logdir) / "ckpt/latest").exists():
                    raise ValueError("Expert replay can only seed a fresh run")
                from q1_expert_replay import seed_expert_replay

                seed_expert_replay(replay, seed_agent, layouts=layouts)
        return replay

    upstream.make_agent = checked_agent
    upstream.make_replay = durable_replay
    upstream.main()
