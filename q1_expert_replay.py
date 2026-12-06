"""Seed Q1 replay with simulator expert episodes before online training starts."""

from collections import Counter

import jax
import numpy as np

from station import COLORS, Station
from train_q1 import native_to_policy


def seed_expert_replay(replay, agent, *, layouts):
    """Insert complete, independent episodes with real Dreamer posterior context."""
    if layouts < 1:
        raise ValueError("Expert replay requires at least one layout")
    if len(replay) or int(agent.n_actions):
        raise ValueError("Expert replay can only seed a fresh run")

    rng = np.random.default_rng([agent.config.seed, 0x455850])
    reasons = Counter()
    rows = 0
    station = Station()
    try:
        for layout, seed in enumerate(rng.integers(2**31, size=layouts)):
            for index, color in enumerate(COLORS):
                # Worker zero is reserved for the online learned policy.
                worker = 1 + layout * len(COLORS) + index
                recovery = bool((layout + index) % 2)
                vector = station.reset(int(seed), color, recovery=recovery)
                reward, reason, first = np.float32(0), "", True
                carry = agent.init_policy(1)
                while True:
                    observation = dict(
                        vector=vector,
                        reward=reward,
                        is_first=first,
                        is_last=bool(reason),
                        is_terminal=bool(reason and reason != "timeout"),
                    )
                    batch = {key: np.asarray(value)[None] for key, value in observation.items()}
                    carry, _, context = agent.policy(carry, batch, mode="train")
                    command = np.zeros(2, np.float32)
                    if not reason:
                        native = np.asarray(station.expert(), np.float32)
                        command = native_to_policy(native)
                    replay.add(
                        dict(observation, action=command, **{
                            key: value[0] for key, value in context.items()
                        }),
                        worker,
                    )
                    rows += 1
                    if reason:
                        reasons[reason] += 1
                        break

                    # The posterior at the next observation must use the expert
                    # action just executed, rather than the sampled policy action.
                    previous = carry[-1]["action"][0]
                    carry = (*carry[:-1], {
                        "action": [jax.device_put(command, previous.sharding)]
                    })
                    vector, reward, reason = station.step(native, shape_stop=True)
                    first = False
    finally:
        station.close()
        with agent.n_actions.lock:
            agent.n_actions.value = 0

    if not len(replay):
        raise RuntimeError("Expert episodes produced no eligible replay sequences")
    print(f"Expert replay: {sum(reasons.values())} episodes, {rows} rows, "
          f"{len(replay)} sequences, outcomes {dict(reasons)}", flush=True)
