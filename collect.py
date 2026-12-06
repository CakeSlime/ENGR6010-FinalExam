"""Collect matched language instructions in independent Go2 physics trajectories."""

import argparse
import json
from pathlib import Path
import numpy as np
from station import COLORS, Station


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--layouts", type=int, default=1)
    p.add_argument("--recovery", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sim = Station()
    try:
        for seed in range(args.first, args.first + args.layouts):
            for color in COLORS:
                file = args.out / f"{seed:04}_{color}.npz"
                if file.exists():
                    raise FileExistsError(file)
                obs = [sim.reset(seed, color, recovery=args.recovery)]
                times = [float(sim.data.time)]
                rgb, actions, rewards = [], [], []
                reason = ""
                while not reason:
                    rgb.append(sim.rgb())
                    command = sim.expert()
                    nxt, reward, reason = sim.step(command)
                    obs.append(nxt)
                    times.append(float(sim.data.time))
                    actions.append(sim.action.copy())
                    rewards.append(reward)
                np.savez_compressed(
                    file,
                    layout=seed,
                    instruction=f"Inspect the {color} station",
                    rgb=rgb,
                    obs=obs,
                    timestamps=times,
                    action=actions,
                    reward=rewards,
                    reason=reason,
                    terminal=reason != "timeout",
                    source="MuJoCo Go2",
                    recovery=args.recovery,
                )
                print(
                    json.dumps(
                        dict(
                            file=file.name,
                            steps=len(actions),
                            reason=reason,
                            final_error_m=float(np.linalg.norm(sim.relative)),
                        )
                    ),
                    flush=True,
                )
    finally:
        sim.close()


if __name__ == "__main__":
    main()
