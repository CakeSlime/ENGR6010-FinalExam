"""Generate offline Go2 policy proposals from local sensor recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import policy_q1, policy_q2
from station import COLORS, MAX_SPEED


class RecordedCamera:
    def __init__(self, frame):
        self.frame = frame

    def rgb(self):
        return self.frame


def finite_vector(value, size):
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"Expected {size} finite values")
    return vector


def q1_observation(row, first):
    scan = finite_vector(row["range_m"], 36)
    if np.any((scan < 0) | (scan > 4)):
        raise ValueError("Each range must be in [0, 4] metres")
    target = finite_vector(row["goal_body_m"], 2)
    velocity = finite_vector(row["body_velocity"], 3)
    previous = finite_vector(row["previous_applied"], 2) / MAX_SPEED
    if np.any(previous < [0, -1.000001]) or np.any(previous > 1.000001):
        raise ValueError("Previous command is outside the simulated command range")
    if first and np.any(previous != 0):
        raise ValueError("A new Q1 recording must begin with a zero previous command")
    return np.concatenate((scan / 4, target / 4, velocity, previous)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("q1", "q2"))
    parser.add_argument("run", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--target", choices=COLORS, required=True)
    parser.add_argument("--weights", type=Path, default=Path(".external/weights/ViT-B-32.pt"))
    args = parser.parse_args()
    if args.model == "q1":
        decide = policy_q1(args.run, platform="cpu", recorded_previous=True)(args.target)
    else:
        decide = policy_q2(args.run, str(args.weights.resolve()), device="cpu")(args.target)

    previous_time = None
    with args.recording.open() as recording:
        for line_number, line in enumerate(recording, 1):
            try:
                row = json.loads(line)
                timestamp = float(row["timestamp_s"])
                first = previous_time is None
                if not np.isfinite(timestamp) or (not first and timestamp <= previous_time):
                    raise ValueError("Source timestamps must be finite and strictly increasing")
                if args.model == "q1":
                    obs = q1_observation(row, first)
                    action = decide(None, obs, first, 0.0)
                else:
                    with Image.open(args.recording.parent / row["frame"]) as image:
                        camera = RecordedCamera(np.asarray(image.convert("RGB")))
                    action = decide(camera, None, first, 0.0)
                vx, yaw = np.clip(finite_vector(action, 2), [0, -1], 1) * MAX_SPEED
            except (KeyError, OSError, TypeError, ValueError) as exc:
                raise SystemExit(f"{args.recording}:{line_number}: {exc}") from exc
            previous_time = timestamp
            print(json.dumps(dict(
                mode="offline_shadow", model=args.model, target=args.target,
                timestamp_s=timestamp, proposed_vx_mps=vx,
                proposed_yaw_radps=yaw,
            ), allow_nan=False), flush=True)
    if previous_time is None:
        raise SystemExit(f"No packets in {args.recording}")


if __name__ == "__main__":
    main()
