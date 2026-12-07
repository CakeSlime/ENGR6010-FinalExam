"""Generate offline Go2 policy proposals from local sensor recordings."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time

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


def capture_file(root, name):
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Capture asset must stay within its recording folder")
    return path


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


def physical_proposal(action):
    """Apply the simulator's forward-only convention after validating bounds."""
    command = finite_vector(action, 2)
    if np.any(np.abs(command) > 1.000001):
        raise ValueError("Policy proposal outside the normalized command range")
    return np.clip(command, [0, -1], 1) * MAX_SPEED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("q1", "q2"))
    parser.add_argument("run", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--target", choices=COLORS, required=True)
    parser.add_argument("--weights", type=Path, default=Path(".external/weights/ViT-B-32.pt"))
    parser.add_argument("--q2-stop-threshold", type=float, default=0.5)
    parser.add_argument("--validate-only", action="store_true", help="Check records without loading the model")
    parser.add_argument("--max-gap-s", type=float, help="Reject larger gaps between consecutive packets")
    args = parser.parse_args()
    if args.max_gap_s is not None and (not np.isfinite(args.max_gap_s) or args.max_gap_s <= 0):
        parser.error("--max-gap-s must be positive and finite")
    if not 0 < args.q2_stop_threshold < 1:
        parser.error("--q2-stop-threshold must be between zero and one")
    if not args.validate_only:
        try:
            with redirect_stdout(sys.stderr):
                if args.model == "q1":
                    if not (args.run / "config.yaml").is_file() or not (args.run / "ckpt/latest").is_file():
                        raise FileNotFoundError(f"config.yaml or ckpt/latest missing under {args.run}")
                    decide = policy_q1(args.run, platform="cpu", recorded_previous=True)(args.target)
                else:
                    if not (args.run / "head.pt").is_file() or not args.weights.is_file():
                        raise FileNotFoundError(f"head.pt missing under {args.run}, or weights missing at {args.weights}")
                    decide = policy_q2(
                        args.run, str(args.weights.resolve()), device="cpu",
                        stop_threshold=args.q2_stop_threshold,
                    )(args.target)
        except (OSError, ValueError, RuntimeError, AssertionError) as exc:
            parser.exit(1, f"Unable to load {args.model.upper()} model: {exc}\n")

    previous_time = None
    packets = 0
    with args.recording.open() as recording:
        for line_number, line in enumerate(recording, 1):
            try:
                row = json.loads(line)
                timestamp = float(row["timestamp_s"])
                first = previous_time is None
                if not np.isfinite(timestamp) or (not first and timestamp <= previous_time):
                    raise ValueError("Source timestamps must be finite and strictly increasing")
                if not first and args.max_gap_s is not None and timestamp - previous_time > args.max_gap_s:
                    raise ValueError("Recording gap exceeds --max-gap-s")
                if args.model == "q1":
                    camera, obs = None, q1_observation(row, first)
                else:
                    with Image.open(capture_file(args.recording.parent, row["frame"])) as image:
                        camera, obs = RecordedCamera(np.asarray(image.convert("RGB"))), None
                if not args.validate_only:
                    started = time.perf_counter()
                    with redirect_stdout(sys.stderr):
                        action = decide(camera, obs, first, 0.0)
                    inference_ms = 1000 * (time.perf_counter() - started)
                    vx, yaw = physical_proposal(action)
            except (KeyError, OSError, TypeError, ValueError) as exc:
                raise SystemExit(f"{args.recording}:{line_number}: {exc}") from exc
            previous_time = timestamp
            packets += 1
            if args.validate_only:
                continue
            proposal = dict(
                mode="offline_shadow", model=args.model, target=args.target,
                timestamp_s=timestamp, proposed_vx_mps=vx,
                proposed_yaw_radps=yaw, inference_ms=inference_ms,
            )
            if args.model == "q2":
                proposal["stop_threshold"] = args.q2_stop_threshold
            print(json.dumps(proposal, allow_nan=False), flush=True)
    if previous_time is None:
        raise SystemExit(f"No packets in {args.recording}")
    if args.validate_only:
        print(json.dumps(dict(mode="offline_validation", model=args.model, packets=packets)))


if __name__ == "__main__":
    main()
