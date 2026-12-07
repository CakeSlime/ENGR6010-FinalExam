"""Local CPU inference subprocess for the VLA presentation.

Inputs are fixed archived simulator PNGs and hash-checked trained heads.
The worker emits one JSON record and never initializes a robot interface.
"""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "submission/evidence/model_manifest.json"
IMAGES = ROOT / "submission/demonstrations/q2"
WEIGHTS = ROOT / ".external/weights/ViT-B-32.pt"


def options(value, choices):
    return choices if value == "both" else (value,)


def run(args):
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Local CLIP weights missing: {WEIGHTS}")
    manifest = json.loads(MANIFEST.read_text())
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / ".external/CLIP"))
    os.environ["GO2_SIM"] = str(ROOT / ".external/go2")
    from PIL import Image
    import numpy as np
    from station import MAX_SPEED
    from vla_experiment import INSTRUCTIONS, SpatialPolicy, decide

    results = {}
    for model in options(args.model, ("selected", "reference")):
        identity = manifest[f"q2_{'selected' if model == 'selected' else 'baseline'}"]
        checkpoint = ROOT / identity["checkpoint"]
        head = checkpoint / "head.pt"
        digest = hashlib.sha256(head.read_bytes()).hexdigest()
        if digest != identity["head_sha256"]:
            raise ValueError(f"{model} checkpoint hash differs from the frozen manifest")
        started = time.perf_counter()
        policy = SpatialPolicy(checkpoint, str(WEIGHTS), "cpu")
        load_ms = (time.perf_counter() - started) * 1000
        threshold = identity["stop_probability_threshold"]
        results[model] = {"head_sha256": digest, "threshold": threshold, "model_load_ms": load_ms}
        for view in options(args.view, ("original", "swap")):
            name = "original" if view == "original" else "marker_swap"
            image = IMAGES / f"fresh_grounding_{name}.png"
            with Image.open(image) as source:
                frame = np.asarray(source.convert("RGB"))
            results[model][view] = {}
            for target in options(args.target, ("red", "blue")):
                if args.warm:
                    policy.predict(frame, [target])
                durations = []
                for _ in range(args.repeats):
                    started = time.perf_counter()
                    rows, geometry = policy.predict(frame, [target])
                    durations.append((time.perf_counter() - started) * 1000)
                action, probability = decide(rows[0], threshold)
                forward, yaw = map(float, action * MAX_SPEED)
                values = [forward, yaw, probability, load_ms, *durations]
                if not all(map(math.isfinite, values)):
                    raise ValueError("Nonfinite model proposal or timing")
                index = int(target == "blue")
                results[model][view][target] = dict(
                    instruction=INSTRUCTIONS[index],
                    frame=str(image.relative_to(ROOT)),
                    forward_mps=forward, yaw_radps=yaw, stop_probability=probability,
                    stop_requested=bool(probability > threshold),
                    threshold=threshold, inference_ms=statistics.median(durations),
                    timing_samples=len(durations), timing_warm=bool(args.warm),
                    target_visible=bool(geometry[index, 0]),
                )
    return {
        "source": "frozen checkpoints on archived simulator camera frames",
        "device": "cpu", "timing_scope": "policy.predict only; excludes model load and image decode",
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("selected", "reference", "both"), default="selected")
    parser.add_argument("--view", choices=("original", "swap", "both"), default="original")
    parser.add_argument("--target", choices=("red", "blue", "both"), default="red")
    parser.add_argument("--repeats", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--warm", action="store_true")
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            result = run(args)
    except Exception as exc:
        # Keep imports, weights and inference failures visible to the presentation process.
        parser.exit(1, f"Local VLA inference failed: {exc}\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
