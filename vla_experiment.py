"""Trace, calibrate and gather corrective labels for the simulated spatial VLA."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import clip
import mujoco
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from markers import marker_geometry
from station import COLORS, MAX_SPEED, Station
from train_q2 import ActionHead, crops

DEVELOPMENT = [(110, 6, False), (210, 6, True)]
HELD_OUT = [(900, 10, False), (1000, 10, True)]
INSTRUCTIONS = [f"Inspect the {color} station" for color in COLORS]
PARAPHRASES = ["Check the red panel", "Go inspect the blue marker"]
PARAPHRASE_LAYOUTS = [(1100, 5, False), (1200, 5, True)]


class SpatialPolicy:
    def __init__(self, run, weights, device):
        torch.set_num_threads(2)
        self.device = device
        self.encoder, self.preprocess = clip.load(weights, device=device, jit=False)
        self.head = ActionHead().to(device)
        self.head.load_state_dict(torch.load(run / "head.pt", map_location=device, weights_only=True))
        self.head.eval()
        with torch.inference_mode():
            self.text = normalize(self.encoder.encode_text(
                clip.tokenize(INSTRUCTIONS + PARAPHRASES).to(device)
            ).float())
            self.weights = (200 * (self.text @ self.text[:2].T)).softmax(-1)

    @torch.inference_mode()
    def predict(self, frame, colors, *, paraphrase=False):
        images = torch.stack([self.preprocess(crop) for crop in crops(frame)]).to(self.device)
        visual = normalize(self.encoder.encode_image(images).float())
        geom = marker_geometry(frame)
        geometry = torch.from_numpy(geom).to(self.device)
        indexes = [COLORS.index(color) + (2 if paraphrase else 0) for color in colors]
        pred = self.head(
            visual[None].expand(len(colors), -1, -1), self.text[indexes],
            geometry[None].expand(len(colors), -1, -1), self.weights[indexes],
        ).cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError("Nonfinite VLA action")
        return pred, geom


def decide(pred, threshold):
    probability = 1 / (1 + np.exp(-np.clip(float(pred[2]), -80, 80)))
    action = np.zeros(2, np.float32) if probability > threshold else pred[:2]
    return action, float(probability)


def episode(sim, policy, seed, color, recovery, threshold, capture, limit, paraphrase):
    obs = sim.reset(seed, color, recovery=recovery)
    initial = float(np.linalg.norm(sim.relative))
    destination = sim.goal.copy()
    other = COLORS[1 - COLORS.index(color)]
    other_goal = sim.data.body(other).xpos[:2].copy() - [0.70, 0]
    initial_xy = sim.data.body("base_link").xpos[:2].copy()
    record, frames = [], []
    reason = ""
    first_frame = None
    while not reason:
        frame = sim.rgb()
        if first_frame is None:
            first_frame = frame.copy()
        started = time.perf_counter()
        rows, geometry = policy.predict(frame, [color], paraphrase=paraphrase)
        latency = time.perf_counter() - started
        pred = rows[0]
        action, probability = decide(pred, threshold)
        if capture and sim.ticks % 3 == 0:
            frames.append(Image.fromarray(frame))
        next_obs, reward, reason = sim.step(action)
        xy = sim.data.body("base_link").xpos[:2].copy()
        record.append(dict(
            step=sim.ticks, x=float(xy[0]), y=float(xy[1]), target_m=float(np.linalg.norm(sim.relative)),
            other_goal_m=float(np.linalg.norm(other_goal - xy)),
            raw_vx_mps=float(pred[0] * MAX_SPEED[0]), raw_yaw_radps=float(pred[1] * MAX_SPEED[1]),
            commanded_vx_mps=float(sim.action[0] * MAX_SPEED[0]),
            commanded_yaw_radps=float(sim.action[1] * MAX_SPEED[1]),
            measured_vx_mps=float(sim.velocity[0]), measured_vy_mps=float(sim.velocity[1]),
            measured_yaw_radps=float(sim.velocity[2]), lidar_min_m=float(4 * obs[:36].min()),
            target_visible=bool(geometry[COLORS.index(color), 0]),
            stop_probability=probability, stop_requested=bool(probability > threshold),
            arrival_hold=sim.hold, reward=float(reward), inference_ms=1000 * latency,
        ))
        obs = next_obs
        if not reason and sim.ticks >= limit:
            reason = "evaluation_budget"
    if capture:
        frames.append(Image.fromarray(sim.rgb()))
    distances = [row["target_m"] for row in record]
    stops = [row for row in record if row["stop_requested"]]
    xy = np.array([initial_xy, *[(row["x"], row["y"]) for row in record]])
    result = dict(
        layout=seed, target=color, recovery=recovery, steps=sim.ticks, reason=reason,
        instruction=(PARAPHRASES if paraphrase else INSTRUCTIONS)[COLORS.index(color)],
        initial_error_m=initial, final_error_m=distances[-1], closest_error_m=min(distances),
        progress_m=initial-distances[-1], distance_traveled_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
        min_lidar_return_m=min(row["lidar_min_m"] for row in record),
        stop_steps=len(stops), first_stop_m=stops[0]["target_m"] if stops else None,
        stopped_outside_radius=sum(row["target_m"] > .16 for row in stops),
        approached_other_waypoint=any(row["other_goal_m"] <= .16 for row in record),
        inference_ms_median=float(np.median([row["inference_ms"] for row in record[1:] or record])),
        goal_xy=destination.tolist(), initial_xy=initial_xy.tolist(),
    )
    return result, record, frames, first_frame


def grounding_probe(sim, policy, out, seed, threshold):
    sim.reset(seed, COLORS[0])
    cases = {}
    for label in ("original", "marker_swap"):
        if label == "marker_swap":
            indexes = [sim.model.body(color).mocapid[0] for color in COLORS]
            sim.data.mocap_pos[indexes] = sim.data.mocap_pos[indexes[::-1]]
            mujoco.mj_forward(sim.model, sim.data)
        frame = sim.rgb()
        Image.fromarray(frame).save(out / f"grounding_{label}.png")
        pred, geom = policy.predict(frame, COLORS)
        cases[label] = {
            text: dict(raw_action=row.tolist(), applied=decide(row, threshold)[0].tolist(),
                       stop_probability=decide(row, threshold)[1], marker_visible=bool(g[0]))
            for text, row, g in zip(INSTRUCTIONS, pred, geom)
        }
    (out / "grounding.json").write_text(json.dumps(cases, indent=2, allow_nan=False))


def evaluate(policy, out, suite, threshold, evidence, limit):
    out.mkdir(parents=True, exist_ok=False)
    groups = {"dev": DEVELOPMENT, "fresh": HELD_OUT, "fresh-text": PARAPHRASE_LAYOUTS}[suite]
    paraphrase = suite == "fresh-text"
    recorded = []
    saved_outcomes = set()
    sim = Station()
    try:
        for start, count, recovery in groups:
            for seed in range(start, start + count):
                for color in COLORS:
                    result, trace, frames, first = episode(sim, policy, seed, color, recovery, threshold, evidence, limit, paraphrase)
                    stem = f"{seed}_{color}"
                    (out / f"{stem}.json").write_text(json.dumps(trace, allow_nan=False))
                    recorded.append(result)
                    marker = (result["reason"] == "arrival", recovery)
                    if evidence and marker not in saved_outcomes:
                        frames[0].save(out / f"{stem}.gif", save_all=True, append_images=frames[1:], duration=300, loop=0)
                        Image.fromarray(first).save(out / f"{stem}.png")
                        swap, _ = policy.predict(first, COLORS)
                        contrasts = [{"instruction": text, "raw_action": row.tolist(),
                                      "applied": decide(row, threshold)[0].tolist(),
                                      "stop_probability": decide(row, threshold)[1]}
                                     for text, row in zip(INSTRUCTIONS, swap)]
                        (out / f"{stem}_instruction_swap.json").write_text(json.dumps(contrasts, indent=2))
                        saved_outcomes.add(marker)
                    print(seed, color, recovery, result["reason"], round(result["final_error_m"], 3), flush=True)
        if evidence:
            grounding_probe(sim, policy, out, groups[0][0], threshold)
    finally:
        sim.close()
    (out / "settings.json").write_text(json.dumps(dict(suite=suite, threshold=threshold, limits=limit), indent=2))
    results = out / "results.json.tmp"
    results.write_text(json.dumps(recorded, indent=2, allow_nan=False))
    results.replace(out / "results.json")
    print(dict(Counter(row["reason"] for row in recorded)), flush=True)


def collect(policy, out, count):
    out.mkdir(parents=True, exist_ok=False)
    sim = Station()
    try:
        for seed in range(800, 800 + count):
            for color in COLORS:
                sim.reset(seed, color, recovery=bool(seed % 2))
                frames, targets, executed = [], [], []
                reason = ""
                generator = np.random.default_rng(seed)
                while not reason:
                    frame = sim.rgb()
                    label = np.asarray(sim.expert(), np.float32)
                    applied = label
                    # Mix short blocks of learned roll-in and teacher motion.
                    if (sim.ticks // 4) % 3 == 0:
                        pred, _ = policy.predict(frame, [color])
                        applied = decide(pred[0], .5)[0]
                    # Vary speed and yaw only in the simulated roll-in.
                    elif (sim.ticks // 4) % 3 == 1:
                        applied = np.clip(label + generator.uniform([-.12, -.2], [.12, .2]), [0, -1], 1)
                    frames.append(frame)
                    targets.append(label)
                    _, _, reason = sim.step(applied)
                    executed.append(sim.action.copy())
                np.savez_compressed(out / f"{seed}_{color}.npz", layout=seed,
                                    instruction=f"Inspect the {color} station", reason=reason,
                                    rgb=np.asarray(frames), action=np.asarray(targets),
                                    rollin_action=np.asarray(executed), corrective_labels=True)
                print(seed, color, reason, len(frames), flush=True)
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["evaluate", "collect"])
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", default=".external/weights/ViT-B-32.pt")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--suite", choices=["dev", "fresh", "fresh-text"], default="dev")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--evidence", action="store_true")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--collect-layouts", type=int, default=18)
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or not 1 <= args.limit <= 200 or not 1 <= args.collect_layouts <= 24:
        parser.error("Invalid confidence, trial cap or collection size")
    policy = SpatialPolicy(args.run, args.weights, args.device)
    if args.mode == "evaluate":
        evaluate(policy, args.out, args.suite, args.threshold, args.evidence, args.limit)
    else:
        collect(policy, args.out, args.collect_layouts)


if __name__ == "__main__":
    main()
