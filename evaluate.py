"""Held-out closed-loop evaluation. Only simulation commands are supported."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from station import COLORS, Station


def policy_q1(path, platform=None, *, recorded_previous=False):
    import elements
    import jax
    from train_q1 import (
        AFFINE_TASKS, make_env, native_to_policy, policy_to_native, upstream,
    )

    upstream.make_env = make_env
    config = elements.Config.load(str(path / "config.yaml"))
    if platform is not None:
        config = config.update({"jax.platform": platform, "jax.prealloc": False})
    agent = upstream.make_agent(config)
    cp = elements.Checkpoint(str(path / "ckpt"))
    cp.agent = agent
    cp.load(keys=["agent"])

    def episode(color):
        carry = agent.init_policy(1)

        def decide(sim, obs, first, reward):
            nonlocal carry
            batch = dict(
                vector=obs[None],
                is_first=np.array([first]),
                is_last=np.array([False]),
                is_terminal=np.array([False]),
                reward=np.array([reward], np.float32),
            )
            if recorded_previous and not first:
                previous = obs[-2:]
                if config.task in AFFINE_TASKS:
                    previous = native_to_policy(previous)
                # The pinned wrapper stores one sharded action per batch item.
                sharding = carry[-1]["action"][0].sharding
                carry = (*carry[:-1], {"action": [jax.device_put(previous, sharding)]})
            carry, action, _ = agent.policy(carry, batch, mode="eval")
            action = action["action"][0]
            return policy_to_native(action) if config.task in AFFINE_TASKS else action

        return decide

    return episode


def policy_q2(path, weights, device="auto", *, stop_threshold=0.5):
    import clip
    import torch
    from train_q2_pilot import crops
    from markers import marker_geometry

    spatial = (path / "model_type.txt").exists()
    if spatial:
        from train_q2 import ActionHead
    else:
        from train_q2_pilot import ActionHead
    from torch.nn.functional import normalize

    if not 0 < stop_threshold < 1:
        raise ValueError("Q2 stop threshold must be between zero and one")
    stop_logit = math.log(stop_threshold / (1 - stop_threshold))
    torch.set_num_threads(2)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, preprocess = clip.load(weights, device=device, jit=False)
    head = ActionHead().to(device)
    head.load_state_dict(
        torch.load(path / "head.pt", weights_only=True, map_location=device)
    )
    head.eval()
    with torch.inference_mode():
        anchors = normalize(
            encoder.encode_text(
                clip.tokenize(
                    ["Inspect the red station", "Inspect the blue station"]
                ).to(device)
            ).float()
        )

    def episode(color):
        with torch.inference_mode():
            text = normalize(
                encoder.encode_text(
                    clip.tokenize([f"Inspect the {color} station"]).to(device)
                ).float()
            )

        @torch.inference_mode()
        def decide(sim, obs, first, reward):
            frame = sim.rgb()
            imgs = torch.stack([preprocess(c) for c in crops(frame)]).to(device)
            vis = normalize(encoder.encode_image(imgs).float())[None]
            inputs = [vis, text]
            if spatial:
                geometry = torch.tensor(marker_geometry(frame), device=device)[None]
                inputs.extend([geometry, (200 * (text @ anchors.T)).softmax(-1)])
            value = head(*inputs)[0].cpu().numpy()
            return np.zeros(2) if value[2] > stop_logit else value[:2]

        return decide

    return episode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["expert", "q1", "q2"])
    p.add_argument("run", type=Path)
    p.add_argument("--weights", default="ViT-B/32")
    p.add_argument("--first", default=110, type=int)
    p.add_argument("--layouts", type=int, default=1)
    p.add_argument("--out", type=Path, help="Optional new directory for evidence")
    p.add_argument("--device", choices=["cpu", "cuda"], default=None)
    p.add_argument("--recovery", action="store_true")
    p.add_argument("--no-gifs", action="store_true", help="Skip renderer for Q1 or expert")
    p.add_argument("--q2-stop-threshold", type=float, default=0.5)
    p.add_argument("--max-steps", type=int, default=200)
    a = p.parse_args()
    if a.max_steps < 1 or a.layouts < 1:
        p.error("--max-steps and --layouts must be positive")
    if a.no_gifs and a.model == "q2":
        p.error("Q2 requires camera rendering")
    if not 0 < a.q2_stop_threshold < 1:
        p.error("--q2-stop-threshold must be between zero and one")
    if a.model == "q1":
        episode = policy_q1(a.run, a.device)
    elif a.model == "q2":
        episode = policy_q2(a.run, a.weights, a.device or "auto",
                            stop_threshold=a.q2_stop_threshold)
    else:
        episode = lambda color: lambda sim, obs, first, reward: sim.expert()
    sim = Station()
    results = []
    dest = a.out if a.out is not None else a.run / "heldout"
    if (dest / "results.json").exists():
        raise FileExistsError(
            f"Existing evaluation in {dest}; choose a fresh --out directory"
        )
    dest.mkdir(parents=True, exist_ok=True)
    try:
        for seed in range(a.first, a.first + a.layouts):
            for color in COLORS:
                obs = sim.reset(seed, color, recovery=a.recovery)
                decide = episode(color)
                reason, frames, reward = "", [], 0.0
                while not reason:
                    if not a.no_gifs and sim.ticks % 3 == 0:
                        frames.append(Image.fromarray(sim.rgb()))
                    action = decide(sim, obs, sim.ticks == 0, reward)
                    obs, reward, reason = sim.step(action)
                    if not reason and sim.ticks >= a.max_steps:
                        reason = "evaluation_budget"
                if not a.no_gifs:
                    frames.append(Image.fromarray(sim.rgb()))
                    frames[0].save(
                        dest / f"{seed}_{color}.gif",
                        save_all=True,
                        append_images=frames[1:],
                        duration=300,
                        loop=0,
                    )
                results.append(
                    dict(
                        layout=seed,
                        target=color,
                        steps=sim.ticks,
                        reason=reason,
                        final_error_m=float(np.linalg.norm(sim.relative)),
                    )
                )
                print(results[-1], flush=True)
        (dest / "results.json").write_text(json.dumps(results, indent=2))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
