"""Evaluate held-out scan forecasts. Only preceding sensor samples enter the encoder."""

import argparse
import json
from pathlib import Path
import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
from embodied.jax import nets
from train_q1 import AFFINE_TASKS, make_env, native_to_policy, upstream

CONTEXT = 8
HORIZONS = (1, 5, 15)


def scan_errors(actual, **predictions):
    """Measure LiDAR error by the observed target range, in metres."""
    obstacle = actual < 1.0
    ray_classes = {"obstacle": obstacle, "max_range": ~obstacle}
    scores = {f"{name}_rays": int(mask.sum()) for name, mask in ray_classes.items()}
    for name, predicted in predictions.items():
        absolute = 4 * np.abs(predicted - actual)
        scores[f"{name}_mae_m"] = float(absolute.mean())
        for ray_class, mask in ray_classes.items():
            scores[f"{name}_{ray_class}_mae_m"] = (
                float(absolute[mask].mean()) if scores[f"{ray_class}_rays"] else None
            )
    return scores


def report_by_class(rows, *predictions):
    for name in ("obstacle", "max_range"):
        count_key = f"{name}_rays"
        count = sum(row[count_key] for row in rows)
        scores = []
        for predicted in predictions:
            total_error = sum(
                row[f"{predicted}_{name}_mae_m"] * row[count_key]
                for row in rows if row[count_key]
            )
            scores.append(f"{predicted} {total_error / count:.6f} m" if count else "n/a")
        print(f"  {name} ({count} rays) " + ", ".join(scores))


def forecast_windows(obs, action):
    """Episode action[t] advances observation[t] to observation[t + 1]."""
    if obs.shape != (len(action) + 1, 43) or action.shape != (len(action), 2):
        raise ValueError("Expected aligned station observations and commands")
    for start in range(0, len(action) - CONTEXT - max(HORIZONS) + 2, 16):
        t = start + CONTEXT - 1
        previous = np.concatenate([np.zeros((1, 2), np.float32), action[start:t]])
        yield t, obs[start:t + 1], previous, action[t:t + max(HORIZONS)]


def score_window(filename, t, obs, reconstruction, predicted):
    current_scan = obs[t, :36]
    rows = [
        dict(file=filename, t=t, horizon=h, **scan_errors(
            obs[t + h, :36], model=predicted[h - 1, :36], persistence=current_scan
        )) for h in HORIZONS
    ]
    # Store this same-time diagnostic once per context window.
    rows[0]["posterior"] = scan_errors(current_scan, reconstruction=reconstruction[:36])
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("recordings", type=Path)
    p.add_argument("--platform", choices=["cpu", "cuda"])
    p.add_argument("--out", type=Path)
    p.add_argument("--all-layouts", action="store_true",
                   help="Use every trajectory in a separately collected validation set")
    a = p.parse_args()
    dest = a.out or a.run / "forecast.json"
    if dest.exists():
        raise FileExistsError(dest)
    upstream.make_env = make_env
    cfg = elements.Config.load(str(a.run / "config.yaml"))
    if a.platform is not None:
        cfg = cfg.update({"jax.platform": a.platform, "jax.prealloc": False})
    agent = upstream.make_agent(cfg)
    cp = elements.Checkpoint(str(a.run / "ckpt"))
    cp.agent = agent
    cp.load(keys=["agent"])
    jax.config.update("jax_transfer_guard", "allow")
    model = agent.model

    def decode(output):
        prediction = output["vector"].pred()
        # MSE.pred() returns its mean in the loss target's coordinate system.
        return nets.symexp(prediction) if model.dec.symlog else prediction

    def rollout(obs, previous, future):
        enc, dyn, dec, _ = model.init_policy(1)
        reset = jnp.zeros((1, CONTEXT), bool).at[:, 0].set(True)
        _, _, tokens = model.enc(enc, {"vector": obs}, reset, training=False)
        dyn, _, posterior = model.dyn.observe(
            dyn, tokens, {"action": previous}, reset, training=False
        )
        _, feat, _ = model.dyn.imagine(
            dyn, {"action": future}, length=max(HORIZONS), training=False
        )
        dec, _, reconstruction = model.dec(dec, posterior, reset, training=False)
        _, _, pred = model.dec(dec, feat, jnp.zeros((1, max(HORIZONS)), bool), training=False)
        # The final posterior feature has assimilated the observation at t.
        return decode(reconstruction)[0, -1], decode(pred)[0]

    run = jax.jit(nj.pure(rollout))
    params = {k: v for k, v in agent.params.items() if not k.startswith("opt/")}
    rows = []
    for file in sorted(a.recordings.glob("*.npz")):
        with np.load(file) as d:
            if not a.all_layouts and int(d["layout"]) % 6 != 5:
                continue
            obs, act = d["obs"], d["action"].astype("float32")
            if cfg.task in AFFINE_TASKS:
                act = native_to_policy(act)
            for t, context, previous, future in forecast_windows(obs, act):
                _, (reconstruction, predicted) = run(
                    params,
                    context[None],
                    previous[None],
                    future[None],
                    seed=6010,
                )
                reconstruction = np.asarray(reconstruction)
                predicted = np.asarray(predicted)
                if not (np.isfinite(predicted).all() and np.isfinite(reconstruction).all()):
                    raise FloatingPointError(f"Nonfinite forecast for {file}, t={t}")
                rows.extend(score_window(file.name, t, obs, reconstruction, predicted))
    if not rows:
        raise ValueError("No eligible forecast windows")
    print(f"{len({row['file'] for row in rows})} trajectories, {len(rows) // len(HORIZONS)} windows")
    with dest.open("x") as output:
        json.dump(rows, output, indent=2, allow_nan=False)
    posterior = [row["posterior"] for row in rows if "posterior" in row]
    print(f"Posterior reconstruction at t: "
          f"{np.mean([r['reconstruction_mae_m'] for r in posterior]):.6f} m")
    report_by_class(posterior, "reconstruction")
    for h in HORIZONS:
        group = [r for r in rows if r["horizon"] == h]
        print(
            h,
            *[
                np.mean([r[key] for r in group])
                for key in ("model_mae_m", "persistence_mae_m")
            ],
        )
        report_by_class(group, "model", "persistence")


if __name__ == "__main__":
    main()
