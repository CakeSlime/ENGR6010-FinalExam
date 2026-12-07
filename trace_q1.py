"""Trace the actual DreamerV3 policy in simulation and probe forecast sensitivity."""

import argparse
import json
import time
from pathlib import Path

import elements
from embodied.jax import nets
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
from PIL import Image

from forecast import forecast_windows, HORIZONS
from station import COLORS, MAX_SPEED, Station
from train_q1 import AFFINE_TASKS, make_env, native_to_policy, policy_to_native, upstream


def main():
    parser = argparse.ArgumentParser(description="Measure learned Q1 policy behavior in MuJoCo.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nominal", nargs="+", type=int, default=[110, 111])
    parser.add_argument("--recovery", nargs="+", type=int, default=[210, 211])
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--gif", action="append", default=[], metavar="SUITE:SEED:TARGET",
                        help="Save frames for the named trial, e.g. recovery:211:red")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = elements.Config.load(str(args.checkpoint / "config.yaml"))
    config = config.update({"jax.platform": "cpu", "jax.prealloc": False})
    upstream.make_env = make_env
    agent = upstream.make_agent(config)
    checkpoint = elements.Checkpoint(str(args.checkpoint / "ckpt"))
    checkpoint.agent = agent
    checkpoint.load(keys=["agent"])
    jax.config.update("jax_transfer_guard", "allow")
    model = agent.model
    step_at_load = int(agent.n_actions)
    params = {key: value for key, value in agent.params.items() if not key.startswith("opt/")}
    affine = config.task in AFFINE_TASKS

    def heads(deter, stoch):
        features = model.feat2tensor(dict(deter=deter, stoch=stoch))
        offset, scale = model.valnorm.stats()
        return (
            model.val(features, 1).pred() * scale + offset,
            model.rew(features, 1).pred(),
            model.pol(features, 1)["action"].pred(),
        )

    eval_heads = jax.jit(nj.pure(heads))
    station = Station()
    summaries = {}
    for suite, seeds, recovery in (
        ("nominal", args.nominal, False), ("recovery", args.recovery, True)
    ):
        agent.n_actions.value = step_at_load
        results = []
        for seed in seeds:
            for target in COLORS:
                carry = agent.init_policy(1)
                observation = station.reset(seed, target, recovery=recovery)
                reason, reward = "", np.float32(0)
                data = []
                frames = []
                render = f"{suite}:{seed}:{target}" in args.gif
                while not reason:
                    first = station.ticks == 0
                    if render and station.ticks % 3 == 0:
                        frames.append(Image.fromarray(station.rgb()))
                    batch = dict(
                        vector=observation[None], reward=np.array([reward]),
                        is_first=np.array([first]), is_last=np.array([False]),
                        is_terminal=np.array([False]),
                    )
                    start = time.perf_counter_ns()
                    carry, actions, outputs = agent.policy(carry, batch, mode="eval")
                    policy_ms = (time.perf_counter_ns() - start) / 1_000_000
                    _, predicted = eval_heads(params, outputs["dyn/deter"], outputs["dyn/stoch"],
                                             seed=0)
                    raw = actions["action"][0]
                    applied = policy_to_native(raw) if affine else raw
                    min_ray = float(np.min(observation[:36]) * 4)
                    value, predicted_reward, mean_action = [np.asarray(x)[0] for x in predicted]
                    base = station.data.body("base_link")
                    xy_before = base.xpos[:2].copy()
                    target_before = float(np.linalg.norm(station.relative))
                    heading = np.arctan2(base.xmat[3], base.xmat[0])
                    reward_at_observation = float(reward)
                    observation, reward, reason = station.step(applied)
                    target_after = float(np.linalg.norm(station.relative))
                    data.append(dict(
                        step=station.ticks, x_m=float(xy_before[0]), y_m=float(xy_before[1]),
                        heading_rad=float(heading),
                        after_x_m=float(base.xpos[0]), after_y_m=float(base.xpos[1]),
                        goal_x_m=float(station.goal[0]), goal_y_m=float(station.goal[1]),
                        target_distance_m=target_before, next_target_distance_m=target_after,
                        min_lidar_return_m=min_ray, policy_sample=raw.tolist(),
                        policy_mean=mean_action.tolist(), commanded=(station.action * MAX_SPEED).tolist(),
                        measured=station.velocity.tolist(), reward=float(reward),
                        reward_at_observation=reward_at_observation,
                        predicted_reward_at_observation=float(predicted_reward),
                        critic_value=float(value), inference_ms=policy_ms,
                        arrival_hold=station.hold, reason=reason,
                    ))
                def arrays(key):
                    return np.array([row[key] for row in data])

                v = arrays("commanded")
                stop = v[:, 0] < .01
                close = arrays("next_target_distance_m") <= .16
                path = np.hypot(
                    arrays("after_x_m") - arrays("x_m"), arrays("after_y_m") - arrays("y_m")
                )
                result = dict(
                    layout=seed, target=target, steps=len(data), reason=reason,
                    initial_error_m=data[0]["target_distance_m"],
                    min_error_m=float(arrays("next_target_distance_m").min()),
                    final_error_m=target_after,
                    distance_traveled_m=float(path.sum()),
                    min_lidar_return_m=float(arrays("min_lidar_return_m").min()),
                    mean_cmd_forward_mps=float(v[:, 0].mean()),
                    mean_executed_forward_mps=float(arrays("measured")[:, 0].mean()),
                    mean_abs_cmd_yaw_radps=float(np.abs(v[:, 1]).mean()),
                    mean_abs_executed_yaw_radps=float(np.abs(arrays("measured")[:, 2]).mean()),
                    stopped_fraction=float(stop.mean()),
                    close_steps=int(close.sum()),
                    close_and_stopped_steps=int((close & stop).sum()),
                    max_hold=max(arrays("arrival_hold").tolist()),
                    return_total=float(arrays("reward").sum()),
                    mean_critic_value=float(arrays("critic_value").mean()),
                    p50_inference_ms=float(np.median(arrays("inference_ms")[1:])),
                    p95_inference_ms=float(np.quantile(arrays("inference_ms")[1:], .95)),
                )
                results.append(result)
                if frames:
                    frames.append(Image.fromarray(station.rgb()))
                    frames[0].save(
                        args.output / f"{suite}_{seed}_{target}.gif",
                        save_all=True, append_images=frames[1:], duration=300, loop=0,
                    )
                with (args.output / f"{suite}_{seed}_{target}.jsonl").open("x") as file:
                    for row in data:
                        file.write(json.dumps(row, allow_nan=False) + "\n")
                print(suite, result, flush=True)
        summaries[suite] = results
    station.close()
    (args.output / "trajectories.json").write_text(json.dumps(summaries, indent=2, allow_nan=False))
    if args.validation is not None:
        assess_dynamics(model, params, affine, args.validation, args.output)


def assess_dynamics(model, params, affine, validation, output):
    def scan(context, previous, future):
        enc, dyn, dec, _ = model.init_policy(1)
        reset = jnp.zeros((1, context.shape[1]), bool).at[:, 0].set(True)
        _, _, tokens = model.enc(enc, {"vector": context}, reset, training=False)
        dyn, _, _ = model.dyn.observe(dyn, tokens, {"action": previous}, reset, training=False)

        _, feat, _ = model.dyn.imagine(
            dyn, {"action": future[None]}, length=max(HORIZONS), training=False
        )
        _, _, predictions = model.dec(
            dec, feat, jnp.zeros((1, max(HORIZONS)), bool), training=False
        )
        decoded = predictions["vector"].pred()
        if model.dec.symlog:
            decoded = nets.symexp(decoded)
        return decoded[0, :, :36]

    predict = jax.jit(nj.pure(scan))
    diagnostics = []
    for file in sorted(validation.glob("*.npz")):
        with np.load(file) as recorded:
            observations = recorded["obs"]
            actions = recorded["action"].astype(np.float32)
            if affine:
                actions = native_to_policy(actions)
            for t, context, previous, future in forecast_windows(observations, actions):
                alternatives = {
                    "recorded": future,
                    "no_motion": np.broadcast_to([-1. if affine else 0., 0.], future.shape).astype(np.float32),
                    "reversed_yaw": future * np.array([1., -1.], np.float32),
                }
                predictions = {}
                for name, control in alternatives.items():
                    # Pair stochastic latent samples across the action alternatives.
                    _, pred = predict(params, context[None], previous[None], control, seed=6010)
                    predictions[name] = np.asarray(pred)
                for horizon in HORIZONS:
                    actual = observations[t + horizon, :36]
                    reference = predictions["recorded"][horizon - 1]
                    row = dict(file=file.name, t=t, horizon=horizon)
                    for name, decoded in predictions.items():
                        rays = decoded[horizon - 1]
                        row[f"{name}_forecast_mae_m"] = float(4 * np.mean(np.abs(rays - actual)))
                        row[f"{name}_prediction_delta_m"] = float(4 * np.mean(np.abs(rays - reference)))
                    row["sensor_change_m"] = float(4 * np.mean(np.abs(actual - context[-1, :36])))
                    diagnostics.append(row)
    (output / "action_sensitivity.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
