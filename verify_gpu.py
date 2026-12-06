"""Check GPU computation, simulator rendering, and saved-policy inference."""
import argparse
import time
from pathlib import Path

import numpy as np


def check_data():
    recordings = sorted(Path("recordings").glob("*.npz"))
    assert recordings
    splits = set()
    frames = 0
    for path in recordings:
        with np.load(path, allow_pickle=False) as episode:
            actions = episode["action"]
            count = len(actions)
            assert count > 0 and actions.shape == (count, 2), path
            assert episode["obs"].shape == (count + 1, 43), path
            assert episode["reward"].shape == (count,), path
            rgb = episode["rgb"]
            assert rgb.shape == (count, 96, 160, 3) and rgb.dtype == np.uint8, path
            assert episode["timestamps"].shape == (count + 1,), path
            assert (np.diff(episode["timestamps"]) > 0).all(), path
            for key in ("obs", "action", "reward", "timestamps"):
                assert np.isfinite(episode[key]).all(), (path, key)
            assert ((actions >= [0, -1]) & (actions <= 1)).all(), path
            layout = int(episode["layout"])
            assert str(episode["instruction"]) in {
                "Inspect the red station", "Inspect the blue station"
            }, path
            if str(episode["reason"]) == "arrival":
                splits.add(layout % 6)
            frames += count
    assert splits == set(range(6)), splits
    print(f"Validated {len(recordings)} recordings, {frames} frames", flush=True)

    chunks = sorted(Path("runs").glob("q1*/replay/*.npz"))
    chunks += sorted(Path("Q1_DreamerV3/data").glob("*.npz"))
    assert chunks
    samples = 0
    for path in chunks:
        with np.load(path, allow_pickle=False) as chunk:
            vector, action, reward = (chunk[key] for key in ("vector", "action", "reward"))
            count = len(vector)
            assert count > 0 and vector.shape == (count, 43), path
            assert action.shape == (count, 2) and reward.shape == (count,), path
            assert all(np.isfinite(x).all() for x in (vector, action, reward)), path
            for key in ("is_first", "is_last", "is_terminal"):
                assert chunk[key].shape == (count,) and chunk[key].dtype == bool, path
            samples += count
    print(f"Validated {len(chunks)} replay files, {samples} rows including bundled example", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pipeline", choices=["q1", "q2", "data"])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--weights", default="ViT-B/32")
    args = parser.parse_args()
    if args.run is not None:
        if args.pipeline == "data":
            parser.error("--run requires q1 or q2")
        check_policy(args.pipeline, args.run, args.weights)
        return
    if args.pipeline == "data":
        check_data()
        return

    if args.pipeline == "q1":
        import jax
        import jax.numpy as jnp

        devices = jax.devices("gpu")
        gpu = devices[0]
        x = jax.device_put(np.ones((32, 32), np.float32), gpu)
        y = jax.jit(jnp.matmul)(x, x).block_until_ready()
        assert y.devices() == {gpu} and float(np.asarray(y)[0, 0]) == 32.0
        print(f"JAX {jax.__version__} computed matrix multiply on {gpu}", flush=True)
    else:
        import torch

        assert torch.cuda.is_available()
        x = torch.ones((32, 32), device="cuda")
        y = x @ x
        assert y.is_cuda and y[0, 0].item() == 32.0
        print(f"PyTorch {torch.__version__} computed matrix multiply on "
              f"{torch.cuda.get_device_name()}", flush=True)


def check_policy(pipeline, run, weights):
    import mujoco

    from evaluate import policy_q1, policy_q2
    from station import Station

    sim = Station()
    try:
        obs = sim.reset(110, "red")
        assert obs.shape == (43,) and np.isfinite(obs).all()
        assert sim.rgb().shape == (96, 160, 3)
        print(f"MuJoCo {mujoco.__version__}: reset and EGL RGB render passed", flush=True)
        if pipeline == "q1":
            episode = policy_q1(run, "cuda")
        else:
            episode = policy_q2(run, weights, "cuda")
        decide = episode("red")
        started = time.perf_counter()
        reward = 0.0
        for step in range(11):
            action = np.asarray(decide(sim, obs, step == 0, reward))
            assert action.shape == (2,) and np.isfinite(action).all(), action
            if step == 0:
                started = time.perf_counter()
            obs, reward, reason = sim.step(action)
            assert not reason, reason
        print(f"{run}: 11 finite inference/simulation steps; "
              f"{10 / (time.perf_counter() - started):.1f} warmed decisions/s", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
