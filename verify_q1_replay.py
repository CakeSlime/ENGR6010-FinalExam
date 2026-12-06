"""Check a trusted local go2_stop checkpoint and the replay available on resume."""
import argparse
import json
from pathlib import Path
import pickle
from tempfile import mkdtemp

import numpy as np


def validate(run, quarantine_uncommitted=False):
    root = run / "ckpt"
    name = (root / "latest").read_text().strip()
    if not name or Path(name).name != name:
        raise ValueError("Invalid checkpoint pointer")
    checkpoint = root / name
    if not (checkpoint / "done").is_file():
        raise ValueError(f"Incomplete checkpoint: {checkpoint}")
    step = pickle.loads((checkpoint / "step.pkl").read_bytes())
    agent = pickle.loads((checkpoint / "agent.pkl").read_bytes())
    pickle.loads((checkpoint / "replay.pkl").read_bytes())
    params = agent["params"]
    counters = agent["counters"]
    if not any(key.startswith("opt/") for key in params) or not all(
        np.isfinite(value).all() for value in params.values()
    ):
        raise ValueError("Missing optimizer or nonfinite checkpoint parameters")
    if counters["actions"] != step or counters["updates"] <= 0:
        raise ValueError(f"Unexpected agent counters at step {step}: {counters}")

    rows = ceiling = clipped = starts = ends = 0
    edge = {}
    chunks = sorted((run / "replay").glob("*.npz"))
    if quarantine_uncommitted:
        committed = (checkpoint / "done").stat().st_mtime_ns
        uncommitted = [file for file in chunks if file.stat().st_mtime_ns > committed]
        if uncommitted:
            stash = Path(mkdtemp(prefix="uncommitted-replay.", dir=run))
            for file in uncommitted:
                file.rename(stash / file.name)
            chunks = sorted((run / "replay").glob("*.npz"))
    for file in chunks:
        _, identifier, successor, declared = file.stem.split("-")
        count = int(declared)
        with np.load(file, allow_pickle=False) as data:
            vec, action, reward = (data[key] for key in ("vector", "action", "reward"))
            first, last, terminal = (data[key] for key in ("is_first", "is_last", "is_terminal"))
            deter, stoch = data["dyn/deter"], data["dyn/stoch"]
            ids = data["stepid"]
            if (
                count < 1 or vec.shape != (count, 43) or action.shape != (count, 2)
                or reward.shape != (count,) or ids.shape != (count, 20)
                or ids.dtype != np.uint8 or deter.shape != (count, 512)
                or stoch.shape != (count, 32, 4)
                or any(flag.shape != (count,) or flag.dtype != bool for flag in (first, last, terminal))
                or not all(np.isfinite(array).all() for array in (vec, action, reward, deter, stoch))
                or ((vec[:, :36] < 0) | (vec[:, :36] > 1)).any()
                or (terminal & ~last).any() or (first & (last | (reward != 0))).any()
                or (vec[first, -2:] != 0).any() or (first[1:] != last[:-1]).any()
            ):
                raise ValueError(f"Invalid schema or episode boundary: {file}")
            bounded = np.clip(action, -1, 1)
            native = bounded.copy()
            native[:, 0] = (native[:, 0] + 1) / 2
            if not np.allclose(native[:-1][~first[1:]], vec[1:, -2:][~first[1:]], atol=1e-6):
                raise ValueError(f"Action/observation misalignment: {file}")
            if identifier in edge:
                raise ValueError(f"Duplicate chunk ID: {file}")
            edge[identifier] = (
                successor, bool(first[0]), bool(last[-1]), vec[0, -2:].copy(), native[-1].copy()
            )
            rows += count
            ceiling += int((vec[:, :36] == 1).sum())
            clipped += int((np.abs(action) > 1).any(axis=1).sum())
            starts += int(first.sum())
            ends += int(last.sum())
    for successor, _, last, _, outgoing in edge.values():
        if successor in edge:
            _, next_first, _, incoming, _ = edge[successor]
            if last != next_first or (not next_first and not np.allclose(outgoing, incoming, atol=1e-6)):
                raise ValueError(f"Invalid linked replay boundary: {successor}")
    if rows < step:
        raise ValueError(f"Only {rows} replay rows for checkpoint step {step}")
    return {
        "step": step, "updates": counters["updates"], "chunks": len(chunks), "rows": rows,
        "first_flags": starts, "last_flags": ends, "max_range_fraction": ceiling / (rows * 36),
        "out_of_range_policy_requests": clipped,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--quarantine-uncommitted", action="store_true")
    args = parser.parse_args()
    report = validate(args.run, args.quarantine_uncommitted)
    if args.step is not None and report["step"] != args.step:
        parser.error(f"Expected checkpoint at {args.step}, found {report['step']}")
    print(json.dumps(report))
