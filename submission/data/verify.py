"""Verify and optionally assemble the archived simulation training data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from shutil import copy2

import numpy as np


DATA = Path(__file__).resolve().parent
ROOT = DATA.parents[1]
FOLDERS = {
    "q1_expert_seed": "q1/replay",
    "q1_online": "q1/replay",
    "q2_expert_original": "q2/expert",
    "q2_expert_recovery": "q2/expert",
    "q2_corrective": "q2/corrective",
}


def require(condition, field):
    if not condition:
        raise ValueError(f"Invalid dataset field: {field}")


def describe_q1(data):
    vector, action, reward = (data[key] for key in ("vector", "action", "reward"))
    first, last, terminal = (data[key] for key in ("is_first", "is_last", "is_terminal"))
    rows = len(vector)
    for key, shape in {"vector": (rows, 43), "action": (rows, 2), "reward": (rows,),
                       "dyn/deter": (rows, 512), "dyn/stoch": (rows, 32, 4)}.items():
        require(data[key].shape == shape and np.isfinite(data[key]).all(), key)
    for flags in (first, last, terminal):
        require(flags.shape == (rows,) and flags.dtype == bool, "episode flags")
    require(not (terminal & ~last).any() and np.array_equal(first[1:], last[:-1]),
            "episode boundaries")
    require((reward[first] == 0).all() and (vector[first, -2:] == 0).all(), "initial row")
    require((action[last] == 0).all(), "dummy last-row action")
    require(((vector[:, :36] >= 0) & (vector[:, :36] <= 1)).all(), "normalized ranges")
    native = np.clip(action, -1, 1)
    native[:, 0] = (native[:, 0] + 1) / 2
    same_episode = ~first[1:]
    require(np.allclose(native[:-1][same_episode], vector[1:, -2:][same_episode],
                        atol=1e-6), "executed command alignment")
    return dict(rows=rows, episode_starts=int(first.sum()), episode_ends=int(last.sum()),
                terminals=int(terminal.sum()))


def describe_q2(data, corrective):
    action = data["action"].astype(np.float32)
    frame_count = len(action)
    layout = int(data["layout"])
    instruction = str(data["instruction"])
    require(instruction in {"Inspect the red station", "Inspect the blue station"}, "instruction")
    require(action.shape == (frame_count, 2) and np.isfinite(action).all(), "teacher action")
    require((action >= [0, -1]).all() and (action <= 1).all(), "teacher action bounds")
    require(data["rgb"].shape == (frame_count, 96, 160, 3)
            and data["rgb"].dtype == np.uint8, "camera frames")
    result = dict(
        frames=frame_count, layout=layout, instruction=instruction, outcome=str(data["reason"]),
        split=("train", "train", "train", "train", "validation", "offline_test")[layout % 6],
        stop_indices=np.flatnonzero(np.abs(action).sum(axis=1) < 1e-6).tolist(),
    )
    if corrective:
        rollin = data["rollin_action"]
        require(bool(data["corrective_labels"]), "corrective provenance")
        require(rollin.shape == action.shape and np.isfinite(rollin).all(), "executed roll-in")
        require((rollin >= [0, -1]).all() and (rollin <= 1).all(), "executed roll-in bounds")
        result["different_rollin_frames"] = int((np.abs(data["action"] - rollin) > 1e-6).any(axis=1).sum())
    else:
        require(data["obs"].shape == (frame_count + 1, 43)
                and np.isfinite(data["obs"]).all(), "expert observations")
        require(data["timestamps"].shape == (frame_count + 1,)
                and (np.diff(data["timestamps"]) > 0).all(), "expert timestamps")
        require(data["reward"].shape == (frame_count,) and np.isfinite(data["reward"]).all(),
                "expert rewards")
    return result


def q2_sample_counts(entries, dense_tail):
    counts = Counter()
    for entry in entries:
        if entry["dataset"] == "q2_corrective" or entry["outcome"] == "arrival":
            count = entry["frames"]
            indices = set(range(0, count, 3)) | set(range(max(0, count - dense_tail), count))
            counts[entry["split"]] += len(indices | {count - 1})
    return dict(counts)


def verify(manifest):
    groups = {}
    for entry in manifest["files"]:
        source = ROOT / entry["path"]
        payload = source.read_bytes()
        require(hashlib.sha256(payload).hexdigest() == entry["sha256"], source)
        require(len(payload) == entry["bytes"], f"{source} length")
        group = entry["dataset"]
        try:
            with np.load(source, allow_pickle=False) as arrays:
                fields = (describe_q1(arrays) if group.startswith("q1")
                          else describe_q2(arrays, group == "q2_corrective"))
            require(all(entry[key] == value for key, value in fields.items()), "manifest metadata")
        except ValueError as exc:
            raise ValueError(f"{source}: {exc}") from exc
        groups.setdefault(group, []).append(entry)

    for group, files in groups.items():
        key = "rows" if group.startswith("q1") else "frames"
        count = sum(file[key] for file in files)
        require(count == manifest["totals"][group][key], f"{group} {key} count")
        require(len(files) == manifest["totals"][group]["files"], f"{group} file count")
        print(f"{group}: {len(files)} files, {count:,} {key}")

    expert = groups["q2_expert_original"] + groups["q2_expert_recovery"]
    require(q2_sample_counts(expert, 12) == manifest["q2_reference_sample_counts"],
            "reference model sample counts")
    require(q2_sample_counts(expert + groups["q2_corrective"], 16)
            == manifest["q2_corrective_sample_counts"], "corrective model sample counts")
    config = manifest["q1_config"]
    require(hashlib.sha256((ROOT / config["path"]).read_bytes()).hexdigest() == config["sha256"],
            "Q1 checkpoint configuration")
    print("All data checks and sample counts verified.")


def materialize(manifest, output):
    output.mkdir(parents=True, exist_ok=False)
    for folder in FOLDERS.values():
        (output / folder).mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        source = ROOT / entry["path"]
        copy2(source, output / FOLDERS[entry["dataset"]] / source.name)
    q1_root = (ROOT / manifest["q1_config"]["path"]).parent
    copy2(q1_root / "config.yaml", output / "q1/config.yaml")
    print(f"Verified training input folders assembled in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialize", type=Path, help="Copy verified inputs to a new directory")
    args = parser.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text())
    verify(manifest)
    if args.materialize is not None:
        materialize(manifest, args.materialize)


if __name__ == "__main__":
    main()
