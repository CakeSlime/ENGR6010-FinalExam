"""Exercise Go2 capture failure handling and build an exclusively simulated example."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from capture_go2_stationary import capture, capture_with_camera
from go2_postlab import CLOCK, dump_json, jsonl, q1_prepare
from shadow_go2 import physical_proposal, q1_observation


class SimulatedBuffer:
    def __init__(self, value, *, freeze=False):
        self.value = value
        self.freeze = freeze
        self.sequence = 0
        self.receipt = 0.0

    def get(self):
        if not self.freeze or self.sequence == 0:
            self.sequence += 1
            self.receipt = time.monotonic()
        return self.value, self.sequence, self.receipt


def save_image(path, frame):
    Image.fromarray(frame).save(path)


def check_captures(root):
    points = np.array([[1., 0., 1.], [0., 1., 1.]])
    frames = np.zeros((48, 64, 3), np.uint8)
    stamp = SimpleNamespace(sec=17000, nanosec=50)
    cloud = SimpleNamespace(header=SimpleNamespace(stamp=stamp, frame_id="mock_odom"))
    state = SimpleNamespace(
        stamp=stamp, position=(0., 0., 0.), velocity=(0., 0., 0.),
        imu_state=SimpleNamespace(rpy=(0., 0., 0.)), yaw_speed=0.,
    )
    for missing in (None, "camera", "lidar", "stale"):
        output = root / f"case_{missing}"
        output.mkdir()
        buffers = {key: SimulatedBuffer(None if missing == key else value, freeze=missing == "stale")
                   for key, value in dict(camera=frames, lidar=cloud, odometry=state).items()}
        status, timing = capture(buffers, output, .06, .025, lambda _: points, save_image)
        if missing is None:
            assert all(stream["fresh_at_end"] for stream in status.values())
            assert jsonl(output / "lidar.jsonl")[0]["source_time"] == {"sec": 17000, "nanosec": 50}
            assert status["lidar"]["repeated_device_timestamps"] >= 1
            assert timing["camera_to_nearest_odometry_receipt_s"]["p95"] < .04
            assert np.array_equal(np.load(output / "clouds/000001.npy"), points)
        else:
            expected = tuple(status) if missing == "stale" else (missing,)
            assert all(not status[key]["fresh_at_end"] for key in expected)
        print(f"PASS capture case {missing}", flush=True)

    class Disconnected:
        def get(self):
            raise RuntimeError("MOCK unexpected sensor disconnection")

    events = []
    camera = SimpleNamespace(start=lambda: events.append("started"),
                             stop=lambda: events.append("stopped"),
                             join=lambda timeout: events.append(("joined", timeout)))
    interrupted = root / "disconnect"
    interrupted.mkdir()
    try:
        capture_with_camera(camera, {"camera": Disconnected()}, interrupted, 1, .1,
                            lambda _: points, save_image)
    except RuntimeError as exc:
        assert "MOCK unexpected" in str(exc)
    else:
        raise AssertionError("Disconnection was ignored")
    assert events == ["started", "stopped", ("joined", 4.0)]
    assert (interrupted / "camera.jsonl").is_file()
    print("PASS disconnection cleanup and partial-log retention", flush=True)


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def create_example(root):
    """Use simulator vectors to construct an explicitly synthetic host-clock dataset."""
    records = root / "capture"
    records.mkdir()
    (records / "frames").mkdir()
    (records / "clouds").mkdir()
    with np.load("recordings/0000_red.npz") as source:
        vectors = source["obs"][:24]
        frames = source["rgb"][0:24:6]
    times = 20 + np.arange(len(vectors)) * .1
    camera = []
    for i, frame in enumerate(frames):
        file = f"frames/mock_{i:03d}.jpg"
        save_image(records / file, frame)
        camera.append(dict(timestamp_s=float(times[6*i]), frame=file))
    write_lines(records / "camera.jsonl", camera)
    write_lines(records / "odometry.jsonl", (
        dict(timestamp_s=float(ts), position_raw=[float(-4*x) for x in vector[36:38]] + [.31],
             velocity_raw=[*map(float, vector[38:40]), 0.], rpy_raw=[0., 0., 0.],
             yaw_speed_raw=float(vector[40]))
        for ts, vector in zip(times, vectors)
    ))
    scans = [dict(timestamp_s=float(ts), range_m=(4*vector[:36]).tolist())
             for ts, vector in zip(times, vectors)]
    write_lines(records / "range36.jsonl", scans)
    angles = np.arange(36) * np.pi / 18
    first_ranges = np.asarray(scans[0]["range_m"])
    returns = first_ranges < 4.
    points = np.column_stack((first_ranges * np.cos(angles),
                              first_ranges * np.sin(angles), np.full(36, .31)))
    np.save(records / "clouds/mock_000.npy", points[returns], allow_pickle=False)
    write_lines(records / "lidar.jsonl", [dict(
        timestamp_s=float(times[0]), cloud="clouds/mock_000.npy",
        frame_id="mock_simulator", points=int(returns.sum()),
    )])
    commands = [dict(timestamp_s=float(times[0] - .005), accepted=[0., 0.])]
    commands.extend(dict(timestamp_s=float(ts + .001), accepted=(vector[-2:]*[.22, .45]).tolist())
                    for ts, vector in zip(times[:-1], vectors[1:]))
    write_lines(records / "commands.jsonl", commands)
    dump_json(records / "capture_summary.json", dict(
        mode="mock_simulator", timestamp_basis=CLOCK, simulator_episode="recordings/0000_red.npz",
        streams={name: dict(packets=count, fresh_at_end=count > 1)
                 for name, count in (("camera", len(camera)), ("odometry", len(vectors)), ("lidar", 1))},
        note="Synthesized calibration and clock for offline fixture only.",
    ))
    cfg = dict(
        clock=CLOCK, range_coverage_verified=True, calibration_reference="MOCK simulator fixture",
        target="red", goal_odom_m=[0., 0.], velocity_frame="body", yaw_sign=1,
        step_tolerance_s=.01, max_sync_gap_s=.02,
    )
    dump_json(records / "calibration.json", cfg)
    return records, cfg, scans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as scratch:
        check_captures(Path(scratch))
    records, cfg, scans = create_example(args.out)
    invalid = deepcopy(scans[0])
    invalid.update(goal_body_m=[0., 0.], body_velocity=[0., 0., 0.], previous_applied=[0., 0.])
    invalid["range_m"].pop()
    for action in ([2., 0.], [float("nan"), 0.]):
        try:
            physical_proposal(action)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid velocity proposal accepted")
    try:
        q1_observation(invalid, first=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid observation dimensions accepted")
    print("PASS invalid observations and velocity proposals rejected", flush=True)
    cfg["yaw_sign"] = 0
    bad_calibration = args.out / "mock_bad_calibration.json"
    dump_json(bad_calibration, cfg)
    try:
        q1_prepare(records, args.out / "not_created", bad_calibration,
                   records / "range36.jsonl", records / "commands.jsonl")
    except ValueError as exc:
        assert "yaw sign" in str(exc)
    else:
        raise AssertionError("Invalid calibration accepted")
    print("PASS invalid calibration rejected", flush=True)
    failed = subprocess.run(
        [sys.executable, "shadow_go2.py", "q1", str(args.out / "missing_model"),
         str(records / "camera.jsonl"), "--target", "red"],
        capture_output=True, text=True, timeout=10,
    )
    assert failed.returncode != 0 and "Unable to load Q1 model" in failed.stderr
    (args.out / "mock_model_load_failure.log").write_text(failed.stderr)
    print("PASS missing checkpoint handled", flush=True)
    print(f"MOCK fixture ready: {records}", flush=True)


if __name__ == "__main__":
    main()
