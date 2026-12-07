"""Capture stationary Go2 sensors in the separately approved lab environment."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

REVIEWED_BLOBS = {
    "camera.py": "f2189157e343a22dd49ad2c5ee32fa6731272368",
    "lidar.py": "732abc30949c84c4fd961ac02fb68b4b592f703b",
}
LIDAR_TOPIC = "rt/utlidar/cloud_deskewed"


def verified_stream_dir(group):
    stream = group.resolve() / "go2_stream"
    for filename, expected in REVIEWED_BLOBS.items():
        blob = subprocess.check_output(
            ["git", "hash-object", "--no-filters", str(stream / filename)], text=True,
        ).strip()
        if blob != expected:
            raise ValueError(f"{filename} differs from the reviewed group source")
    return stream


def source_time(message):
    header = getattr(message, "header", message)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    return {"sec": int(stamp.sec), "nanosec": int(stamp.nanosec)}


def write_message(stream, message, sequence, output, decode_cloud, save_image):
    if stream == "camera":
        relative = f"frames/{sequence:06d}.jpg"
        save_image(output / relative, message)
        return {"frame": relative, "width": message.shape[1], "height": message.shape[0]}
    if stream == "lidar":
        relative = f"clouds/{sequence:06d}.npy"
        points = decode_cloud(message)
        np.save(output / relative, points, allow_pickle=False)
        return {
            "cloud": relative, "points": len(points),
            "frame_id": str(message.header.frame_id), "source_time": source_time(message),
        }
    return {
        "source_time": source_time(message),
        "position_raw": [float(value) for value in message.position],
        "velocity_raw": [float(value) for value in message.velocity],
        "rpy_raw": [float(value) for value in message.imu_state.rpy],
        "yaw_speed_raw": float(message.yaw_speed),
    }


def capture(buffers, output, seconds, max_age, decode_cloud, save_image):
    """Poll latest-value buffers and keep distinct messages on separate clocks."""
    for name in ("frames", "clouds"):
        (output / name).mkdir()
    counts = dict.fromkeys(buffers, 0)
    skipped = dict.fromkeys(buffers, 0)
    last_sequence = dict.fromkeys(buffers, 0)
    last_receipt = dict.fromkeys(buffers)
    largest_gap = dict.fromkeys(buffers, 0.0)
    receipt_times = {name: [] for name in buffers}
    started = time.monotonic()
    with ExitStack() as stack:
        logs = {
            name: stack.enter_context((output / f"{name}.jsonl").open("x"))
            for name in buffers
        }
        while time.monotonic() - started < seconds:
            for name, buffer in buffers.items():
                message, sequence, receipt = buffer.get()
                if message is None or sequence == last_sequence[name]:
                    continue
                previous = last_receipt[name]
                if not math.isfinite(receipt) or (previous is not None and receipt <= previous):
                    raise ValueError(f"{name} receipt clock did not increase")
                row = write_message(name, message, sequence, output, decode_cloud, save_image)
                row.update(sequence=sequence, timestamp_s=receipt)
                print(json.dumps(row, allow_nan=False), file=logs[name], flush=True)
                counts[name] += 1
                if previous is not None:
                    skipped[name] += sequence - last_sequence[name] - 1
                    largest_gap[name] = max(largest_gap[name], receipt - previous)
                last_sequence[name] = sequence
                last_receipt[name] = receipt
                receipt_times[name].append(receipt)
            time.sleep(0.01)
    finished = time.monotonic()
    summary = {}
    for name, receipt in last_receipt.items():
        age = finished - receipt if receipt is not None else None
        current = age is not None and age <= max_age
        summary[name] = dict(
            packets=counts[name], skipped_buffer_sequences=skipped[name],
            max_sample_gap_s=largest_gap[name] if counts[name] > 1 else None,
            last_receipt_age_s=age,
            fresh_at_end=bool(counts[name] >= 2 and current),
        )
    timing = {}
    for name in ("camera", "lidar"):
        stamps = receipt_times[name]
        odometry = np.asarray(receipt_times["odometry"])
        if stamps and len(odometry):
            offsets = [np.min(np.abs(odometry - stamp)) for stamp in stamps]
            timing[f"{name}_to_nearest_odometry_receipt_s"] = {
                "median": float(np.median(offsets)), "p95": float(np.percentile(offsets, 95)),
            }
    return summary, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-root", required=True, type=Path)
    parser.add_argument("--iface", required=True, help="Lab-approved SDK2 Ethernet interface")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--max-age-s", type=float, default=1.0, help="End-of-capture diagnostic")
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in (args.seconds, args.max_age_s)):
        parser.error("Capture duration and freshness diagnostic must be positive and finite")

    stream = verified_stream_dir(args.group_root)
    sys.path.insert(0, str(stream))
    import cv2
    import yaml
    from camera import CameraThread
    from lidar import LidarSource, StateSource, pointcloud2_to_xyz
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    cfg = yaml.safe_load((stream / "config.yaml").read_text())
    args.out.mkdir(parents=True)
    ChannelFactoryInitialize(0, args.iface)
    state = StateSource(cfg["state"])
    lidar = LidarSource(dict(cfg["lidar"], topic=LIDAR_TOPIC, switch_on_start=False))
    camera = CameraThread(dict(cfg["camera"], mode="videoclient"), args.iface)

    def save_image(path, frame):
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"Cannot write {path}")

    camera.start()
    try:
        summary, timing = capture(
            {"camera": camera.buffer, "lidar": lidar.latest, "odometry": state.sport},
            args.out, args.seconds, args.max_age_s, pointcloud2_to_xyz, save_image,
        )
    finally:
        camera.stop()
        camera.join(timeout=4.0)
    report = dict(
        mode="stationary_sensor_capture", lidar_topic=LIDAR_TOPIC,
        camera_device_timestamp_available=False, timestamp_basis="host_monotonic_receipt",
        max_age_s=args.max_age_s, streams=summary, receipt_timing=timing,
    )
    (args.out / "capture_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not all(stream["fresh_at_end"] for stream in summary.values()):
        raise SystemExit("Some streams lacked fresh samples; retain diagnostics")


if __name__ == "__main__":
    main()
