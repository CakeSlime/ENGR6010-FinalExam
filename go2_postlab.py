"""Prepare calibrated Q1 inputs and export offline Go2 evidence."""

import argparse
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from shadow_go2 import capture_file, finite_vector, q1_observation


CLOCK = "host_monotonic_receipt"


def jsonl(path):
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        try:
            row = json.loads(line)
            timestamp = float(row["timestamp_s"])
            if not np.isfinite(timestamp) or (rows and timestamp <= rows[-1]["timestamp_s"]):
                raise ValueError("timestamps must be finite and strictly increasing")
            row["timestamp_s"] = timestamp
            rows.append(row)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not rows:
        raise ValueError(f"Empty recording: {path}")
    return rows


def dump_json(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def nearest(rows, times, timestamp, limit, name):
    index = int(np.searchsorted(times, timestamp))
    candidates = [i for i in (index - 1, index) if 0 <= i < len(times)]
    best = min(candidates, key=lambda i: abs(times[i] - timestamp))
    error = abs(times[best] - timestamp)
    if error > limit:
        raise ValueError(f"{name} sample is too far from {timestamp:.6f} s ({error:.4f} s)")
    return rows[best], error


def q1_prepare(capture, output, calibration, scan_path, commands_path, target="red"):
    cfg = json.loads(calibration.read_text())
    capture_meta = json.loads((capture / "capture_summary.json").read_text())
    if cfg["clock"] != CLOCK or capture_meta["timestamp_basis"] != CLOCK:
        raise ValueError("Q1 records require verified alignment onto host monotonic receipt time")
    if cfg["range_coverage_verified"] is not True or not cfg["calibration_reference"]:
        raise ValueError("Verify all 36 ray sectors, ranges, axes and calibration reference first")
    if cfg["target"] != target:
        raise ValueError("Q1 target does not match the surveyed calibration target")
    goal = finite_vector(cfg["goal_odom_m"], 2)
    frame = cfg["velocity_frame"]
    yaw_sign = cfg["yaw_sign"]
    if frame not in ("odom", "body") or type(yaw_sign) is not int or yaw_sign not in (-1, 1):
        raise ValueError("Provide the verified velocity frame and yaw sign")
    delta_tolerance = float(cfg["step_tolerance_s"])
    skew_limit = float(cfg["max_sync_gap_s"])
    if not (0 < delta_tolerance < .1 and 0 < skew_limit < .1):
        raise ValueError("Provide finite positive timing tolerances below the 0.1 s model step")

    scans = jsonl(scan_path)
    poses = jsonl(capture / "odometry.jsonl")
    commands = jsonl(commands_path)
    pose_times = [row["timestamp_s"] for row in poses]
    command_times = [row["timestamp_s"] for row in commands]
    times = np.array([row["timestamp_s"] for row in scans])
    if len(times) < 2 or np.any(np.abs(np.diff(times) - .1) > delta_tolerance):
        raise ValueError("Verify and export a consecutive Q1 scan sequence sampled near 0.1 s")
    inputs, features, alignment = [], [], []
    for i, scan in enumerate(scans):
        ts = scan["timestamp_s"]
        pose, pose_skew = nearest(poses, pose_times, ts, skew_limit, "odometry")
        # The prior accepted command advances the preceding scan to this scan.
        if i == 0:
            index = int(np.searchsorted(command_times, ts, side="left")) - 1
            if index < 0 or ts - command_times[index] > skew_limit:
                raise ValueError("First observation requires a recent logged zero command before capture")
            cmd_skew = ts - command_times[index]
            applied = finite_vector(commands[index]["accepted"], 2)
        else:
            command_time = float(times[i - 1])
            index = int(np.searchsorted(command_times, command_time, side="left"))
            if index >= len(command_times) or command_times[index] >= ts:
                raise ValueError(f"No accepted command logged in transition ending at {ts:.6f} s")
            applied = finite_vector(commands[index]["accepted"], 2)
            cmd_skew = command_times[index] - command_time
            if cmd_skew > skew_limit:
                raise ValueError(f"Accepted command is too late for transition ending at {ts:.6f} s")
            while index + 1 < len(command_times) and command_times[index + 1] < ts:
                index += 1
                if not np.array_equal(finite_vector(commands[index]["accepted"], 2), applied):
                    raise ValueError(f"Multiple different commands inside the interval ending at {ts:.6f} s")
        position = finite_vector(pose["position_raw"], 3)[:2]
        yaw = float(finite_vector(pose["rpy_raw"], 3)[2]) * yaw_sign
        theta = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        velocity = finite_vector(pose["velocity_raw"], 3)[:2]
        if frame == "odom":
            velocity = theta @ velocity
        yaw_rate = float(pose["yaw_speed_raw"]) * yaw_sign
        row = dict(
            timestamp_s=ts, range_m=scan["range_m"],
            goal_body_m=(theta @ (goal - position)).tolist(),
            body_velocity=[*map(float, velocity), yaw_rate], previous_applied=applied.tolist(),
        )
        vector = q1_observation(row, first=i == 0)
        inputs.append(row)
        features.append(vector)
        alignment.append(dict(timestamp_s=ts, odometry_skew_s=pose_skew, command_skew_s=cmd_skew))

    output.mkdir()
    features = np.stack(features)
    with (output / "q1_capture.jsonl").open("x") as file:
        for row in inputs:
            print(json.dumps(row, allow_nan=False), file=file)
    np.savez_compressed(output / "aligned_episode.npz", obs=features,
                        action=features[1:, -2:], timestamp_s=times)
    dump_json(output / "alignment.json", alignment)
    shutil.copy2(calibration, output / "used_calibration.json")
    print(f"Prepared {len(features)} Q1 observations and {len(features)-1} accepted command transitions")


def summarize(capture, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    summary_path = capture / "capture_summary.json"
    received = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    mode = received.get("mode", "")
    if mode == "mock_simulator":
        label = "MOCK SIMULATOR INPUT · no physical evidence"
    elif mode == "stationary_sensor_capture":
        label = "STATIONARY SENSOR CAPTURE · offline model proposals"
    else:
        label = "UNVERIFIED CAPTURE · confirm provenance"
    result = dict(label=label, source_dir=str(capture.resolve()), capture=received, inference={})
    frozen = output / "frozen_model_manifest.json"
    if frozen.is_file():
        models = json.loads(frozen.read_text())
        result["models"] = {key: models[key] for key in ("q1_selected", "q2_selected")}
    lines = ["# Go2 capture and offline analysis", "", label, "",
             "The results below describe capture, offline inference and recorded-action prediction where available.",
             "Physical closed-loop navigation remains a separate test.", "", "## Sensor streams", ""]
    plot, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), layout="constrained")
    plot.suptitle(label, fontsize=10)
    camera_log = capture / "camera.jsonl"
    frames = None
    for name in ("camera", "lidar", "odometry"):
        stats = received.get("streams", {}).get(name, {})
        if stats:
            lines.append(f"- {name}: {stats['packets']} distinct recorded packets, "
                         f"fresh at end = {stats['fresh_at_end']}.")
        else:
            lines.append(f"- {name}: capture diagnostics unavailable.")
    if camera_log.is_file() and camera_log.stat().st_size:
        frames = jsonl(camera_log)
        path = capture_file(capture, frames[0]["frame"])
        with Image.open(path) as image:
            save = image.convert("RGB")
            save.save(output / "representative_camera.png")
            axes[0].imshow(save)
        if len(frames) > 1:
            # A downsampled camera excerpt for editing, using the logged receipt cadence.
            excerpt = np.unique(np.linspace(0, len(frames) - 1, min(30, len(frames)), dtype=int))
            from PIL import ImageDraw, ImageOps
            cards = []
            for index in excerpt:
                with Image.open(capture_file(capture, frames[index]["frame"])) as image:
                    rgb = ImageOps.contain(image.convert("RGB"), (640, 420))
                card = Image.new("RGB", (640, 465), "#142233")
                card.paste(rgb, ((640 - rgb.width)//2, (420 - rgb.height)//2))
                draw = ImageDraw.Draw(card)
                draw.text((14, 429), label, fill="white")
                elapsed = frames[index]["timestamp_s"] - frames[0]["timestamp_s"]
                draw.text((14, 447), f"Preserved camera samples | {elapsed:.2f} s by receipt clock", fill="#d8e9ec")
                cards.append(card)
            sample_times = [frames[i]["timestamp_s"] for i in excerpt]
            delays = [max(20, round(1000 * gap)) for gap in np.diff(sample_times)]
            cards[0].save(output / "camera_excerpt.gif", save_all=True,
                          append_images=cards[1:], duration=[*delays, delays[-1]], loop=0)
    axes[0].set_title("First recorded camera frame")
    axes[0].axis("off")

    q2_yaw = {}
    for name, style in (("q2_red", "#ac2539"), ("q2_blue", "#205c96"), ("q1", "#333333")):
        proposals = output / f"{name}.jsonl"
        if not proposals.is_file() or not proposals.stat().st_size:
            continue
        rows = jsonl(proposals)
        ts = np.array([row["timestamp_s"] for row in rows])
        yaw = np.array([row["proposed_yaw_radps"] for row in rows])
        vx = np.array([row["proposed_vx_mps"] for row in rows])
        latency = np.array([row["inference_ms"] for row in rows])
        if not np.isfinite(np.concatenate([yaw, vx, latency])).all():
            raise ValueError(f"Invalid proposal in {proposals}")
        result["inference"][name] = dict(samples=len(rows), med_yaw_radps=float(np.median(yaw)),
                                        med_vx_mps=float(np.median(vx)), med_ms=float(np.median(latency)))
        if name.startswith("q2_"):
            q2_yaw[name] = dict(zip(ts, yaw))
        axes[1].plot(ts - ts[0], yaw, label=name.replace("_", " "), color=style, alpha=.85)
    if result["inference"]:
        axes[1].legend(fontsize=8)
    axes[1].set(xlabel="Elapsed trace time (s)", ylabel="Proposed yaw (rad/s)", title="Offline yaw proposals")

    forecast = output / "q1_forecast.json"
    good_forecast = False
    if forecast.is_file():
        predicted = json.loads(forecast.read_text())
        errors = {}
        for h in (1, 5, 15):
            rows = [row for row in predicted if row["horizon"] == h]
            if not rows:
                raise ValueError("Missing forecast horizon")
            errors[h] = dict(windows=len(rows), model_mae_m=float(np.mean([r["model_mae_m"] for r in rows])),
                             persistence_mae_m=float(np.mean([r["persistence_mae_m"] for r in rows])))
        result["q1_forecast"] = errors
        good_forecast = True
        for name, color in (("model_mae_m", "#173d60"), ("persistence_mae_m", "#cc7224")):
            axes[2].plot(list(errors), [row[name] for row in errors.values()],
                         marker="o", color=color, label=name.split("_")[0])
        axes[2].legend(fontsize=8)
    else:
        axes[2].text(.5, .5, "No verified forecast inputs", ha="center", va="center",
                     transform=axes[2].transAxes)
    axes[2].set(xlabel="Horizon (decisions)", ylabel="Range MAE (m)", title="Q1 known-action forecast")
    plot.savefig(output / "go2_analysis.png", dpi=165)
    plt.close(plot)

    lidar_log = capture / "lidar.jsonl"
    if lidar_log.is_file() and lidar_log.stat().st_size:
        first = jsonl(lidar_log)[0]
        points = np.load(capture_file(capture, first["cloud"]), allow_pickle=False)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Invalid recorded XYZ cloud")
        raw_plot, ax = plt.subplots(figsize=(5.5, 4.2), layout="constrained")
        ax.scatter(points[:, 0], points[:, 1], s=2, color="#235884")
        ax.set(aspect="equal", xlabel="Recorded x (m)", ylabel="Recorded y (m)",
               title=f"{label}\nFirst LiDAR cloud · {first.get('frame_id', 'frame unspecified')}")
        raw_plot.savefig(output / "first_lidar_cloud.png", dpi=165)
        plt.close(raw_plot)
        result["first_lidar_cloud_points"] = len(points)

    lines += ["", "## Model outputs", ""]
    for name, stats in result["inference"].items():
        lines.append(f"- {name}: {stats['samples']} proposed actions, median model call "
                     f"{stats['med_ms']:.2f} ms and median yaw {stats['med_yaw_radps']:.3f} rad/s.")
    if not result["inference"]:
        lines.append("No completed offline inference outputs.")
    if len(q2_yaw) == 2:
        red, blue = q2_yaw["q2_red"], q2_yaw["q2_blue"]
        shared = red.keys() & blue.keys()
        opposite = sum(red[timestamp] * blue[timestamp] < 0 for timestamp in shared)
        result["q2_same_frame_turns"] = dict(paired_views=len(shared), opposite_sign=int(opposite))
        lines.append(f"- On {opposite}/{len(shared)} paired camera views, the red and blue "
                     "instructions proposed opposite signed yaw. Review each view to check target direction.")
    lines += ["", "## Q1 recorded-action forecast", ""]
    if good_forecast:
        for h, metrics in result["q1_forecast"].items():
            lines.append(f"- h={h}: {metrics['windows']} window(s), model {metrics['model_mae_m']:.3f} m, "
                         f"persistence {metrics['persistence_mae_m']:.3f} m.")
    else:
        lines.append("Forecast comparison pending a calibrated, consecutive trace with accepted commands.")
    if "models" in result:
        q1, q2 = (result["models"][f"{model}_selected"] for model in ("q1", "q2"))
        lines += ["", "## Selected model provenance", "",
                  f"- Q1: checkpoint step {q1['step']}, agent SHA-256 `{q1['agent_sha256']}`.",
                  f"- Q2: head SHA-256 `{q2['head_sha256']}` at stop threshold {q2['stop_probability_threshold']}.",
                  "- See `frozen_model_manifest.json` for selected paths and the Q1 configuration hash."]
    lines += ["", "Review capture and inference logs. Retain original video and use the labels above in the report.", ""]
    (output / "physical_results_summary.md").write_text("\n".join(lines))
    dump_json(output / "physical_results_summary.json", result)
    print(f"Analysis summary: {output / 'physical_results_summary.md'}")


def bundle(capture, analysis, output, footage):
    inputs = {"capture": capture, "analysis": analysis}
    if footage is not None:
        inputs["operator_footage"] = footage
    for name, folder in inputs.items():
        if not folder.is_dir():
            raise ValueError(f"Missing {name} directory: {folder}")
    destination = output.resolve()
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for name, folder in inputs.items():
            for path in sorted(folder.rglob("*")):
                relative = path.relative_to(folder)
                if any(part.startswith(".") for part in relative.parts) or path.is_symlink():
                    continue
                if path.is_file() and path.resolve() != destination:
                    archive.write(path, Path(name) / relative)
    print(f"Local evidence bundle: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("prepare-q1", "summarize"):
        phase = sub.add_parser(mode)
        phase.add_argument("capture", type=Path)
        phase.add_argument("output", type=Path)
    sub.choices["prepare-q1"].add_argument("calibration", type=Path)
    sub.choices["prepare-q1"].add_argument("scans", type=Path)
    sub.choices["prepare-q1"].add_argument("commands", type=Path)
    sub.choices["prepare-q1"].add_argument("--target", choices=("red", "blue"), default="red")
    export = sub.add_parser("export")
    export.add_argument("capture", type=Path)
    export.add_argument("analysis", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--footage", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "prepare-q1":
            q1_prepare(args.capture, args.output, args.calibration, args.scans, args.commands,
                       args.target)
        elif args.mode == "summarize":
            summarize(args.capture, args.output)
        else:
            bundle(args.capture, args.analysis, args.output, args.footage)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Go2 analysis: {exc}\n")


if __name__ == "__main__":
    main()
