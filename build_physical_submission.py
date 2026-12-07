"""Build privacy-screened physical Go2 metrics and visuals from local lab records."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "submission/evidence/physical"
FIGURES = OUT / "figures"
DEFAULT_RUN = ROOT / "training_runs/go2_controlled_20261207-164921"
LABELS = {
    "original": "Initial original", "marker_swap": "Initial swap",
    "A": "A · red left", "B": "B · blue left",
    "C": "C · farther red", "D": "D · near red",
}
TRIALS = {
    "off_pre": "Camera off 1", "on": "Camera on", "off_post": "Camera off 2",
    "listener": "Take one", "deep": "History 32", "raw_only": "Raw only",
}
COLORS = {"red": "#ad3043", "blue": "#245986"}


def load(file):
    return json.loads(file.read_text())


def rows(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def excerpt(row, output):
    """Expose the real marker pixels within the reviewed boxes only."""
    with Image.open(row["frame"]) as camera:
        view = camera.convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", view.size, "#e7eef4")
    draw = ImageDraw.Draw(canvas)
    face = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    small = ImageFont.truetype("DejaVuSans.ttf", 18)
    draw.text((26, 24), LABELS[row["scene"]], font=face, fill="#17334a")
    draw.text((26, 60), "Go2 front camera · marker regions retained", font=small, fill="#3b5161")
    for target, rect in row["manual_box"].items():
        # Bound the pasted regions to the manually reviewed marker boxes.
        x0, y0, x1, y1 = (round(coord * dim) for coord, dim in zip(rect, (960, 540, 960, 540)))
        canvas.paste(view.crop((x0, y0, x1, y1)), (x0, y0))
        ink = COLORS[target]
        draw.rectangle((x0, y0, x1, y1), outline=ink, width=2)
        draw.text((x0, max(83, y0 - 26)), target, font=small, fill=ink)
    draw.text((26, 510), "Background masked for publication · image coordinates preserved", font=small, fill="#3b5161")
    canvas.save(output)


def figure_setup():
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white", "savefig.dpi": 160})


def lidar_figures(run, trials):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    for ax, trial, stream, name in zip(axes, ("raw_only", "off_pre"), ("raw", "deskewed"),
                                     ("Raw · sensor frame", "Deskewed · odometry frame"), strict=True):
        points = np.load(run / f"probe_{trial}/{stream}_preview.npy", allow_pickle=False)
        points = points[np.linalg.norm(points[:, :2], axis=1) <= 2]
        draw = ax.scatter(*points[:, :2].T, c=points[:, 2], cmap="viridis", s=5, rasterized=True)
        ax.set(aspect="equal", xlim=(-2.02, 2.02), ylim=(-2.02, 2.02), xlabel="x (m)", ylabel="y (m)", title=name)
        fig.colorbar(draw, ax=ax, label="z (m)", shrink=.8)
    fig.savefig(FIGURES / "lidar.png")
    plt.close(fig)
    trial = load(run / "probe_deep/summary.json")
    rec = [r for r in rows(run / "probe_deep/odometry.jsonl") if r["phase"] == "measure"]
    xy = np.array([r["position"][:2] for r in rec])
    speed = np.linalg.norm([r["velocity"][:2] for r in rec], axis=1)
    yaw = np.array([r["rpy"][2] for r in rec])
    elapsed = (np.array([r["host_take_monotonic_ns"] for r in rec], dtype=np.int64) - trial["measurement_start_ns"]) / 1e9
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.25), layout="constrained")
    delta = (xy - xy[0]) * 100
    axes[0].plot(*delta.T, color="#21638e", lw=1)
    axes[0].set(xlabel="Reported Δx (cm)", ylabel="Reported Δy (cm)", title="Stationary position drift")
    axes[1].plot(elapsed, speed, color="#138278", lw=.65)
    axes[1].set(xlabel="Elapsed receipt time (s)", ylabel="Planar speed (m/s)", title="Stationary speed and yaw")
    yaw_ax = axes[1].twinx()
    yaw_ax.plot(elapsed, np.rad2deg(np.unwrap(yaw)-yaw[0]), color="#ac5238", lw=.9)
    yaw_ax.set_ylabel("Yaw offset (deg)", color="#ac5238")
    fig.savefig(FIGURES / "odometry.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.45), layout="constrained")
    for i, (key, trial) in enumerate(trials.items()):
        for off, stream, color in ((-.16, "raw", "#137967"), (.16, "deskewed", "#aa5c31")):
            if stream not in trial["streams"]:
                continue
            stream_data = trial["streams"][stream]
            axes[0].bar(i+off, stream_data["rate_hz"], width=.29, color=color,
                        label=stream if i == 0 else None)
            times = np.diff(stream_data["device_relative_s"])
            axes[1].scatter(i+off+np.linspace(-.07,.07,len(times)),times,s=9,color=color,alpha=.75)
    axes[0].axhline(10,color="#424e5a",linestyle=":",label="Q1 target")
    axes[1].axhline(.1,color="#424e5a",linestyle=":")
    axes[0].set(ylabel="Delivered clouds/s", title="Read-only DDS trials")
    axes[1].set(ylabel="Device stamp gap (s)", title="Consecutive delivered clouds")
    for ax in axes:
        ax.set(xticks=range(len(trials)),xticklabels=[x["label"] for x in trials.values()])
        ax.tick_params(axis="x",rotation=32,labelsize=8)
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(frameon=False,fontsize=9)
    fig.savefig(FIGURES / "cadence.png")
    plt.close(fig)


def camera_comparison(layouts, names, output):
    grid = Image.new("RGB", (1920, 610), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.truetype("DejaVuSans.ttf", 25)
    for i, layout in enumerate(names):
        env = layouts[layout]["prompts"]
        with Image.open(FIGURES / f"camera_{layout}.png") as im:
            grid.paste(im, (960*i, 0))
        for j, color in enumerate(COLORS):
            row = env[color]
            draw.text((960*i+22, 543+29*j),
                      f"{color.title()} prompt  {row['vx_mps']:+.3f} m/s  {row['yaw_radps']:+.3f} rad/s  "
                      f"p(stop) {row['stop_probability']:.2e}", fill=COLORS[color], font=font)
    grid.save(output)


def main(run, pub):
    if pub is not None and pub != OUT:
        raise ValueError("This builder writes only its reviewable evidence folder")
    for folder in (OUT, FIGURES):
        folder.mkdir(exist_ok=True)
    source = load(run / "vla_controlled_metrics.json")
    layouts = {}
    for scene, label in LABELS.items():
        folder = run / f"scene_{scene}" if len(scene)==1 else run / f"{scene}_features"
        table = folder / "features/features.jsonl" if len(scene)==1 else folder / "features.jsonl"
        feature = rows(table)
        excerpt(feature[len(feature)//2], FIGURES / f"camera_{scene}.png")
        ordinal = defaultdict(dict)
        for variant in [r for r in source["groups"] if r["mode"]=="physical_stationary" and r["scene"]==scene]:
            result = {key: variant[key]["median"] for key in ("vx_mps","yaw_radps","stop_probability","cpu_ms") if key in variant}
            result.update(frames=variant["n"],stop_count=variant["stop_count"],correct_yaw=variant["correct_turn_sign"],
                          scored_yaw=variant["scored_turn_sign"])
            ordinal[variant["variant"]][variant["target"]] = result
        sample_file = (run / f"scene_{scene}/predictions.jsonl" if len(scene) == 1
                       else run / "sim_and_initial_predictions.jsonl")
        paired = defaultdict(dict)
        for item in rows(sample_file):
            if item["scene"] == scene and item["mode"] == "physical_stationary" and item["variant"] == "frozen_native":
                paired[item["sample"]][item["target"]] = {key: item[key] for key in ("vx_mps","yaw_radps","stop_probability","cpu_ms")}
        layouts[scene] = dict(label=label, frames=len(feature), prompts=ordinal["frozen_native"],
                              experimental={key: value for key,value in ordinal.items() if key!="frozen_native"},
                              paired_frames=list(paired.values()),
                              masks=[{k:v for k,v in m.items() if k!="mode"} for m in source["color_masks"]
                                     if m["mode"]=="physical_stationary" and m["scene"]==scene])
    for kind, names in (("initial",("original","marker_swap")),("swap",("A","B")),("distance",("C","D"))):
        camera_comparison(layouts, names, FIGURES / f"camera_{kind}.png")
    trials = {}
    for key, label in TRIALS.items():
        directory = run / f"probe_{key}"
        data = load(directory / "summary.json")
        data_streams = {}
        for stream in ("raw","deskewed","camera"):
            if stream not in data["topics"] and not (stream=="camera" and data["camera"]):
                continue
            stream_data = data["stream"][stream]
            raw_rows = [r for r in rows(directory / (stream+".jsonl")) if r["phase"]=="measure"]
            device = [r["source_stamp_ns"] for r in raw_rows if r.get("source_stamp_ns")]
            data_streams[stream] = dict(count=stream_data["received"],rate_hz=stream_data["count_per_window_s"],
                      median_device_gap_s=stream_data["device_median_interval_s"],
                      distinct_device_stamps=stream_data["distinct_device_stamps"],
                      device_relative_s=[(t-device[0])/1e9 for t in device],
                      receipt_relative_s=[(r["host_take_monotonic_ns"]-data["measurement_start_ns"])/1e9 for r in raw_rows])
        trials[key] = dict(label=label,streams=data_streams)
    figure_setup()
    lidar_figures(run, trials)
    selected = [p for p in source["paired_steering"] if p["variant"]=="frozen_native" and p["scene"] in ("A","B")]
    data = {
        "mode":"verified_stationary_physical",
        "captured_on":"2026-12-07",
        "motion_enabled":False,
        "checkpoint_manifest":"submission/evidence/model_manifest.json",
        "source_records":{"initial":"go2_lab_20261207-163357","controlled":run.name,
                          "ethernet":"go2_ethernet_20261207-170603_3VI4vm"},
        "q1":{"forecast_scored":False,"required_hz":10.0,"negotiated_mbps":10.0,"observed_mbps":9.85,
              "brief_100mbps_links":11,"rx_crc_errors":4,"trials":trials},
        "q2":{"physical_controlled_frames":sum(layouts[key]["frames"] for key in "ABCD"),
              "paired_steering":selected,"stop_threshold":.98,"layouts":layouts},
    }
    (OUT / "results.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    args = parser.parse_args()
    main(args.run, OUT)
