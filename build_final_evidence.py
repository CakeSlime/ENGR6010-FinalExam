"""Graph the frozen final-exam simulation results from their JSON evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

BLUE = "#285973"
GREEN = "#197657"
ORANGE = "#c86d37"
GRAY = "#627580"


def read(path):
    return json.loads(path.read_text())


def save(fig, out, name):
    fig.savefig(out / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture(out):
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set(xlim=(0, 13), ylim=(0, 4.7))
    ax.axis("off")
    rows = [
        (2.6, "Q1  DreamerV3", BLUE, ["36 LiDAR rays + motion\n+ goal + prior command",
                                    "Encoder + recurrent\nstate-space model",
                                    "Scan / reward / continuation\n+ imagined actor–critic",
                                    "Learned action\nforward and yaw"]),
        (0.65, "Q2  Spatial VLA", GREEN, ["RGB crops and colors\n+ text instruction",
                                         "Frozen CLIP ViT-B/32\n+ marker geometry",
                                         "Language-conditioned\n49k-parameter head",
                                         "Learned forward, yaw\nand stop probability"]),
    ]
    for y, title, color, boxes in rows:
        ax.text(.17, y + 1.21, title, fontsize=15, fontweight="bold", color=color)
        for i, label in enumerate(boxes):
            x = .18 + i * 3.24
            ax.add_patch(FancyBboxPatch((x, y), 2.87, .85,
                                       boxstyle="round,pad=0.04,rounding_size=0.11",
                                       facecolor=color, edgecolor=color))
            ax.text(x + 1.435, y + .425, label, ha="center", va="center",
                    fontsize=10.5, color="white")
            if i < 3:
                ax.annotate("", xy=(x + 3.18, y + .43), xytext=(x + 2.91, y + .43),
                            arrowprops={"arrowstyle": "->", "color": GRAY})
    ax.text(.17, .12, "At inference the Q1 actor uses the posterior state. Both policies use the existing simulated gait controller.",
            color=GRAY, fontsize=10.5)
    save(fig, out, "model_architectures.png")


def nav_counts(rows):
    counts = Counter(row["reason"] for row in rows)
    return [counts[key] for key in ("arrival", "collision", "timeout", "fall")]


def outcome_chart(ax, labels, outcomes):
    bottom = np.zeros(len(labels))
    for name, color, values in zip(("Arrivals", "Collisions", "Timeouts", "Falls"),
                                   (GREEN, ORANGE, GRAY, "#906b9a"), np.asarray(outcomes).T):
        if np.any(values):
            ax.bar(labels, values, bottom=bottom, color=color, label=name)
            bottom += values
    ax.set_ylabel("Trials")
    ax.legend(frameon=False, fontsize=8)


def q1_curves(runs, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for label, root, color in runs:
        records = [json.loads(line) for line in (root / "train/metrics.jsonl").read_text().splitlines()]
        for panel, key in zip(axes[0], ("train/loss/vector", "episode/score")):
            points = [(row["step"], row[key]) for row in records if key in row and np.isfinite(row[key])]
            if points:
                x, y = zip(*points)
                window = min(25, len(y))
                smooth = np.convolve(y, np.ones(window) / window, mode="valid")
                panel.plot(x[window-1:], smooth, color=color, label=label, linewidth=1.5)
        root_stages = root / "stages"
        completed = list(root_stages.glob("*/complete")) or list(root_stages.glob("*/forecast.json"))
        stage = max((p.parent for p in completed), key=lambda p: int(p.name))
        forecasts = read(stage / "forecast.json")
        for panel, suffix in zip(axes[1], ("", "_obstacle")):
            mae = []
            for h in (1, 5, 15):
                rows = [r for r in forecasts if r["horizon"] == h]
                if suffix:
                    mae.append(sum(r["obstacle_rays"] * r["model_obstacle_mae_m"]
                                   for r in rows if r["obstacle_rays"]) / sum(r["obstacle_rays"] for r in rows))
                else:
                    mae.append(mean(r["model_mae_m"] for r in rows))
            panel.plot([1, 5, 15], mae, marker="o", color=color, label=label)
    for panel, suffix in zip(axes[1], ("", "_obstacle")):
        baseline = []
        for h in (1, 5, 15):
            rows = [r for r in forecasts if r["horizon"] == h]
            if suffix:
                baseline.append(sum(r["obstacle_rays"] * r["persistence_obstacle_mae_m"]
                                    for r in rows if r["obstacle_rays"]) / sum(r["obstacle_rays"] for r in rows))
            else:
                baseline.append(mean(r["persistence_mae_m"] for r in rows))
        panel.plot([1, 5, 15], baseline, "--", marker="s", color=GRAY, label="Persistence")
        panel.set(xlabel="Prediction horizon (steps)", ylabel="MAE (m)", xticks=[1, 5, 15])
    for panel, title in zip(axes.flat, ("Training reconstruction loss¹", "Training episode return",
                                        "Held-out scan forecast", "Held-out obstacle rays")):
        panel.set_title(title, loc="left", fontweight="bold")
        panel.grid(alpha=.2)
        panel.legend(frameon=False, fontsize=8)
    for panel in axes[0]:
        panel.set_xlabel("Environment transitions")
    fig.supxlabel("¹ Runs with different ray weights optimize different reconstruction objectives.", fontsize=9)
    save(fig, out, "q1_training_and_forecasts.png")


def q1_paths(trace, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.05), layout="constrained")
    results = read(trace / "trajectories.json")
    for axis, (suite, rows) in zip(axes, results.items()):
        # Deterministic presentation rule: first arrival and first failure, or
        # first two distinct trials if one outcome category is absent.
        success = [r for r in rows if r["reason"] == "arrival"]
        failure = [r for r in rows if r["reason"] != "arrival"]
        chosen = [success[0], failure[0]] if success and failure else rows[:2]
        for r, color in zip(chosen, (BLUE, ORANGE)):
            lines = (trace / f"{suite}_{r['layout']}_{r['target']}.jsonl").read_text().splitlines()
            steps = [json.loads(line) for line in lines]
            axis.plot([t["x_m"] for t in steps], [t["y_m"] for t in steps],
                      color=color, label=f"{r['layout']} {r['target']} · {r['reason']}")
            axis.scatter(steps[0]["goal_x_m"], steps[0]["goal_y_m"], color=color, marker="x")
        axis.set(title=suite.capitalize(), xlabel="World x (m)", ylabel="World y (m)", aspect="equal")
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Q1 learned-policy trajectories · × marks the goal")
    save(fig, out, "q1_navigation.png")


def q2_figures(root, baseline, out):
    selection = read(root / "selection.json")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    for label, folder, color in (("500-epoch reference", baseline, BLUE),
                                 ("Corrective candidate", root / "head_corrective", GREEN)):
        history = read(folder / "metrics.json")["history"]
        axes[0, 0].plot([r["epoch"] + 1 for r in history], [r["train_loss"] for r in history],
                        color=color, label=label)
    axes[0, 0].set(title="Imitation training loss", xlabel="Epoch")
    axes[0, 0].legend(frameon=False, fontsize=8)
    for label, prefix, color in (("Reference head", "base", BLUE), ("Corrective head", "corrective", GREEN)):
        data = sorted((r["threshold"], r["arrivals"]) for r in selection["sweep"] if r["source"].startswith(prefix))
        x, y = zip(*data)
        axes[0, 1].plot(x, y, marker="o", label=label, color=color)
    axes[0, 1].set(title="Development stop threshold", xlabel="Confidence threshold", ylabel="Arrivals / 24", ylim=(0, 25))
    axes[0, 1].legend(frameon=False, fontsize=8)
    labels = ["Ref.\ncanonical", "Selected\ncanonical", "Ref.\nparaphrases", "Selected\nparaphrases"]
    names = ("baseline_fresh", "selected_fresh", "baseline_fresh-text", "selected_fresh-text")
    outcome_chart(axes[1, 0], labels[:2], [nav_counts(read(root / n / "results.json")) for n in names[:2]])
    outcome_chart(axes[1, 1], labels[2:], [nav_counts(read(root / n / "results.json")) for n in names[2:]])
    axes[1, 0].set_title("Fresh canonical instructions (40 trials)")
    axes[1, 1].set_title("Fresh paraphrases (20 trials)")
    for axis in axes.flat:
        axis.grid(axis="y", alpha=.19)
    save(fig, out, "q2_training_and_results.png")

    selected = root / "selected_fresh"
    rows = read(selected / "results.json")
    cases = [next((r for r in rows if (r["reason"] == "arrival") == outcome), None) for outcome in (True, False)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, r, color in zip(axes, cases, (GREEN, ORANGE)):
        if r is None:
            axis.axis("off")
            continue
        trace = read(selected / f"{r['layout']}_{r['target']}.json")
        axis.plot([t["x"] for t in trace], [t["y"] for t in trace], color=color)
        axis.scatter(*r["goal_xy"], color=color, marker="x", label="Goal")
        axis.scatter(*r["initial_xy"], color=GRAY, marker="o", label="Start")
        axis.set(title=f"{r['layout']} {r['target']} · {r['reason']}",
                 xlabel="World x (m)", ylabel="World y (m)", aspect="equal")
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Q2 selected configuration · first success and first failure")
    save(fig, out, "q2_navigation.png")

    grounding = read(selected / "grounding.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    for axis, (name, cases) in zip(axes, grounding.items()):
        axis.imshow(plt.imread(selected / f"grounding_{name}.png"))
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(name.replace("_", " ").title(), loc="left")
        captions = []
        for instruction, values in cases.items():
            yaw = values["applied"][1] * .45
            captions.append(f"{instruction}: yaw {yaw:+.3f} rad/s")
        axis.set_xlabel("\n".join(captions), fontsize=9)
    fig.suptitle("Q2 uses instruction and marker location to choose a turn")
    save(fig, out, "q2_instruction_and_marker_swap.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--q1", nargs=2, action="append", default=[], metavar=("LABEL", "RUN"))
    parser.add_argument("--q1-trace", type=Path)
    parser.add_argument("--vla", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    architecture(args.out)
    if args.q1:
        q1_curves([(label, Path(path), color) for (label, path), color in zip(
            args.q1, (GRAY, BLUE, ORANGE, GREEN), strict=False
        )], args.out)
    if args.q1_trace:
        q1_paths(args.q1_trace, args.out)
    if args.vla:
        q2_figures(args.vla, Path("training_runs/vla_500_20261204-211308/q2"), args.out)


if __name__ == "__main__":
    main()
