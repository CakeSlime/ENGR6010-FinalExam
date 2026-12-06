"""Summarize completed DreamerV3 checkpoint evaluations in an overnight run."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


HORIZONS = (1, 5, 15)
SUITES = ("nominal", "recovery")
OUTCOME_COLORS = {
    "arrival": "#258477",
    "timeout": "#D89744",
    "collision": "#B94B57",
    "fall": "#784990",
    "evaluation_budget": "#8B96A5",
}


def read_stage(stage):
    forecast = json.loads((stage / "forecast.json").read_text())
    horizons = []
    for horizon in HORIZONS:
        rows = [row for row in forecast if row["horizon"] == horizon]
        if not rows:
            raise ValueError(f"Missing horizon {horizon} in {stage / 'forecast.json'}")
        horizons.append({
            "horizon": horizon,
            "windows": len(rows),
            "trajectories": len({row["file"] for row in rows}),
            "model_mae_m": mean(row["model_mae_m"] for row in rows),
            "persistence_mae_m": mean(row["persistence_mae_m"] for row in rows),
        })

    navigation = {}
    for suite in SUITES:
        result_file = stage / suite / "results.json"
        rows = json.loads(result_file.read_text())
        if not rows:
            raise ValueError(f"No trials in {result_file}")
        reasons = Counter(row["reason"] for row in rows)
        navigation[suite] = {
            "arrivals": reasons["arrival"],
            "trials": len(rows),
            "reasons": dict(reasons),
            "mean_final_error_m": mean(row["final_error_m"] for row in rows),
        }
    return {"step": int(stage.name), "forecast": horizons, "navigation": navigation}


@contextmanager
def atomic_output(path):
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        yield temp_path
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_summary(path, stages):
    with atomic_output(path) as temp_path:
        with temp_path.open("w") as output:
            json.dump({"stages": stages}, output, indent=2, allow_nan=False)
            output.write("\n")


def save_plot(figure, path):
    with atomic_output(path) as temp_path:
        figure.savefig(temp_path, dpi=150)
    plt.close(figure)


def step_label(step):
    return f"{step // 1000}k" if step >= 1000 and step % 1000 == 0 else f"{step:,}"


def plot_forecast(run, stages):
    figure, axes = plt.subplots(1, len(HORIZONS), figsize=(10, 3.6), layout="constrained")
    positions = range(len(stages))
    labels = [step_label(stage["step"]) for stage in stages]
    for index, axis in enumerate(axes):
        values = [stage["forecast"][index] for stage in stages]
        axis.plot(positions, [row["model_mae_m"] for row in values],
                  marker="o", color="#176198", label="DreamerV3")
        axis.plot(positions, [row["persistence_mae_m"] for row in values],
                  marker="s", linestyle="--", color="#A56827", label="Persistence")
        axis.set_title(f"Horizon {HORIZONS[index]}")
        axis.set_xticks(positions, labels)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean absolute error (m)")
    axes[-1].legend(frameon=False)
    figure.suptitle("LiDAR forecast error")
    figure.supxlabel("Checkpoint environment step")
    save_plot(figure, run / "forecast_mae.png")


def plot_navigation(run, stages):
    figure, axes = plt.subplots(1, len(SUITES), figsize=(9, 4.1), layout="constrained")
    positions = range(len(stages))
    labels = [step_label(stage["step"]) for stage in stages]
    for axis, suite in zip(axes, SUITES):
        values = [stage["navigation"][suite] for stage in stages]
        seen = {reason for row in values for reason in row["reasons"]}
        ordered = [reason for reason in OUTCOME_COLORS if reason in seen]
        ordered.extend(sorted(seen - OUTCOME_COLORS.keys()))
        bottom = [0] * len(stages)
        for reason in ordered:
            counts = [row["reasons"].get(reason, 0) for row in values]
            axis.bar(positions, counts, bottom=bottom, width=0.65,
                     color=OUTCOME_COLORS.get(reason, "#555555"),
                     label=reason.replace("_", " ").capitalize())
            bottom = [base + count for base, count in zip(bottom, counts)]
        for position, row in zip(positions, values):
            axis.annotate(f'{row["arrivals"]}/{row["trials"]} arrivals',
                          (position, row["trials"]), xytext=(0, 3),
                          textcoords="offset points", ha="center", fontsize=8)
        axis.set_title(suite.capitalize())
        axis.set_xticks(positions, labels)
        axis.set_ylim(0, 1.2 * max(bottom))
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                    ncols=2)
    axes[0].set_ylabel("Trials")
    figure.suptitle("Closed-loop navigation outcomes")
    figure.supxlabel("Checkpoint environment step")
    save_plot(figure, run / "navigation_outcomes.png")


def plot_losses(run):
    metrics = run / "train" / "metrics.jsonl"
    if not metrics.is_file():
        return
    losses = {}
    with metrics.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Interrupted append-only logs can contain an incomplete row.
                continue
            for name, value in row.items():
                if name.startswith("train/loss/") and math.isfinite(value):
                    losses.setdefault(name, {})[row["step"]] = value
    if not losses:
        return
    series = sorted(losses.items())
    figure, axes = plt.subplots((len(series) + 2) // 3, 3, squeeze=False,
                               figsize=(10, 2.3 * ((len(series) + 2) // 3)),
                               layout="constrained")
    for axis, (name, points) in zip(axes.flat, series):
        steps, values = zip(*sorted(points.items()))
        axis.plot(steps, values, marker=".", markersize=3, linewidth=1, color="#176198")
        axis.set_title(name.removeprefix("train/loss/"))
        axis.grid(alpha=0.25)
    for axis in list(axes.flat)[len(series):]:
        axis.set_visible(False)
    figure.suptitle("Reported DreamerV3 training losses")
    figure.supxlabel("Environment step")
    save_plot(figure, run / "training_losses.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    stages = [marker.parent for marker in (args.run / "stages").glob("*/complete")
              if marker.is_file() and marker.parent.name.isdecimal()]
    stages = [read_stage(path) for path in sorted(stages, key=lambda path: int(path.name))]
    if not stages:
        parser.error(f"No completed stages under {args.run / 'stages'}")
    write_summary(args.run / "summary.json", stages)
    plot_forecast(args.run, stages)
    plot_navigation(args.run, stages)
    plot_losses(args.run)
    print(f"Summarized {len(stages)} completed stages in {args.run}")


if __name__ == "__main__":
    main()
