"""Summarize the frozen Q1 comparison on the fresh simulation layouts."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_q1_runs import HORIZONS, compare_forecasts


MODELS = ("baseline", "selected")
SUITES = ("nominal", "recovery")
NAV_METRICS = (
    "initial_error_m", "min_error_m", "final_error_m", "distance_traveled_m",
    "min_lidar_return_m", "mean_cmd_forward_mps", "mean_executed_forward_mps",
    "mean_abs_cmd_yaw_radps", "mean_abs_executed_yaw_radps", "stopped_fraction",
    "return_total", "mean_critic_value",
)


def load(path):
    return json.loads(path.read_text())


def summarize_trials(trials):
    return {
        "trials": len(trials),
        "outcomes": dict(Counter(row["reason"] for row in trials)),
        "mean_trial_metrics": {key: mean(row[key] for row in trials) for key in NAV_METRICS},
        "goal_zone_steps": sum(row["close_steps"] for row in trials),
        "close_and_stopped_steps": sum(row["close_and_stopped_steps"] for row in trials),
        "maximum_arrival_hold": max(row["max_hold"] for row in trials),
    }


def warm_latencies(folder, results):
    values = []
    for suite, rows in results.items():
        for row in rows:
            trace = folder / f"{suite}_{row['layout']}_{row['target']}.jsonl"
            with trace.open() as source:
                steps = [json.loads(line) for line in source]
            values.extend(s["inference_ms"] for s in steps if s["step"] > 1)
    p50, p95 = np.quantile(values, (0.5, 0.95))
    return {"samples": len(values), "p50_ms": float(p50), "p95_ms": float(p95)}


def plot(results, comparisons, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.7), layout="constrained")
    outcomes, endpoint, aggregate, obstacle = axes.flat
    y = np.zeros(4)
    trials = [results[model][suite] for suite in SUITES for model in MODELS]
    labels = ["Unweighted\nNominal", "Selected\nNominal",
              "Unweighted\nRecovery", "Selected\nRecovery"]
    for reason, color in zip(
        ("arrival", "collision", "timeout", "fall"), ("#257D64", "#BB5941", "#7C8793", "#A26CAC")
    ):
        counts = np.array([sum(t["reason"] == reason for t in rows) for rows in trials])
        if np.any(counts):
            outcomes.bar(labels, counts, bottom=y, color=color, label=reason.capitalize())
            y += counts
    outcomes.legend(frameon=False, fontsize=9, loc="upper left", ncols=3)
    outcomes.set(title="Navigation outcomes", ylabel="Trials", ylim=(0, 1.16 * max(y)))

    for suite, color in zip(SUITES, ("#28658F", "#B56431")):
        b, s = (results[model][suite] for model in MODELS)
        endpoint.scatter([r["final_error_m"] for r in b], [r["final_error_m"] for r in s],
                         color=color, label=suite.capitalize(), alpha=0.8)
    limit = max(endpoint.get_xlim()[1], endpoint.get_ylim()[1])
    endpoint.plot((0, limit), (0, limit), "--", color="#8C97A0")
    endpoint.set(xlim=(0, limit), ylim=(0, limit), aspect="equal",
                 title="Paired final goal errors", xlabel="Unweighted (m)", ylabel="Selected (m)")
    endpoint.legend(frameon=False, fontsize=9)

    for panel, metric, title in (
        (aggregate, 0, "Forecast error, all rays"), (obstacle, 1, "Forecast error, obstacle returns")
    ):
        for index, (name, color) in enumerate((
            ("Unweighted", "#28658F"), ("Selected", "#257D64")
        )):
            panel.plot(HORIZONS, [pred[index][metric] for _, pred, _ in comparisons],
                       marker="o", color=color, label=name)
        panel.plot(HORIZONS, [ref[metric] for _, _, ref in comparisons],
                   "--", marker="s", color="#8C97A0", label="Persistence")
        panel.set(xticks=HORIZONS, title=title, xlabel="Horizon (steps)", ylabel="MAE (m)", ylim=(0, None))
        panel.legend(frameon=False, fontsize=9)
    for axis in axes.flat:
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Q1 DreamerV3 · frozen comparison on fresh simulation layouts")
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    selected = load(run / "selection.json")
    folders = {model: run / f"{model}_fresh" for model in MODELS}
    trials = {model: load(folder / "trajectories.json") for model, folder in folders.items()}
    for model in MODELS:
        for suite in SUITES:
            pairs = [(r["layout"], r["target"]) for r in trials[model][suite]]
            expected = [(seed, target) for seed in selected[suite] for target in ("red", "blue")]
            if pairs != expected:
                parser.error(f"Unexpected trial identities in {model} {suite}")
    forecast = compare_forecasts(*(folders[model] / "forecast.json" for model in MODELS))
    result = {}
    for model_index, model in enumerate(MODELS):
        results = trials[model]
        result[model] = {
            "checkpoint": selected[model]["checkpoint"],
            "agent_sha256": selected[model]["agent_sha256"],
            **{suite: summarize_trials(results[suite]) for suite in SUITES},
            "combined": summarize_trials([row for suite in SUITES for row in results[suite]]),
            "warm_inference": warm_latencies(folders[model], results),
            "posterior_mae_m": forecast[0][1][model_index],
            "forecast_mae_m": {h: row[1][model_index] for h, row in zip(HORIZONS, forecast[1:])},
        }
    result["forecast_ray_order"] = ["all", "obstacle", "max_range"]
    result["persistence_mae_m"] = {h: row[2] for h, row in zip(HORIZONS, forecast[1:])}
    with (run / "fresh_metrics.json").open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    plot(trials, forecast[1:], run / "fresh_comparison.png")


if __name__ == "__main__":
    main()
