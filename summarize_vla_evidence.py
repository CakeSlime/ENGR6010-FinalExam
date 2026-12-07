"""Summarize closed-loop VLA stop and navigation traces without model inference."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median


def summarize(folder):
    trials = json.loads((folder / "results.json").read_text())
    reasons = Counter(row["reason"] for row in trials)
    stopped = 0
    calibration = [[0, 0] for _ in range(5)]
    failures = []
    switches = []
    for result in trials:
        trace = json.loads((folder / f"{result['layout']}_{result['target']}.json").read_text())
        previous = None
        changes = 0
        for row in trace:
            index = min(4, int(row["stop_probability"] * 5))
            calibration[index][0] += 1
            calibration[index][1] += row["target_m"] <= 0.16
            current = row["stop_requested"]
            if previous is not None and previous != current:
                changes += 1
            previous = current
        switches.append(changes)
        if result["reason"] != "arrival":
            stopped += result["stopped_outside_radius"] > 0
            failures.append({
                "seed": result["layout"], "target": result["target"],
                "reason": result["reason"], "first_stop_m": result["first_stop_m"],
                "closest_error_m": result["closest_error_m"], "final_error_m": result["final_error_m"],
                "stop_steps_outside_radius": result["stopped_outside_radius"],
                "last_stop_probability": trace[-1]["stop_probability"],
            })
    return dict(
        trials=len(trials), reasons=dict(reasons),
        by_start={name: dict(Counter(row["reason"] for row in trials if row["recovery"] == rec))
                  for name, rec in (("nominal", False), ("recovery", True))},
        mean_final_error_m=mean(row["final_error_m"] for row in trials),
        mean_progress_m=mean(row["progress_m"] for row in trials),
        mean_path_m=mean(row["distance_traveled_m"] for row in trials),
        median_episode_inference_ms=median(row["inference_ms_median"] for row in trials),
        other_waypoint_visits=sum(row["approached_other_waypoint"] for row in trials),
        failed_with_stop_outside_radius=stopped,
        median_stop_switches=median(switches),
        stop_confidence_bins=[
            {"from": i / 5, "to": (i + 1) / 5, "rows": count, "within_radius": inside}
            for i, (count, inside) in enumerate(calibration)
        ],
        failures=failures,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    results = {}
    for folder in sorted(args.run.iterdir()):
        if (folder / "settings.json").is_file() and (folder / "results.json").is_file():
            results[folder.name] = summarize(folder)
    if not results:
        raise ValueError("No completed VLA traces")
    with args.out.open("x") as output:
        json.dump(results, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
