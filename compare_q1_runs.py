"""Print a Markdown comparison of matched, completed Q1 checkpoints."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean


HORIZONS = (1, 5, 15)
RAY_CLASSES = ("obstacle", "max_range")


def completed_stages(run):
    stages = {}
    for marker in sorted((run / "stages").glob("*/complete")):
        if marker.is_file() and marker.parent.name.isdecimal():
            step = int(marker.parent.name)
            if step in stages:
                raise ValueError(f"Duplicate completed step {step} in {run}")
            stages[step] = marker.parent
    return stages


def matched_rows(left, right, fields):
    matched = []
    for path in (left, right):
        rows = json.loads(path.read_text())
        keyed = {tuple(row[field] for field in fields): row for row in rows}
        if not rows or len(keyed) != len(rows):
            raise ValueError(f"Empty results or duplicate identities in {path}")
        matched.append(keyed)
    if matched[0].keys() != matched[1].keys():
        raise ValueError(f"Evaluation identities differ between {left} and {right}")
    keys = sorted(matched[0])
    return [[by_key[key] for key in keys] for by_key in matched]


def ray_scores(rows, source):
    scores = [mean(row[f"{source}_mae_m"] for row in rows)]
    for ray_class in RAY_CLASSES:
        count_key = f"{ray_class}_rays"
        total_rays = sum(row[count_key] for row in rows)
        total_error = sum(
            row[f"{source}_{ray_class}_mae_m"] * row[count_key]
            for row in rows if row[count_key]
        )
        scores.append(total_error / total_rays if total_rays else None)
    if any(score is not None and not math.isfinite(score) for score in scores):
        raise ValueError(f"Nonfinite {source} MAE")
    return scores


def compare_forecasts(left, right):
    forecasts = matched_rows(left, right, ("file", "t", "horizon"))
    windows = {(row["file"], row["t"]) for row in forecasts[0]}
    posterior = [[row["posterior"] for row in rows if row["horizon"] == HORIZONS[0]]
                 for rows in forecasts]
    comparisons = [
        ("Posterior at t", [ray_scores(rows, "reconstruction") for rows in posterior], None)
    ]
    for horizon in HORIZONS:
        groups = [[row for row in rows if row["horizon"] == horizon] for rows in forecasts]
        if len(groups[0]) != len(windows) or len(forecasts[0]) != len(HORIZONS) * len(windows):
            raise ValueError(f"Incomplete forecast horizons in {left}")
        for a, b in zip(*groups):
            count_keys = [f"{kind}_rays" for kind in RAY_CLASSES]
            baseline_keys = ["persistence_mae_m"] + [f"persistence_{kind}_mae_m"
                                                       for kind in RAY_CLASSES]
            if any(a[key] != b[key] for key in count_keys + baseline_keys):
                raise ValueError(f"Target ray counts or persistence differ for "
                                 f"{a['file']}, t={a['t']}, h={horizon}")
        comparisons.append((
            f"Horizon {horizon}", [ray_scores(rows, "model") for rows in groups],
            ray_scores(groups[0], "persistence"),
        ))
    for a, b in zip(*posterior):
        if any(a[f"{kind}_rays"] != b[f"{kind}_rays"] for kind in RAY_CLASSES):
            raise ValueError(f"Posterior target ray counts differ between {left} and {right}")
    return comparisons


def format_scores(scores):
    return " / ".join("—" if score is None else f"{score:.3f}" for score in scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()

    baseline = completed_stages(args.baseline)
    candidate = completed_stages(args.candidate)
    steps = sorted(baseline.keys() & candidate.keys())
    if not steps:
        parser.error("The runs have no common completed checkpoint step")
    forecast_lines, navigation_lines = [], []
    try:
        for step in steps:
            left, right = baseline[step], candidate[step]
            for label, scores, persistence in compare_forecasts(
                left / "forecast.json", right / "forecast.json"
            ):
                old, new = map(format_scores, scores)
                reference = format_scores(persistence) if persistence is not None else "—"
                forecast_lines.append(f"| {step:,} | {label} | {old} | {new} | {reference} |")
            for suite in ("nominal", "recovery"):
                left, right = baseline[step] / suite, candidate[step] / suite
                trials = matched_rows(left / "results.json", right / "results.json",
                                      ("layout", "target"))
                a, b = [Counter(row["reason"] for row in rows) for rows in trials]
                count = len(trials[0])
                navigation_lines.append(
                    f"| {step:,} | {suite} | {a['arrival']}/{count} → {b['arrival']}/{count} "
                    f"| {a['collision']}/{count} → {b['collision']}/{count} |"
                )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"Cannot compare matched checkpoints: {error}")

    print(f"Baseline `{args.baseline}` · Candidate `{args.candidate}`\n")
    unmatched = sorted(baseline.keys() ^ candidate.keys())
    if unmatched:
        print("Unmatched completed steps omitted " + ", ".join(f"{step:,}" for step in unmatched) + ".\n")
    print("MAE in metres, shown as all rays / obstacle returns / max-range rays.\n")
    print("| Step | Metric | Baseline | Candidate | Persistence |")
    print("| ---: | --- | --- | --- | --- |")
    print(*forecast_lines, sep="\n")
    print("\n| Step | Suite | Arrivals | Collisions |")
    print("| ---: | --- | ---: | ---: |")
    print(*navigation_lines, sep="\n")


if __name__ == "__main__":
    main()
