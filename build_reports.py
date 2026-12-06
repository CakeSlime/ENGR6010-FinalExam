"""Regenerate figures and Word drafts from saved simulation evidence."""

import json
import pickle
import subprocess
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text())


def jsonlines(path):
    return [
        json.loads(line)
        for line in (ROOT / path).read_text().splitlines()
        if line.strip()
    ]


def trial_table(runs):
    lines = [
        "| Controller | Arrivals | Timeouts | Collisions or falls | Mean final waypoint error (m) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, folder in runs:
        results = read(f"runs/{folder}/heldout/results.json")
        count = lambda reason: sum(r["reason"] == reason for r in results)
        lines.append(
            f"| {name} | {count('arrival')}/{len(results)} | {count('timeout')} | {count('collision') + count('fall')} | {np.mean([r['final_error_m'] for r in results]):.3f} |"
        )
    return "\n".join(lines)


def word(q, extra):
    name = "DreamerV3" if q == 1 else "VLA"
    stem = f"ENGR6010_Final_Exam_Q{q}_{name}_Tyler_ODonnell"
    source = (ROOT / "reports" / f"Q{q}.md").read_text() + extra
    subprocess.run(
        [
            "pandoc",
            "--from",
            "markdown",
            "--to",
            "docx",
            "--resource-path",
            str(ROOT),
            "-o",
            str(ROOT / "reports" / (stem + ".docx")),
        ],
        input=source,
        text=True,
        check=True,
    )


def q1():
    runs = [("CPU pilot", "q1_pilot"), ("Higher update ratio", "q1_trained")]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for name, folder in runs:
        metrics = [
            r
            for r in jsonlines(f"runs/{folder}/metrics.jsonl")
            if "train/loss/vector" in r
        ]
        ax[0].plot(
            [r["step"] for r in metrics],
            [r["train/loss/vector"] for r in metrics],
            label=name,
        )
    pred = read("runs/q1_trained/forecast.json")
    hs = [1, 5, 15]
    vals = []
    for key, label in [
        ("model_mae_m", "DreamerV3"),
        ("persistence_mae_m", "Repeat last scan"),
    ]:
        ys = [np.mean([r[key] for r in pred if r["horizon"] == h]) for h in hs]
        vals.append(ys)
        ax[1].plot(hs, ys, "o-", label=label)
    for a in ax:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    ax[0].set(xlabel="Environment steps", ylabel="Vector reconstruction loss")
    ax[1].set(xlabel="Forecast horizon (steps)", ylabel="Mean ray error (m)", xticks=hs)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/q1.png", dpi=160)
    plt.close(fig)
    ckpt = next((ROOT / "runs/q1_trained/ckpt").glob("*/agent.pkl"))
    with ckpt.open("rb") as f:
        counters = pickle.load(f)["counters"]
    word(
        1,
        f"""
## Simulation results

The first run saved 189 updates after 1,600 environment actions. Its four closed-loop evaluations yielded two timeouts and two collisions. The subsequent run increased training intensity and shortened optimizer warm-up. Its saved checkpoint contains {counters["updates"]:,} gradient updates and {counters["actions"]:,} action calls. These comparisons involve two changes together. The trials measure their combined outcome.

![Figure 1. Training loss and held-out open-loop scan error.](figures/q1.png){{width=6.2in}}

The trained model’s mean ray errors at 1, 5 and 15 steps were {", ".join(f"{v:.3f}" for v in vals[0])} m. Repeating the final scan gave {", ".join(f"{v:.3f}" for v in vals[1])} m. Many rays point into empty space, making persistence competitive in this task. The test used {len(pred) // 3} forecast windows across four expert recordings. Overlapping windows are dependent observations.

{trial_table(runs + [("Scripted reference", "expert")])}

Each closed-loop controller was scored on red and blue trials in the same two reserved layouts. Range prediction, waypoint approach and stopping are separate outcomes. Simulated contacts and timeouts remain in the results.

## Physical evidence and reproduction

The hardware check and physical demonstration are pending. Start with hardware_preflight.md. The repository README gives exact training, reload, forecast and evaluation commands. Trials and figures use the Go2 simulator revision recorded there. The demonstration clip shows a simulated policy run.

## References

Hafner et al., *Mastering Diverse Domains through World Models*. https://arxiv.org/abs/2301.04104

DreamerV3 authors’ implementation. https://github.com/danijar/dreamerv3

ENGR 6010 Final Exam, slides 2–6, and course lectures on world models and DreamerV1.
""",
    )


def q2():
    pilot = read("runs/q2/metrics.json")
    spatial = read("runs/q2_spatial/metrics.json")
    values = [pilot["test"], spatial["test"], spatial["language_ablated"]]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    bars = ax.barh(
        ["Crop-only VLA", "Spatial VLA", "Spatial VLA, language removed"],
        [v["velocity_mae"] for v in values],
        color=["#577595", "#176b65", "#a76332"],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(xlim=(0, 0.36), xlabel="Mean absolute error, normalized velocity units")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/q2.png", dpi=160)
    plt.close(fig)
    word(
        2,
        f"""
![Figure 1. Comparison on the same 38 held-out sampled frames.](figures/q2.png){{width=6in}}

A second test holds the image fixed. The spatial head requested −0.397 rad/s yaw for red and +0.424 rad/s for blue. Mirroring that image reversed the signs to +0.387 and −0.443 rad/s. This example demonstrates sensitivity to instruction and target position. Reproduce it with inspect_frame.py on recordings/0005_red.npz.

## Closed-loop evaluation

{trial_table([("Crop-only VLA", "q2"), ("Spatial VLA", "q2_spatial"), ("Scripted reference", "expert")])}

All four trials used previously unseen layouts 110 and 111. Each policy controlled its own trajectory. Every action changed the next image. In layout 110, the spatial model stopped near red but missed the tolerance with 0.177 m final error, then completed the independent blue trial with 0.117 m final error. That distinction is lost when reporting only frame-level metrics.

## Physical evidence and reproduction

The next verification uses images taken from the Go2 facing two paper targets. The project includes a stationary image-inspection tool and read-only lab preflight. Field conditions, physical target selection and stopping remain unverified. Simulation runs and model reload commands appear in the README. Genuine physical footage and its YouTube link remain pending.

## References

OpenAI, *CLIP: Connecting Text and Images*. https://github.com/openai/CLIP

Unitree Go2 simulation assets and locomotion implementation. https://github.com/syswonder/robot-unitree-go2-mujoco

ENGR 6010 Final Exam, slides 7–8, and course materials on mapless VLA navigation.
""",
    )


if __name__ == "__main__":
    q1()
    q2()
