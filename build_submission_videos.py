"""Encode captioned exam demonstrations from the measured simulation evidence."""
import argparse
from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence


ROOT = Path(__file__).resolve().parent
SUBMISSION = ROOT / "submission"
WIDTH, HEIGHT, FPS = 1280, 720, 15
BG, PANEL, INK, MUTED = "#111F2D", "#1C3143", "#F6FAFE", "#AEC3D3"
BLUE, TEAL, RED, AMBER = "#73C9EE", "#7CDDC6", "#FF9DA2", "#FFD28D"
SOURCES = SUBMISSION / "videos/sources"


def load(path):
    return json.loads(path.read_text())


@lru_cache
def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


class Slide:
    def __init__(self, question, title, caption=""):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.draw = ImageDraw.Draw(self.image)
        self.draw.rectangle((0, 0, WIDTH, 7), fill=BLUE if question == "Q1" else TEAL)
        self.text(53, 27, f"ENGR 6010  /  {question}  /  MUJOCO SIMULATION", 17, MUTED, True)
        self.text(53, 66, title, 42, INK, True)
        if caption:
            self.draw.line((53, 605, 1227, 605), fill="#385368", width=2)
            self.paragraph(54, 625, caption, 1171, 22, INK, gap=5)

    def text(self, x, y, value, size=24, color=INK, bold=False):
        self.draw.text((x, y), value, fill=color, font=font(size, bold))

    def paragraph(self, x, y, value, max_width, size=24, color=INK, gap=8):
        for sentence in value.split("\n"):
            line = ""
            for word in sentence.split():
                next_line = f"{line} {word}".strip()
                if line and self.draw.textlength(next_line, font=font(size)) > max_width:
                    self.text(x, y, line, size, color)
                    y += size + gap
                    line = word
                else:
                    line = next_line
            if line:
                self.text(x, y, line, size, color)
            y += size + gap
        return y

    def box(self, x, y, width, height, fill=PANEL):
        self.draw.rounded_rectangle((x, y, x + width, y + height), radius=14, fill=fill)

    def photo(self, image, x, y, width, height):
        image = image.convert("RGB")
        scale = min(width / image.width, height / image.height)
        image = image.resize((round(image.width * scale), round(image.height * scale)),
                             Image.Resampling.LANCZOS)
        self.image.paste(image, (x + (width - image.width) // 2, y + (height - image.height) // 2))

    def metric(self, x, y, value, label, color=BLUE):
        self.text(x, y, value, 40, color, True)
        self.text(x, y + 53, label, 20, MUTED)


class Clip:
    def __init__(self, path, *, crop=None, shape=(730, 438)):
        self.frames = []
        self.starts = []
        self.duration = 0.0
        with Image.open(path) as source:
            for frame in ImageSequence.Iterator(source):
                rgb = frame.convert("RGB")
                if crop is not None:
                    rgb = rgb.crop(crop)
                self.starts.append(self.duration)
                self.frames.append(rgb.resize(shape, Image.Resampling.LANCZOS))
                self.duration += frame.info.get("duration", 300) / 1000

    def at(self, time):
        return self.frames[bisect_right(self.starts, time) - 1]


def encode(path, scenes):
    output = path.with_suffix(".tmp.mp4")
    if path.exists() or output.exists():
        raise FileExistsError(path)
    frames = 0
    with av.open(str(output), "w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height = WIDTH, HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "veryfast"}
        for duration, render in scenes:
            for index in range(round(duration * FPS)):
                image = render(index / FPS) if callable(render) else render
                frame = av.VideoFrame.from_image(image)
                frame.pts = frames
                frame.time_base = Fraction(1, FPS)
                for packet in stream.encode(frame):
                    container.mux(packet)
                frames += 1
        for packet in stream.encode():
            container.mux(packet)
    with av.open(output) as check:
        stream = check.streams.video[0]
        assert stream.width == WIDTH and stream.height == HEIGHT
        assert stream.frames == frames
        assert next(check.decode(video=0)).width == WIDTH
    output.rename(path)
    print(f"{path}: {frames / FPS:.1f} s at {FPS} fps", flush=True)


def title_card(question, title, summary, camera, headline, caption):
    slide = Slide(question, title, caption)
    slide.box(53, 161, 425, 416)
    slide.paragraph(77, 200, headline, 373, 32, BLUE if question == "Q1" else TEAL)
    slide.paragraph(77, 344, summary, 370, 24)
    slide.photo(camera, 501, 154, 720, 394)
    slide.text(508, 561, "Recorded simulator camera", 17, MUTED)
    return slide.image


def scan_chart(baseline, selected, horizons):
    current = len(horizons) == 1 and horizons[0] == 0
    fig, axes = plt.subplots(1, len(horizons), figsize=(11.7, 4.12), squeeze=False)
    rays = np.arange(36) * 10
    for axis, horizon in zip(axes.flat, horizons):
        if current:
            truth = baseline["current_m"]
            curves = (baseline["reconstructed_m"], selected["reconstructed_m"])
        else:
            index = baseline["horizons_steps"].index(horizon)
            truth = baseline["measured_future_m"][index]
            curves = (baseline["predicted_future_m"][index], selected["predicted_future_m"][index])
            axis.plot(rays, baseline["current_m"], "--", color="#7A6C35", lw=1.8, label="Persistence")
            axis.set_title(f"{horizon} steps ahead  ·  {horizon / 10:.1f} s", fontsize=14)
        axis.plot(rays, truth, color="#172632", lw=2.3, marker="o", ms=2.5, label="Measured")
        axis.plot(rays, curves[0], color="#2C71A3", lw=2, label="Unweighted 1×")
        axis.plot(rays, curves[1], color="#0D796C", lw=2, label="Obstacle-weighted 3×")
        axis.set(xlim=(0, 350), xticks=[0, 90, 180, 270, 350],
                 xlabel="Ray angle from forward (degrees)")
        axis.tick_params(labelsize=10)
        axis.grid(alpha=0.22)
    axes[0, 0].set_ylabel("LiDAR range (m)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend_order = list(range(len(handles))) if current else [1, 2, 3, 0]
    fig.legend([handles[i] for i in legend_order], [labels[i] for i in legend_order],
               ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 0.007),
               frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.065, right=0.976, top=0.89 if not current else 0.94,
                        bottom=0.24, wspace=0.14)
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=115, facecolor="#FFFFFF")
    plt.close(fig)
    stream.seek(0)
    return Image.open(stream).convert("RGB")


def q1_scenes():
    evidence = SUBMISSION / "evidence/q1"
    metrics = load(evidence / "fresh_metrics.json")
    baseline, selected = [load(SOURCES / f"q1_{name}_scan.json") for name in ("baseline", "selected")]
    assert baseline["current_m"] == selected["current_m"]
    assert baseline["measured_future_m"] == selected["measured_future_m"]
    trace = [json.loads(line) for line in (evidence / "selected_trace_nominal_1302_red.jsonl").read_text().splitlines()]
    clip = Clip(SUBMISSION / "demonstrations/q1/selected_3x_nominal_1302_red.gif",
                crop=(0, 40, 480, 328))
    trial = next(row for row in load(evidence / "selected_fresh_navigation.json")["nominal"]
                 if row["layout"] == 1302 and row["target"] == "red")
    assert trial["reason"] == trace[-1]["reason"] == "collision"
    seconds = trial["steps"] / 10
    intro = title_card(
        "Q1", "DreamerV3 world model", "Learn the range consequences of motion toward a standoff waypoint.",
        clip.at(0), "Predict scans and approach an inspection station",
        "Frozen 20,000-step checkpoints. All clips and measurements are from simulation.",
    )

    schema = Slide("Q1", "What the Go2 observes and controls",
                   "10 decisions per second. The waypoint sits 0.70 m before the selected station.")
    schema.box(53, 157, 568, 416)
    schema.box(645, 157, 582, 416)
    schema.text(81, 185, "43 observation values", 31, BLUE, True)
    for index, (label, value) in enumerate((
        ("36", "Horizontal LiDAR rays"),
        ("2", "Body-frame waypoint offsets"),
        ("3", "Body motion measurements"),
        ("2", "Previous applied commands"),
    )):
        y = 251 + index * 64
        schema.text(84, y, label, 28, BLUE, True)
        schema.text(147, y + 3, value, 24)
    schema.text(674, 185, "Two actor commands", 31, BLUE, True)
    schema.text(674, 257, "Forward speed", 23, MUTED)
    schema.text(674, 289, "0 to 0.22 m/s", 40, INK, True)
    schema.text(674, 369, "Yaw rate", 23, MUTED)
    schema.text(674, 403, "−0.45 to +0.45 rad/s", 36, INK, True)
    schema.text(674, 503, "The simulator gait executes the commands.", 21, MUTED)

    posterior = Slide(
        "Q1", "Reconstruct the scan already observed",
        "One archived window · layout 1300, red target · 8 observations through t = 7. "
        "The same rays are scored under both frozen checkpoints.",
    )
    posterior.photo(scan_chart(baseline, selected, (0,)), 53, 158, 1174, 425)
    future = Slide(
        "Q1", "Predict scans at future decisions",
        "Recorded teacher commands drive forecasts. Persistence repeats the last scan. "
        "Unclipped decoder outputs can exceed the 4 m sensor ceiling.",
    )
    future.photo(scan_chart(baseline, selected, (5, 15)), 53, 158, 1174, 425)

    numbers = Slide(
        "Q1", "Obstacle detail improved. Navigation still failed.",
        "Fresh evaluation used 20 learned-policy trials per model and 57 forecast windows "
        "from 20 separate recordings.",
    )
    current = [metrics[m]["posterior_mae_m"][1] for m in ("baseline", "selected")]
    counts = [metrics[m]["combined"]["outcomes"] for m in ("baseline", "selected")]
    numbers.box(53, 150, 1174, 117)
    numbers.metric(75, 162, f"{100 * (1 - current[1] / current[0]):.0f}%", "lower obstacle reconstruction MAE", TEAL)
    numbers.metric(478, 162, "0 / 20", "arrivals for each learned policy", AMBER)
    numbers.metric(883, 162, str(counts[1]["collision"]), "selected-policy collisions", RED)
    numbers.text(53, 296, f"Current obstacle reconstruction: {current[0]:.3f} to {current[1]:.3f} m MAE", 26)
    numbers.text(53, 350, "Fresh aggregate forecast MAE (m)", 24, BLUE, True)
    columns = (691, 858, 1023)
    for h, x in zip((1, 5, 15), columns):
        numbers.text(x, 353, f"H{h}", 22, MUTED, True)
    for row_number, (label, group, color) in enumerate((
        ("Unweighted 1×", metrics["baseline"]["forecast_mae_m"], INK),
        ("Obstacle-weighted 3×", metrics["selected"]["forecast_mae_m"], INK),
        ("Persistence", metrics["persistence_mae_m"], TEAL),
    )):
        y = 396 + 53 * row_number
        numbers.box(53, y - 6, 1174, 46)
        numbers.text(80, y, label, 26, color)
        for h, x in zip(("1", "5", "15"), columns):
            numbers.text(x, y, f"{group[h][0]:.3f}", 26, color, True)

    def failure(t):
        stop = t >= seconds
        slide = Slide(
            "Q1", "Learned-policy failure: overshoot and collision",
            "Arrival needs three consecutive decisions within 0.16 m while nearly stationary "
            "and commanding near-zero forward speed.",
        )
        slide.image.paste(clip.at(clip.starts[-1] if stop else t), (53, 149))
        slide.box(814, 149, 413, 438)
        row = trace[min(int(t * 10), len(trace) - 1)]
        distance = row["next_target_distance_m"] if stop else row["target_distance_m"]
        slide.text(840, 175, "Layout 1302 · Red station", 22, BLUE, True)
        slide.text(840, 216, f"Simulated time  {min(t, seconds):.1f} s", 22, MUTED)
        slide.metric(840, 258, f"{distance:.3f} m", "distance to the goal", AMBER)
        slide.text(840, 362, f"Forward  {row['commanded'][0]:.3f} m/s", 22)
        slide.text(840, 401, f"Yaw       {row['commanded'][1]:+.3f} rad/s", 22)
        if stop:
            slide.text(840, 458, "COLLISION", 39, RED, True)
            slide.text(840, 517, f"Closest approach  {trial['min_error_m']:.3f} m", 21, MUTED)
        else:
            slide.text(840, 472, f"Stop hold  {row['arrival_hold']} / 3", 27, TEAL, True)
        return slide.image

    end = Slide(
        "Q1", "What was learned",
        "Read-only hardware capture and offline analysis are the next lab steps. "
        "Physical Go2 footage and measured results are pending.",
    )
    end.box(53, 160, 1174, 411)
    end.paragraph(87, 206, "Obstacle weighting halved current obstacle-ray error.", 1100, 32)
    end.paragraph(87, 307, "Persistence remained more accurate across all rays at every horizon.", 1100, 32)
    end.paragraph(87, 423, "The selected policy recorded zero arrivals, 11 collisions and nine timeouts.", 1100, 32)
    return [(5, intro), (8, schema.image), (11, posterior.image), (12, future.image),
            (11, numbers.image), (21, failure), (6, end.image)]


def q2_scenes():
    evidence = SUBMISSION / "evidence/q2"
    recordings = SUBMISSION / "demonstrations/q2"
    results = {(x["layout"], x["target"]): x for x in load(evidence / "selected_fresh_results.json")}
    red, blue, timeout = (results[key] for key in ((900, "red"), (900, "blue"), (905, "blue")))
    replay = load(SOURCES / "q2_fresh_900_blue_results.json")
    assert replay["exact_endpoint_and_steps"] and red["reason"] == blue["reason"] == "arrival"
    assert replay["result"]["steps"] == blue["steps"]
    para = next(x for x in load(evidence / "selected_fresh-text_results.json")
                if x["layout"] == 1100 and x["target"] == "red")
    assert timeout["reason"] == para["reason"] == "timeout"
    red_trace = load(evidence / "fresh_900_red_trace.json")
    blue_trace = load(SOURCES / "q2_fresh_900_blue_trace.json")
    timeout_trace = load(evidence / "fresh_905_blue_trace.json")
    para_trace = load(evidence / "fresh-text_1100_red_trace.json")
    actions = load(evidence / "fresh_grounding.json")
    red_clip = Clip(recordings / "fresh_900_red.gif", shape=(568, 340))
    blue_clip = Clip(SOURCES / "q2_fresh_900_blue.gif", shape=(568, 340))
    timeout_clip = Clip(recordings / "fresh_905_blue.gif")
    para_clip = Clip(recordings / "fresh-text_1100_red.gif")
    intro = title_card(
        "Q2", "Vision-language station inspection",
        "A learned head uses camera crops, text and marker geometry to predict forward speed, yaw and stopping.",
        Image.open(recordings / "fresh_900_red.png"), "Inspect the station named in the instruction",
        "Frozen CLIP ViT-B/32 and the selected corrective head. All scenes are simulated.",
    )

    def successes(t):
        slide = Slide("Q2", "Two learned arrivals on the same layout",
                      "Same initial scene, separate trials. Arrival requires three stationary decisions in the goal zone.")
        for x, clip, trace, result, color in (
            (53, red_clip, red_trace, red, RED), (659, blue_clip, blue_trace, blue, BLUE)
        ):
            end = t >= result["steps"] / 10
            slide.text(x, 143, f'“{result["instruction"]}”', 24, color, True)
            slide.image.paste(clip.at(clip.starts[-1] if end else t), (x, 184))
            row = trace[min(int(t * 10), len(trace) - 1)]
            if end:
                slide.text(x, 539, f'ARRIVAL · {result["final_error_m"]:.3f} m final goal error', 23, TEAL, True)
                slide.text(x, 570, f'{result["steps"] / 10:.1f} s · three qualifying stop decisions', 19, MUTED)
            else:
                slide.text(x, 539, f'{t:.1f} s · v {row["commanded_vx_mps"]:.3f} m/s'
                           f' · yaw {row["commanded_yaw_radps"]:+.3f} rad/s', 20)
                slide.text(x, 570, f'Predicted P(stop) {row["stop_probability"]:.3f} · layout 900', 19, MUTED)
        return slide.image

    grounding = Slide(
        "Q2", "Different words and marker positions change yaw",
        "Same camera pose. The signs of the predicted turns reverse when the named target changes "
        "and when the visible markers swap sides.",
    )
    for x, mode, name in ((53, "original", "Original positions"), (662, "marker_swap", "Markers swapped")):
        grounding.text(x, 150, name, 26, TEAL, True)
        grounding.photo(Image.open(recordings / f"fresh_grounding_{mode}.png"),
                        x, 193, 565, 316)
        for index, target in enumerate(("red", "blue")):
            yaw = 0.45 * actions[mode][f"Inspect the {target} station"]["applied"][1]
            grounding.text(x, 521 + 32 * index,
                           f"{target.capitalize()} instruction: {yaw:+.3f} rad/s yaw",
                           22, RED if target == "red" else BLUE)

    original_results = load(evidence / "baseline_fresh_results.json")
    selected_results = list(results.values())
    measured = [[sum(row["reason"] == "arrival" for row in suite),
                 sum(row["reason"] == "collision" for row in suite)]
                for suite in (original_results, selected_results)]
    improvement = Slide(
        "Q2", "Corrective roll-ins improved canonical arrivals",
        "The expert labeled observed states from 36 mixed-policy roll-ins (2,398 frames). "
        "Development trials selected the 0.98 stop threshold.",
    )
    improvement.box(53, 157, 1174, 208)
    improvement.metric(86, 173, f'{measured[0][0]} / 40', "original head · fresh arrivals", BLUE)
    improvement.metric(640, 173, f'{measured[1][0]} / 40', "corrective head · fresh arrivals", TEAL)
    improvement.text(86, 291, "17 / 24 development arrivals", 23, MUTED)
    improvement.text(640, 291, "21 / 24 development arrivals", 23, MUTED)
    improvement.paragraph(74, 410, "The corrective head reached 77.5% on fresh canonical wording. "
                          "Nine trials timed out. Neither head collided in that suite.", 1110, 31)

    def failure(result, trace, clip, start, title, caption):
        def render(t):
            second = min(start + t, result["steps"] / 10)
            done = second >= result["steps"] / 10
            row = trace[min(int(second * 10), len(trace) - 1)]
            slide = Slide("Q2", title, caption)
            slide.image.paste(clip.at(clip.starts[-1] if done else second), (53, 149))
            slide.box(814, 149, 413, 438)
            slide.paragraph(840, 174, f'“{result["instruction"]}”', 365, 24, TEAL)
            slide.text(840, 242, f'Layout {result["layout"]} · {second:.1f} s', 21, MUTED)
            slide.text(840, 282, f'Goal distance  {row["target_m"]:.3f} m', 23)
            slide.text(840, 321, f'Predicted P(stop)  {row["stop_probability"]:.3f}', 22)
            slide.text(840, 360, f'Raw forward  {row["raw_vx_mps"]:.3f} m/s', 22)
            slide.text(840, 399, f'Issued forward  {row["commanded_vx_mps"]:.3f} m/s', 22)
            if done:
                slide.text(840, 475, "TIMEOUT", 37, AMBER, True)
            else:
                slide.text(840, 472, "Arrival radius 0.16 m", 21, MUTED)
            return slide.image
        return render

    stopping = failure(
        timeout, timeout_trace, timeout_clip, 12, "Canonical failure: stopping too early",
        f'The first stop request came at {timeout["first_stop_m"]:.3f} m, outside the 0.16 m arrival radius. '
        "Shown from 12 seconds into the trial.",
    )
    wording = failure(
        para, para_trace, para_clip, 10, "Unseen phrasing remains a limitation",
        "Both heads arrived in only 1 of 20 paraphrase trials. Here the selected policy stops "
        "outside the goal zone. Shown from 10 seconds.",
    )
    end = Slide("Q2", "What was learned",
                "Physical Go2 evaluation and review for hardware deployment are pending.")
    end.box(53, 160, 1174, 411)
    end.paragraph(85, 204, "Both language and the camera view affected the predicted turn.", 1100, 31)
    end.paragraph(85, 308, "Corrective training increased fresh canonical arrivals to 31 of 40.", 1100, 31)
    end.paragraph(85, 413, "Early stops and unfamiliar wording remain the main measured limitations.", 1100, 31)
    return [(5, intro), (13, successes), (11, grounding.image), (10, improvement.image),
            (11, stopping), (13, wording), (7, end.image)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=SUBMISSION / "videos")
    parser.add_argument("--question", choices=("q1", "q2", "both"), default="both")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for question, filename, builder in (
        ("q1", "Q1_DreamerV3_Simulation.mp4", q1_scenes),
        ("q2", "Q2_VLA_Simulation.mp4", q2_scenes),
    ):
        if args.question in ("both", question):
            encode(args.out / filename, builder())


if __name__ == "__main__":
    main()
