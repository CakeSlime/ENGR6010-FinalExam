"""Original interactive VLA scenes, backed by the project's frozen evidence."""

from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
import time

from PIL import Image, ImageSequence

from ui import ROOT, Scene

EVIDENCE = ROOT / "submission/evidence/q2"
DEMOS = ROOT / "submission/demonstrations/q2"
SOURCES = ROOT / "submission/videos/sources"
RECORDED = ROOT / "presentation/assets/q2_recorded_probe.json"
COLORS = {"red": "#b93344", "blue": "#2a5da6"}


@lru_cache(maxsize=24)
def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def toggle(s, key, choices):
    current = s.values.get(key, choices[0])
    s.values[key] = choices[(choices.index(current) + 1) % len(choices)]


def arrow(c, x0, x1, y, accent="teal"):
    c.line((x0, y), (x1, y), accent, 3)
    c.line((x1 - 9, y - 7), (x1, y), accent, 3)
    c.line((x1 - 9, y + 7), (x1, y), accent, 3)


def stat(c, x, y, number, label, color="teal", width=300):
    c.text(x, y, number, 49, color, bold=True)
    c.text(x, y + 62, label, 23, "muted", max_width=width)


def architecture(c, s, t):
    boxes = [(96, 281, 620, 797), (660, 281, 1216, 797), (1257, 281, 1824, 797)]
    for index, box in enumerate(boxes):
        c.panel(box, "white" if index <= s.stage else "soft", "rule")
    c.text(124, 311, "Two inputs", 39, bold=True)
    c.image(DEMOS / "fresh_grounding_original.png", (123, 380, 593, 653))
    c.text(125, 677, "Front RGB · 160 × 96 pixels", 24, "muted")
    c.pill(125, 723, "“Inspect the red station”", COLORS["red"], 24)

    c.text(688, 311, "Spatial fusion", 39, "ink" if s.stage >= 1 else "muted", bold=True)
    if s.stage >= 1:
        c.text(688, 398, "Frozen CLIP ViT-B/32", 31, "teal", bold=True)
        c.text(688, 447, "3 overlapping crops + instruction", 26, max_width=484)
        c.text(688, 508, "Learned 512 → 32 projections", 26, max_width=484)
        c.text(688, 556, "Image × text, for each crop → 96", 26, max_width=490)
        c.line((688, 609), (1176, 609), "rule", 2)
        c.text(688, 635, "+ 5 language-weighted marker cues", 27, "teal", bold=True, max_width=489)
        c.text(688, 697, "Visibility · centroid x/y · width/height", 23, "muted", max_width=492)
    else:
        c.text(688, 402, "Image and language encoders", 27, "muted", max_width=460)

    c.text(1285, 311, "Learned action head", 39, "ink" if s.stage >= 2 else "muted", bold=True)
    if s.stage >= 2:
        c.text(1285, 397, "101 → 96 → 64 → 3", 36, "teal", bold=True)
        c.text(1285, 474, "Forward", 27, bold=True)
        c.text(1285, 516, "0 to 0.22 m/s · sigmoid", 24, "muted")
        c.text(1285, 567, "Yaw", 27, bold=True)
        c.text(1285, 609, "±0.45 rad/s · tanh", 24, "muted")
        c.text(1285, 661, "Stop", 27, bold=True)
        c.text(1285, 703, "Zero both commands if p > 0.98", 24, "muted")
    else:
        c.text(1285, 402, "Motion and stopping", 27, "muted")

    for i, (left, right) in enumerate(((625, 654), (1221, 1251)), 1):
        arrow(c, left, right, 554, "teal" if s.stage >= i else "rule")
        if s.stage >= i and t < 1.3:
            c.circle(left + (right - left) * min(1.0, t / 1.3), 554, 5, "teal")
    c.text(96, 846, "Frozen encoder: 151,277,313 parameters", 28, "ink", bold=True)
    c.text(878, 846, "Trainable action head: 49,027 parameters", 28, "ink", bold=True)
    c.text(96, 901, "Policy inputs are RGB and text. Waypoint geometry is available to the training teacher and evaluator.", 24, "muted", max_width=1650)


def train(c, s, t):
    c.panel((96, 280, 958, 913), "white", "rule")
    c.panel((990, 280, 1824, 913), "white", "rule")
    if s.stage == 0:
        c.text(126, 311, "Start with expert demonstrations", 38, bold=True)
        stat(c, 126, 424, "72", "expert episodes")
        stat(c, 408, 424, "4,480", "raw camera/action frames")
        c.text(126, 594, "One episode for each target on every layout", 27, bold=True)
        c.text(126, 657, "Keep frames from one layout together in train, validation or offline test.", 29, "muted", max_width=770)
        c.text(1021, 311, "Behavior cloning", 38, bold=True)
        c.text(1021, 413, "RGB + text", 35, bold=True)
        arrow(c, 1250, 1390, 435)
        c.text(1430, 413, "Motion + stop", 35, bold=True)
        c.text(1021, 519, "Velocity MSE + weighted stop loss", 31, "teal", bold=True)
        c.text(1021, 602, "Frozen CLIP features train only the action head. The reference was trained for 500 epochs.", 29, "muted", max_width=730)
    elif s.stage == 1:
        c.text(126, 311, "Learn from recovery states", 38, bold=True)
        stat(c, 126, 416, "36", "corrective roll-ins")
        stat(c, 390, 416, "2,398", "raw roll-in frames")
        c.text(126, 565, "Teacher labels  ·  256 stops", 30, "teal", bold=True)
        c.text(126, 634, "In 1,608 frames the teacher's requested action differed from the executed roll-in action.", 28, max_width=740)
        c.text(1021, 311, "Corrective roll-in", 38, bold=True)
        names = ("Learned action", "Perturbed teacher", "Teacher action")
        active = min(2, int(t * .92))
        for i, name in enumerate(names):
            y = 420 + 88 * i
            c.rect((1021, y, 1748, y + 65), "soft" if i != active else "#d3eee7", "rule", 1, 10)
            c.circle(1050, y + 32, 8, "teal" if i == active else "muted")
            c.text(1077, y + 17, name, 26, bold=i == active)
            c.text(1715, y + 19, "4 steps", 23, "muted", anchor="rt")
        c.text(1021, 732, "Each visited frame receives a separate teacher label.", 27, "muted", max_width=731)
    else:
        c.text(126, 311, "Choose on development only", 38, bold=True)
        stat(c, 126, 419, "21/24", "corrective at 0.98")
        stat(c, 435, 419, "17/24", "reference at 0.50", "navy")
        c.text(126, 580, "Selection order", 31, "teal", bold=True)
        c.text(126, 647, "1   Most arrivals\n2   Fewest collisions\n3   Lowest mean endpoint error", 29, max_width=732, spacing=14)
        c.text(1021, 311, "Arrival count by stop threshold", 34, bold=True)
        c.text(1021, 368, "Matched development trials · max 24", 23, "muted")
        sweep = (read_json(EVIDENCE / "selection.json") or {}).get("sweep", [])
        if not sweep:
            c.text(1021, 520, "Archived threshold sweep unavailable", 25, "muted")
            return
        lookup = {("reference" if row["source"].startswith("base") else "selected",
                   row["threshold"]): row["arrivals"] for row in sweep}
        c.text(1120, 431, "Reference", 22, "navy", bold=True)
        c.text(1458, 431, "Corrective", 22, "teal", bold=True)
        for i, threshold in enumerate((.50, .80, .98, .999)):
            y = 491 + 88 * i
            c.text(1021, y, f"{threshold:.3f}".rstrip("0"), 23, bold=True)
            for j, (key, color) in enumerate((("reference", "navy"), ("selected", "teal"))):
                val = lookup.get((key, threshold))
                if val is None:
                    continue
                x = 1120 + j * 338
                c.rect((x, y + 4, x + 229, y + 26), "soft", radius=4)
                c.rect((x, y + 4, x + 229 * val / 24, y + 26), color, radius=4)
                c.text(x + 244, y - 1, str(val), 24, color, bold=True)
        c.text(1021, 860, "The frozen choice is scored on separate fresh layouts.", 24, "muted")


def view_key(s, name, choices):
    close_worker(s)
    toggle(s, name, choices)
    s.values.pop("q2_live", None)
    s.values.pop("q2_worker_note", None)


def live_inputs(s):
    return (s.values.get("q2_probe_model", "selected"), s.values.get("q2_view", "original"),
            s.values.get("q2_target", "red"))


def close_worker(s):
    pending = s.values.pop("q2_worker", None)
    if pending:
        process, _, _ = pending
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        try:
            process.communicate(timeout=.3)
        except subprocess.TimeoutExpired:
            process.stdout.close()
            process.stderr.close()


def recorded(s):
    close_worker(s)
    s.values.pop("q2_live", None)
    s.values.pop("q2_worker_note", None)


def request_live(s):
    recorded(s)
    if s.offline:
        s.values["q2_worker_note"] = "Offline mode blocks worker launch."
        return
    python = ROOT / ".venv-q2-gpu/bin/python"
    worker = ROOT / "presentation/vla_worker.py"
    if not python.is_file() or not worker.is_file():
        s.values["q2_worker_note"] = "Local VLA interpreter or worker is missing."
        return
    model, view, target = live_inputs(s)
    try:
        process = subprocess.Popen(
            [str(python), "-u", str(worker), "--model", model, "--view", view, "--target", target],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except OSError as exc:
        s.values["q2_worker_note"] = str(exc)
        return
    s.values["q2_worker"] = (process, time.monotonic(), (model, view, target))


def poll_worker(s):
    pending = s.values.get("q2_worker")
    if not pending:
        return
    process, started, keys = pending
    if process.poll() is None:
        if time.monotonic() - started > 35:
            close_worker(s)
            s.values["q2_worker_note"] = "Local inference exceeded 35 s."
        return
    s.values.pop("q2_worker")
    stdout, stderr = process.communicate()
    try:
        if process.returncode:
            raise ValueError((stderr.strip().splitlines() or ["Local inference failed."])[-1])
        model, view, target = keys
        entry = json.loads(stdout)["results"][model]
        proposal = entry[view][target]
        for key in ("forward_mps", "yaw_radps", "stop_probability", "threshold", "inference_ms"):
            if not math.isfinite(float(proposal[key])):
                raise ValueError("Invalid live result.")
        s.values["q2_live"] = (keys, proposal, entry["model_load_ms"])
    except (ValueError, KeyError, TypeError) as exc:
        s.values["q2_worker_note"] = str(exc)


def recorded_probe(model, view, target):
    probe = read_json(RECORDED) or {}
    found = probe.get("results", {}).get(model, {}).get(view, {}).get(target)
    if found is not None:
        return found
    if model == "selected":
        # This archival result has no same-call latency measurement.
        saved = read_json(EVIDENCE / "fresh_grounding.json") or {}
        row = saved.get("original" if view == "original" else "marker_swap", {}).get(
            f"Inspect the {target} station")
        if row:
            return dict(
                forward_mps=row["applied"][0] * .22, yaw_radps=row["applied"][1] * .45,
                stop_probability=row["stop_probability"], threshold=.98,
                inference_ms=None, stop_requested=row["stop_probability"] > .98,
            )
    return None


def grounding(c, s, t):
    poll_worker(s)
    model, view, target = live_inputs(s)
    c.panel((96, 280, 1088, 925), "white", "rule")
    c.panel((1120, 280, 1824, 925), "white", "rule")
    c.text(126, 309, "Archived simulator front camera", 28, bold=True)
    c.pill(784, 309, "ORIGINAL" if view == "original" else "MARKERS SWAPPED", "blue", 18)
    path = DEMOS / f"fresh_grounding_{'original' if view == 'original' else 'marker_swap'}.png"
    c.rect((125, 362, 1059, 815), "#101820", radius=10)
    c.image(path, (125, 362, 1059, 815))
    c.text(127, 846, f"“Inspect the {target} station”", 39, COLORS[target], bold=True)
    c.text(1149, 309, "Corrective head" if model == "selected" else "500-epoch reference", 35, bold=True)

    active = s.values.get("q2_live")
    pending = s.values.get("q2_worker")
    note = s.values.get("q2_worker_note")
    live = active is not None and active[0] == (model, view, target)
    if live:
        data = active[1]
        c.pill(1149, 375, "LIVE LOCAL CPU  ·  FIRST CALL", "teal", 19)
    else:
        data = recorded_probe(model, view, target)
        label = "RECORDED  ·  LOCAL CPU"
        if pending:
            label = "LIVE LOADING  ·  SHOWING RECORDED"
        elif note:
            label = "LIVE UNAVAILABLE  ·  RECORDED"
        c.pill(1149, 375, label, "amber" if pending or note else "blue", 19)

    if data is None:
        c.text(1149, 484, "No recorded values available", 31, bold=True, max_width=623)
    else:
        stat(c, 1149, 468, f"{data['forward_mps']:+.3f}", "proposed forward · m/s", "ink")
        stat(c, 1473, 468, f"{data['yaw_radps']:+.3f}", "proposed yaw · rad/s", COLORS[target])
        c.line((1150, 603), (1792, 603), "rule", 2)
        c.text(1150, 626, "Stop probability", 24, "muted")
        probability = data["stop_probability"]
        prob_text = f"{probability:.1%}" if probability >= .001 else f"{probability:.2e}"
        c.text(1150, 660, prob_text, 34, bold=True)
        c.text(1460, 626, "Selected stop threshold", 24, "muted")
        c.text(1460, 660, f"{data['threshold']:.2f}", 34, bold=True)
        latency = data.get("inference_ms")
        timing = "Same-call timing unavailable" if latency is None else f"{latency:.1f} ms policy call"
        qualifier = "first call · excludes load" if live else "recorded median · 3 warm calls"
        c.text(1150, 744, timing, 28, "teal", bold=True)
        c.text(1150, 785, qualifier if latency is not None else "Archived proposal", 22, "muted")
        if live:
            c.text(1150, 845, f"Measured model load: {active[2] / 1000:.2f} s", 21, "muted")
    if pending:
        elapsed = time.monotonic() - pending[1]
        c.text(1150, 850, f"Loading frozen weights and measuring one call   {elapsed:.1f} s", 21, "muted", max_width=637)
    elif note:
        c.text(1150, 845, note, 20, "red", max_width=628)


def evaluation(c, s, t):
    model = s.values.get("q2_comparison_model", "selected")
    paraphrase = s.stage > 0
    kind = "fresh-text" if paraphrase else "fresh"
    c.panel((96, 281, 1098, 925), "white", "rule")
    c.panel((1130, 281, 1824, 925), "white", "rule")
    c.text(126, 313, "Fresh paraphrased instructions" if paraphrase else "Fresh canonical instructions", 38, bold=True)
    c.text(126, 380, "Same layouts and arrival rule for both checkpoints", 26, "muted")
    selected_values = ()
    for i, (key, label, color) in enumerate((
        ("baseline", "500-epoch reference", "navy"),
        ("selected", "Corrective", "teal"),
    )):
        y = 485 + i * 178
        items = read_json(EVIDENCE / f"{key}_{kind}_results.json")
        c.text(126, y, label, 29, bold=True)
        active = model == ("reference" if key == "baseline" else "selected")
        if not items:
            c.text(126, y + 64, "Fresh trial evidence unavailable", 23, "muted")
            continue
        successes = sum(row["reason"] == "arrival" for row in items)
        collisions = sum(row["reason"] == "collision" for row in items)
        if active:
            selected_values = (successes, len(items), collisions,
                               sum(row["final_error_m"] for row in items) / len(items))
            c.pill(504, y, "DETAILS", color, 17)
        c.rect((126, y + 50, 1017, y + 95), "soft", radius=5)
        c.rect((126, y + 50, 126 + 891 * successes / len(items), y + 95), color, radius=5)
        c.text(1017, y + 105, f"{successes}/{len(items)} arrivals  ·  {successes/len(items):.1%}",
               26, color, bold=True, anchor="rt")

    c.text(1160, 313, "Corrective" if model == "selected" else "Reference", 38, bold=True)
    if selected_values:
        successes, total, collisions, error = selected_values
        stat(c, 1160, 401, f"{collisions}/{total}", "collisions", "ink")
        stat(c, 1474, 401, f"{error:.3f} m", "mean endpoint error", "ink")
    c.line((1160, 550), (1790, 550), "rule", 2)
    if paraphrase:
        c.text(1160, 589, "Wording changes the action", 31, "teal", bold=True)
        c.text(1160, 644, "“Check the red panel”\n“Go inspect the blue marker”", 26, max_width=600, spacing=12)
        c.text(1160, 778, "Both heads arrived once. Recognizing the color is insufficient when the learned motion changes.", 27, "muted", max_width=598)
    else:
        c.text(1160, 589, "Offline → closed loop", 31, "teal", bold=True)
        c.text(1160, 644, "Offline: compare actions on recorded frames.\nClosed loop: actions change the next image and whether the robot can stop on target.",
               27, max_width=602, spacing=13)
        c.text(1160, 813, "Corrective: +5 arrivals over the matched reference.", 27, "muted", max_width=605)


REPLAY_CASES = {
    "900 red": ("fresh", 900, "red", DEMOS / "fresh_900_red.gif", EVIDENCE / "fresh_900_red_trace.json"),
    "900 blue": ("fresh", 900, "blue", SOURCES / "q2_fresh_900_blue.gif", SOURCES / "q2_fresh_900_blue_trace.json"),
    "905 blue": ("fresh", 905, "blue", DEMOS / "fresh_905_blue.gif", EVIDENCE / "fresh_905_blue_trace.json"),
    "1100 red": ("fresh-text", 1100, "red", DEMOS / "fresh-text_1100_red.gif", EVIDENCE / "fresh-text_1100_red_trace.json"),
}


def next_replay(s):
    toggle(s, "q2_replay", tuple(REPLAY_CASES))
    s.values["q2_reset_replay"] = True


@lru_cache(maxsize=6)
def gif_duration(path):
    try:
        with Image.open(path) as gif:
            return sum(frame.info.get("duration", 100) for frame in ImageSequence.Iterator(gif)) / 1000
    except (OSError, ValueError):
        return 1.0


def xyplot(c, box, rows, goal, index):
    all_points = [(row["x"], row["y"]) for row in rows]
    minimum_x, maximum_x = min([goal[0], *[p[0] for p in all_points]]), max([goal[0], *[p[0] for p in all_points]])
    minimum_y, maximum_y = min([goal[1], *[p[1] for p in all_points]]), max([goal[1], *[p[1] for p in all_points]])
    x0, y0, x1, y1 = box
    scale = min((x1 - x0) / (maximum_x - minimum_x + .28),
                (y1 - y0) / (maximum_y - minimum_y + .28))
    midpoint = ((minimum_x + maximum_x) / 2, (minimum_y + maximum_y) / 2)

    def project(point):
        return ((x0 + x1)/2 + (point[0] - midpoint[0]) * scale,
                (y0 + y1)/2 - (point[1] - midpoint[1]) * scale)

    x, y = project(goal)
    c.circle(x, y, .16 * scale, "#d6ede7", "teal", 2)
    c.line((x - 8, y - 8), (x + 8, y + 8), "teal", 4)
    c.line((x - 8, y + 8), (x + 8, y - 8), "teal", 4)
    pixels = [project(point) for point in all_points]
    if len(pixels) > 1:
        c.path(pixels, "rule", 3)
    if index > 0:
        c.path(pixels[:index + 1], "navy", 5)
    c.circle(*pixels[0], 6, "muted")
    c.circle(*pixels[index], 9, "navy", "white", 2)


def navigation(c, s, t):
    case = s.values.get("q2_replay", "900 red")
    kind, layout, target, clip, trace = REPLAY_CASES[case]
    c.panel((96, 280, 912, 926), "white", "rule")
    c.panel((944, 280, 1824, 926), "white", "rule")
    c.text(126, 311, f"Layout {layout} · {target.upper()}", 35, COLORS[target], bold=True)
    c.text(976, 311, "Recorded path and stop zone", 35, bold=True)
    points = read_json(trace)
    outcomes = read_json(EVIDENCE / f"selected_{kind}_results.json") or []
    result = next((row for row in outcomes if row["layout"] == layout and row["target"] == target), None)
    if not isinstance(points, list) or not points or not result:
        c.image(clip, (126, 412, 880, 777))
        c.text(976, 456, "Recorded trajectory unavailable", 28, "muted")
        return
    if s.values.pop("q2_reset_replay", False):
        s.values["q2_replay_anchor"] = t
    anchor = s.values.get("q2_replay_anchor", 0)
    if t < anchor:
        anchor = s.values["q2_replay_anchor"] = 0
    fraction = min(1, max(0, (t - anchor) / 8.5))
    index = min(len(points)-1, int(fraction * (len(points)-1)))
    row = points[index]
    c.text(126, 377, f"“{result['instruction']}”", 27, "ink", max_width=745)
    c.rect((126, 430, 881, 794), "#101820", radius=9)
    c.gif(clip, (126, 430, 881, 794), gif_duration(clip) * fraction, False)
    c.pill(126, 831, "ARRIVAL" if result["reason"] == "arrival" else "TIMEOUT",
           "teal" if result["reason"] == "arrival" else "amber", 25)
    c.text(366, 837, f"Final error {result['final_error_m']:.3f} m", 27, bold=True)
    c.text(126, 888, "Frozen corrective policy · recorded simulator trial", 22, "muted")

    c.rect((976, 384, 1794, 695), "soft", "rule", 1, 10)
    xyplot(c, (984, 391, 1786, 688), points, result["goal_xy"], index)
    c.text(995, 649, "0.16 m stop zone", 19, "teal", bold=True)
    c.text(1779, 649, "Robot position", 19, "navy", bold=True, anchor="rt")
    stat(c, 974, 736, f"{row['target_m']:.3f} m", "current target error", "navy")
    stat(c, 1324, 736, f"{row['step']}/{result['steps']}", "recorded decision", "ink")
    stop = result["stopped_outside_radius"]
    c.text(974, 880, f"{stop} stop requests outside the arrival radius", 24, "muted")


SCENES = [
    Scene("q2-architecture", "A visual command becomes a motion proposal",
          "QUESTION 2 · Learn a compact policy for two color-marked inspection stations.",
          "q2", architecture, stages=3),
    Scene("q2-training", "Teach the behavior, then teach recovery",
          "QUESTION 2 · Correct actions on the states that the learned policy visits.",
          "q2", train, stages=3),
    Scene("q2-grounding", "One image, two instructions",
          "QUESTION 2 · Compare the two targets, then swap where the colors appear.",
          "q2", grounding, controls={
              "c": ("Switch instruction", lambda s: view_key(s, "q2_target", ("red", "blue"))),
              "m": ("Swap marker view", lambda s: view_key(s, "q2_view", ("original", "swap"))),
              "b": ("Switch head", lambda s: view_key(s, "q2_probe_model", ("selected", "reference"))),
              "l": ("Run local inference", request_live),
              "o": ("Recorded playback", recorded),
          }, on_leave=close_worker),
    Scene("q2-results", "A better canonical result, a wording gap",
          "QUESTION 2 · The model and threshold are fixed before fresh evaluation.",
          "q2", evaluation, stages=2, controls={
              "b": ("Switch model details", lambda s: toggle(s, "q2_comparison_model", ("selected", "reference"))),
          }),
    Scene("q2-navigation", "An arrival and a premature stop",
          "QUESTION 2 · Replay actual commands and compare the executed path with the goal.",
          "q2", navigation, controls={"t": ("Next recorded trial", next_replay)}),
]


def scenes():
    return SCENES
