"""Interactive views of the curated stationary Go2 measurements."""
from bisect import bisect_right

from ui import ROOT

EVIDENCE = ROOT / "submission/evidence/physical"


def physical_evidence(c, s, t, evidence, load_clip):
    report = evidence.report
    display = s.values.get("view", "camera")
    assets = evidence.path / "figures"
    c.panel((96, 266, 1142, 937))
    c.panel((1166, 266, 1824, 937))
    c.pill(127, 294, "PHYSICAL GO2  ·  STATIONARY RECORDING", "teal", 20)
    media = (126, 386, 1112, 900)
    if display in ("camera", "swap", "distance", "clip", "external"):
        camera(c, evidence, report, display, assets, media, t, load_clip)
    elif display == "analysis":
        sampling(c, report, t)
    else:
        sensors(c, report, display, assets, media)


def camera(c, evidence, report, display, assets, media, t, load_clip):
    selected = {"camera": ("Initial marker configurations", "initial"),
                "swap": ("Upright objects with positions swapped", "swap"),
                "distance": ("Farther and near red marker", "distance"),
                "clip": ("Recorded physical camera evidence", "initial"),
                "external": ("External phone views of the stationary Go2", "initial")}
    title, key = selected[display]
    c.text(127, 351, title, 30, bold=True)
    if display == "external":
        c.image(evidence.path / "external/go2_external_layouts.png", (126, 390, 1112, 849))
    elif display == "clip" and evidence.clip and evidence.clip.is_file():
        try:
            times, frames = load_clip(evidence.clip)
            c.place(frames[max(0, bisect_right(times, t) - 1)], media, False)
        except (OSError, ValueError, IndexError, ImportError):
            c.image(assets / "camera_initial.png", media)
    else:
        c.image(assets / f"camera_{key}.png", media)
    caption = ("Camera photographs · cropped for privacy · setup context" if display == "external"
               else "Recorded video · stationary evidence" if display == "clip"
               else "Original marker pixels · background masked · recorded inference")
    c.text(127, 857, caption, 22, "muted")
    q2 = report["q2"]
    c.text(1203, 304, "Frozen VLA · physical frames", 30, bold=True)
    if display == "distance":
        c.text(1203, 391, "Red prompt · median forward proposal", 24, "muted")
        far = q2["layouts"]["C"]["prompts"]["red"]
        near = q2["layouts"]["D"]["prompts"]["red"]
        c.text(1203, 456, f"{far['vx_mps']:.3f} → {near['vx_mps']:.3f} m/s", 50, "teal", True)
        c.text(1203, 562, f"{near['stop_count']}/{near['frames']} near stop requests", 33, bold=True)
        c.text(1203, 640, f"Median near stop score  {near['stop_probability']:.2e}", 24, "muted")
        c.text(1203, 724, "Threshold 0.98. Exact tape distance not in the captured record.",
               24, "muted", max_width=556)
    else:
        pairs = q2["paired_steering"]
        count = sum(row["n"] for row in pairs)
        ordered = sum(row["ordered_turns"] for row in pairs)
        opposite = sum(row["opposite_turns"] for row in pairs)
        c.text(1203, 391, f"{ordered}/{count}", 64, "teal", True)
        c.text(1205, 480, "left prompt produced more leftward yaw", 26, bold=True)
        c.text(1203, 580, f"{opposite}/{count} opposite yaw signs", 32, bold=True)
        c.text(1203, 650, "Measured on the two upright physical layouts.", 24, "muted", max_width=565)
        c.text(1203, 738, "Blue/red masks also included background pixels.", 24, "muted", max_width=550)
    c.text(1203, 868, "Proposals only · motion control disabled", 22, "muted")


def sampling(c, report, t):
    q1 = report["q1"]
    c.text(127, 351, "Arrival timing over each eight-second window", 30, bold=True)
    tick = min(t % 10, 8)
    x0, x1 = 250, 1083
    c.text(126, 416, "Q1 target", 22, bold=True)
    for i in range(80):
        x = x0 + i / 80 * (x1-x0)
        c.line((x, 457), (x, 485), "muted", 2)
    choices = (("off_pre", "Raw, off", "raw", "teal"), ("on", "Raw, on", "raw", "blue"),
               ("off_pre", "Deskewed", "deskewed", "amber"))
    for i, (key, label, stream, hue) in enumerate(choices):
        y = 531 + i*96
        trial = q1["trials"][key]["streams"][stream]
        c.text(126, y-10, label, 23, hue, True)
        c.line((x0, y), (x1, y), "rule", 2)
        for timestamp in trial["receipt_relative_s"]:
            if timestamp <= tick:
                x = x0 + timestamp/8 * (x1-x0)
                c.line((x, y-26), (x, y+26), hue, 4)
    for i in (0, 2, 4, 6, 8):
        c.text(x0+i/8*(x1-x0), 822, f"{i} s", 22, "muted", anchor="mt")
    c.text(126, 883, "Time since warm-up · actual host take times", 22, "muted")
    c.text(1203, 304, "Delivery versus model cadence", 30, bold=True)
    for i, (value, label) in enumerate((("10 Hz", "Q1 required cadence"),
                                       ("4.25 Hz", "Raw, camera off · first trial"),
                                       ("1.88 Hz", "Raw, camera on"),
                                       ("0.75 Hz", "Deskewed, camera off · first trial"))):
        y = 385 + i*99
        c.text(1203, y, value, 37, "teal" if i==0 else "ink", True)
        c.text(1438, y+7, label, 23, "muted", max_width=315)
    c.text(1203, 790, "9.85 of 10 Mb/s received", 31, "amber", True)
    c.text(1203, 857, "A capacity constraint. Upstream loss is unmeasured.",
           22, "muted", max_width=560)


def sensors(c, report, display, assets, media):
    if display == "odom":
        c.text(127, 351, "Measured odometry · stationary", 30, bold=True)
        c.image(assets / "odometry.png", media)
        caption = "Position relative to start · reported speed and yaw"
    else:
        c.text(127, 351, "Raw and deskewed LiDAR point clouds", 30, bold=True)
        c.image(assets / "lidar.png", media)
        caption = "Observed points within 2 m · each cloud in its received frame"
    c.text(127, 879, caption, 22, "muted")
    c.text(1203, 304, "What the hardware verified", 30, bold=True)
    c.text(1203, 393, "SDK2 Ethernet acquisition", 30, "teal", True)
    c.text(1203, 452, "Valid camera, LiDAR and odometry records.", 24, "muted", max_width=556)
    c.text(1203, 575, "Physical Q1 forecast", 30, "blue", True)
    c.text(1203, 634, "Scoring needs consecutive 0.10 s observations, verified range coverage and accepted actions.",
           24, "muted", max_width=556)
    c.text(1203, 843, "No physical forecast score", 24, "muted")
