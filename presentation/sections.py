"""Application, physical evidence and conclusions for the final exam."""
from dataclasses import dataclass
import json
from functools import lru_cache
from pathlib import Path
from bisect import bisect_right

from ui import ROOT, Scene, color
from physical import EVIDENCE, physical_evidence

SUBMISSION = ROOT / "submission"
CAMERA = SUBMISSION / "demonstrations/q2/fresh_grounding_original.png"


def title(c, s, t):
    c.rect((96, 265, 1824, 928), "dark", radius=22)
    c.image(CAMERA, (932, 303, 1786, 831), fill=True)
    c.text(139, 325, "Two stations.", 70, "white", True)
    c.text(139, 409, "One inspection task.", 66, "white", True)
    c.text(143, 535, "Approach a named station and hold\na repeatable viewing position.", 35, "#e3edf2", spacing=12)
    c.line((143, 660), (840, 660), "#638393", 1)
    c.text(143, 699, "Tyler O’Donnell", 37, "white", True)
    c.text(143, 757, "Middle Tennessee State University", 27, "#d1e0e9")
    c.text(143, 815, "ENGR 6010 AI in Robotics · December 2026", 25, "#d1e0e9")
    c.text(968, 858, "Front camera · MuJoCo simulation", 25, "white", True)


def task(c, s, t):
    c.panel((96, 266, 1080, 926))
    c.panel((1104, 266, 1824, 926))
    c.text(133, 303, "Same simulator and waypoint test", 34, bold=True)
    c.text(133, 357, "Top-down schematic · floor coordinates", 24, "muted")
    c.rect((154, 425, 1020, 812), "soft", "rule", radius=10)
    c.circle(296, 618, 26, "navy")
    c.text(242, 688, "Go2 start", 24, "navy", True)
    c.line((355, 618), (658, 555), "blue", 6)
    c.path(((629, 543), (658, 555), (633, 577)), "blue", 6)
    c.circle(706, 545, 44, None, "teal", 4)
    c.circle(706, 545, 8, "teal")
    c.rect((915, 493, 951, 598), "red", radius=6)
    c.rect((915, 664, 951, 752), "blue", radius=6)
    c.line((706, 608), (933, 608), "muted", 2)
    c.line((706, 601), (706, 615), "muted", 2)
    c.line((933, 601), (933, 615), "muted", 2)
    c.text(819, 628, "0.70 m standoff", 23, "ink", anchor="mt")
    c.text(664, 476, "Goal", 24, "teal", True)
    c.text(133, 851, "Arrival · three low-speed decisions within 0.16 m of the goal", 25, bold=True)
    c.text(1142, 308, "Two questions", 36, bold=True)
    for yy, accent, name, question, note in (
        (385, "blue", "Q1  DreamerV3", "How will the scene change if I move?", "LiDAR, relative waypoint and motion state"),
        (615, "teal", "Q2  Vision–language–action", "Which station did the operator name?", "Front RGB and instruction text"),
    ):
        c.rect((1143, yy, 1783, yy + 179), "soft", radius=12)
        c.rect((1143, yy, 1150, yy + 179), accent)
        c.text(1173, yy + 25, name, 33, accent, True)
        c.text(1173, yy + 82, question, 25, bold=True)
        c.text(1173, yy + 128, note, 23, "muted")
    c.text(1142, 837, "The low-level Go2 gait is shared.", 25, "muted")


@dataclass(frozen=True)
class PhysicalEvidence:
    path: Path | None = None
    report: dict | None = None
    clip: Path | None = None
    status: str = "Awaiting supervised Go2 capture."


def load_physical(path=None, approved_clip=None):
    folder = EVIDENCE if path is None else Path(path)
    curated = folder / "results.json"
    if curated.is_file():
        try:
            report = json.loads(curated.read_text())
            if (report["mode"] == "verified_stationary_physical" and report["motion_enabled"] is False
                    and report["q1"]["forecast_scored"] is False and report["q2"]["physical_controlled_frames"] > 0):
                clip = Path(approved_clip) if approved_clip else SUBMISSION / "videos/Q2_VLA_Physical.mp4"
                return PhysicalEvidence(folder, report, clip)
        except (OSError, KeyError, TypeError, ValueError):
            pass
        return PhysicalEvidence(status="The curated stationary evidence failed validation.")
    if not (folder / "physical_results_summary.json").exists():
        folder = folder / "analysis"
    try:
        report = json.loads((folder / "physical_results_summary.json").read_text())
        if (report["capture"]["mode"] != "stationary_sensor_capture"
                or not report["label"].startswith("STATIONARY SENSOR CAPTURE")):
            return PhysicalEvidence(status="This input does not identify a physical stationary capture.")
    except (OSError, KeyError, AttributeError, TypeError, ValueError):
        return PhysicalEvidence(status="A verified stationary capture summary is required.")
    clip = Path(approved_clip) if approved_clip else folder / "camera_excerpt.gif"
    return PhysicalEvidence(folder, report, clip, "Stationary Go2 capture · offline proposals")


@lru_cache(maxsize=2)
def movie_excerpt(path):
    import av
    times, frames = [], []
    with av.open(str(path), mode="r") as video:
        start = None
        for shot in video.decode(video.streams.video[0]):
            if shot.time is None:
                continue
            if start is None:
                start = shot.time
            moment = shot.time - start
            if moment >= 18:
                break
            if not times or moment >= times[-1] + 0.075:
                frame = shot.to_image()
                frame.thumbnail((1000, 620))
                times.append(moment)
                frames.append(frame)
    return times, frames


def physical(c, s, t):
    evidence = s.physical if s.physical is not None else load_physical()
    if evidence.report and evidence.report.get("mode") == "verified_stationary_physical":
        physical_evidence(c, s, t, evidence, movie_excerpt)
        return
    c.panel((96, 266, 1128, 922))
    c.panel((1153, 266, 1824, 922))
    if evidence.report is None:
        c.pill(133, 303, "PHYSICAL VALIDATION PENDING", "amber", 23)
        c.text(133, 409, "Stationary sensor session", 47, bold=True)
        c.text(133, 495, "Capture the original and swapped marker layouts.\nRetain camera, LiDAR and odometry with their clocks.", 31, spacing=16)
        c.text(133, 661, "Shadow inference", 31, "teal", True)
        c.text(133, 718, "Compare offline policy proposals with the real scene.", 29)
        c.text(133, 819, evidence.status, 24, "muted", max_width=935)
        c.text(1190, 309, "Evidence to review", 34, bold=True)
        for yy, name, summary in (
            (401, "Q1 · Range prediction", "Verified ray coverage, pose, timing and recorded accepted commands."),
            (560, "Q2 · Visual grounding", "Real camera frames and proposals for both station instructions."),
            (717, "Supervised controls", "Manual override and emergency stopping remain independent."),
        ):
            c.text(1190, yy, name, 28, "teal", True)
            c.text(1190, yy + 54, summary, 24, "muted", max_width=565)
        return

    selected = s.values.get("view", "camera")
    c.pill(132, 297, "STATIONARY CAPTURE · SHADOW MODE", "teal", 20)
    boxes = {
        "camera": ("Front camera", "representative_camera.png"),
        "lidar": ("Raw LiDAR returns", "first_lidar_cloud.png"),
        "analysis": ("Offline analysis", "go2_analysis.png"),
    }
    media_box = (126, 394, 1099, 883)
    if selected == "clip":
        c.text(132, 350, "Recorded excerpt", 29, bold=True)
        try:
            if evidence.clip.suffix.lower() in (".gif", ".webp"):
                c.gif(evidence.clip, media_box, t)
            else:
                times, frames = movie_excerpt(evidence.clip)
                c.place(frames[max(0, bisect_right(times, t) - 1)], media_box, False)
                c.text(133, 892, "First 18 seconds · muted playback", 19, "muted")
        except (OSError, IndexError, ValueError, ImportError):
            c.missing(media_box)
    else:
        title_text, file = boxes.get(selected, boxes["camera"])
        c.text(132, 350, title_text, 29, bold=True)
        c.image(evidence.path / file, media_box)
    c.text(1190, 303, "Captured data and proposals", 30, bold=True)
    c.text(1190, 359, "Stationary evidence · no navigation trial", 22, "muted")
    measurements = evidence.report.get("inference", {})
    if not isinstance(measurements, dict):
        measurements = {}
    for idx, (item, label) in enumerate((("q1", "Q1 DreamerV3"), ("q2_red", "Q2 Red"), ("q2_blue", "Q2 Blue"))):
        yy = 430 + 130 * idx
        c.text(1190, yy, label, 27, "teal", True)
        data = measurements.get(item, {})
        try:
            values = f"{int(data['samples'])} proposals · {float(data['med_ms']):.1f} ms median"
        except (KeyError, ValueError, TypeError, OverflowError):
            values = "No verified analysis for this input"
        c.text(1190, yy + 48, values, 22, "muted", max_width=555)
    c.text(1190, 832, "Compare outputs against the actual layout.", 22, "muted", max_width=555)


def conclude(c, s, t):
    c.panel((96, 266, 930, 751))
    c.panel((960, 266, 1824, 751))
    c.text(133, 311, "Q1  World model", 34, "blue", True)
    c.text(133, 391, "50% lower", 68, "blue", True)
    c.text(136, 487, "obstacle reconstruction MAE", 30, bold=True)
    c.text(136, 552, "Aggregate forecast error increased.\nFresh navigation recorded 0 of 20 arrivals\nand 11 collisions.", 29, "muted", spacing=12)
    c.text(997, 311, "Q2  Language-guided policy", 34, "teal", True)
    c.text(997, 391, "31 of 40", 68, "teal", True)
    c.text(1000, 487, "fresh arrivals with canonical wording", 30, bold=True)
    c.text(1000, 552, "Paraphrasing reduced arrivals to 1 of 20.\nPremature stops remained visible in\nrecorded policy traces.", 29, "muted", spacing=12)
    c.rect((96, 780, 1824, 929), "dark", radius=16)
    c.text(135, 816, "Next engineering test", 34, "white", True)
    c.text(135, 874, "Improve LiDAR delivery and calibration, then validate stopping and target selection before supervised motion.",
           27, "#dce9ef", max_width=1620)


def change_view(name):
    def select(state):
        state.values["view"] = name
        state.revision += 1
    return select


INTRO = [
    Scene("title", "Autonomous Intelligent Inspection Using the Unitree Go2",
          "Final exam · DreamerV3 world model and vision–language–action policy", "intro", title),
    Scene("task", "A practical station inspection task",
          "Learning to approach and stop at a useful viewing position", "intro", task),
]

ENDING = [
    Scene("physical", "Physical Unitree Go2 evidence",
          "Stationary acquisition and offline model evaluation", "physical", physical,
          controls={
              "a": ("camera", change_view("camera")), "s": ("LiDAR", change_view("lidar")),
              "d": ("timing", change_view("analysis")), "v": ("clip", change_view("clip")),
              "m": ("upright swap", change_view("swap")), "n": ("far / near", change_view("distance")),
              "o": ("odometry", change_view("odom")),
              "e": ("external view", change_view("external")),
          }),
    Scene("conclusions", "What did the experiments establish?",
          "Frozen checkpoints · fresh simulation evidence", "conclusions", conclude),
]
