"""Update the existing ENGR 6010 Word reports with measured Go2 evidence."""
import argparse
import json
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "submission/evidence/physical/figures"
NAMES = ("ENGR6010_Final_Exam_Q1_DreamerV3_Tyler_ODonnell",
         "ENGR6010_Final_Exam_Q2_VLA_Tyler_ODonnell")


def old_section(doc, heading, next_heading):
    start = next(p for p in doc.paragraphs if p.text.startswith(heading))
    stop = next(p for p in doc.paragraphs if p.text.startswith(next_heading))
    active = False
    for elm in list(doc.element.body):
        if elm == start._p:
            active = True
        elif elm == stop._p:
            break
        elif active:
            doc.element.body.remove(elm)
    return start, stop


def paragraph(doc, before, value, style="Normal"):
    return before.insert_paragraph_before(value, style)


def add_figure(doc, before, name, caption, width=6.25):
    image = paragraph(doc, before, "", "Caption")
    image.add_run().add_picture(str(FIG / name), width=Inches(width))
    image.paragraph_format.keep_with_next = True
    caption = paragraph(doc, before, caption, "Caption")
    caption.paragraph_format.keep_with_next = False


def table(doc, before, title, headings, data):
    style = "Table Caption" if "Table Caption" in doc.styles else "Caption"
    paragraph(doc, before, title, style)
    grid = doc.add_table(rows=0, cols=len(headings))
    grid.style = doc.tables[0].style if doc.tables else "Normal Table"
    for i, row in enumerate([headings, *data]):
        node = grid.add_row()
        properties = node._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if i == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for cell, value in zip(node.cells, row, strict=True):
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.space_before = Pt(4)
            run = p.add_run(str(value))
            run.font.size = Pt(9)
            if i == 0:
                run.bold = True
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "DAE8F2")
                cell._tc.get_or_add_tcPr().append(shade)
    before._p.addprevious(grid._tbl)


def q1(doc, evidence):
    start, stop = old_section(doc, "9. Physical", "10. Reproduction")
    start.text = "9. Physical Go2 integration and sensor limits"
    start.paragraph_format.page_break_before = True
    abstract = next(p for p in doc.paragraphs if p.text.startswith("I trained"))
    abstract.text = abstract.text.replace(" Real Go2 evaluation is pending.", "")
    abstract.add_run(" Stationary Go2 acquisition verified the hardware interface. Cloud delivery and missing calibration and action provenance prevented physical forecast scoring.")
    paragraph(doc, stop, "In the December 7 lab session, the Dell received genuine Go2 video through the SDK2 image-read service and received PointCloud2 and SportModeState messages over Ethernet DDS. Motion control and the LiDAR power publisher stayed disabled. The initial original and swapped recordings each saved 10 camera frames and three deskewed clouds. They saved 443 and 440 odometry records respectively. The swapped recording ended with its newest LiDAR sample 1.125 s old, over the 1.000 s freshness bound. In the original and swapped recordings, median LiDAR-to-nearest-odometry host receipt offsets were about 2.0 and 1.1 ms. Host receipt proximity alone cannot establish device-time alignment.")
    table(doc, stop, "Table 7. Delivered cloud rates in eight-second physical diagnostics.", ("Condition","Raw cloud count / rate (Hz)","Deskewed count / rate (Hz)","Camera frames"),
          [(label, f"{raw['count']} / {raw['rate_hz']:.2f}", f"{desk['count']} / {desk['rate_hz']:.2f}" if desk else "Unsubscribed",
            test["streams"].get("camera", {}).get("count",0))
           for test in evidence["q1"]["trials"].values()
           for label, raw, desk in [(test["label"],test["streams"]["raw"],test["streams"].get("deskewed"))]])
    add_figure(doc, stop, "lidar.png", "Figure 6. Genuine Go2 clouds. Each panel uses the recorded coordinate frame. The presentation crop retains points within a 2 m planar radius.")
    add_figure(doc, stop, "odometry.png", "Figure 7. Stationary odometry from the 32-sample DDS-history run. Positions and yaw are shown relative to the first record. Small reported variations are estimator outputs.")
    add_figure(doc, stop, "cadence.png", "Figure 8. LiDAR cloud counts and device-stamp intervals. The dotted lines mark the 10 Hz rate and 0.10 s step required by the simulator.")
    paragraph(doc, stop, "9.1 Ethernet diagnostics and forecast eligibility", "Heading 2")
    paragraph(doc, stop, "The Dell advertised 10/100 Mb/s in half and full duplex and 1,000 Mb/s in full duplex. Auto-negotiation settled at 10 Mb/s full duplex. Measured receive traffic was about 9.85 Mb/s. Eleven brief 100 Mb/s links each dropped after about 0.8 s. The host logged four receive CRC errors and zero receive drops. The raw cloud payload was about 134 kB, which would require about 10.7 Mb/s at 10 Hz before overhead. Link saturation plausibly contributed to sparse delivery, especially while camera RPCs shared the link. Sensor publication rate and losses before reader delivery remain unmeasured.")
    paragraph(doc, stop, "The closest useful test was the camera-off raw stream, at about 4 Hz. None of the six diagnostic traces supplied consecutive device-stamped clouds in the 85–115 ms interval used for the cadence check. A 15-step forecast needs at least 23 consecutive observations, including eight context observations, plus 22 aligned and genuinely accepted action transitions. The measured stream also lacks verified 36-sector body-frame coverage, range and sensor extrinsics, device-clock alignment, a surveyed goal in the odometry frame, and a logged accepted initial zero. Interpolation would obscure missing measurements. The physical outcome is a sensor-integration result, with no calibrated physical forecast MAE or autonomous navigation claim.")
    add_figure(doc, stop, "camera_original.png", "Figure 9. Physical Go2 camera with the observed marker regions retained at their original normalized image locations. The background is masked for publication.", width=5.55)
    paragraph(doc, stop, "Physical evidence is indexed under submission/evidence/physical/ in the project repository. The public figures are derived from untouched local captures. Read the frozen simulation checkpoint and scene manifests before reproducing policy tests. The project records notebook-free commands for the captured-input workflow.")
    for p in doc.paragraphs:
        if p.text.startswith("[5] O’Donnell"):
            p.add_run("  Physical evidence and reproduction notes: submission/evidence/physical/README.md.")
        if p.text.startswith("Every performance measurement"):
            raise RuntimeError("Stale Q1 physical section")
        if p.text.startswith("The compact evidence archive"):
            p.add_run(" For Go2 sensor results, use the curated physical manifest under submission/evidence/physical/.")
        if p.text.startswith("checkpoint=training_runs/q1_final_obstacle"):
            p.text = "checkpoint=submission/checkpoints/dreamerv3_selected"


def q2(doc, evidence):
    start, stop = old_section(doc, "7. Physical", "8. Limitations")
    start.text = "7. Physical Go2 shadow inference"
    start.paragraph_format.page_break_before = True
    abstract = next(p for p in doc.paragraphs if p.text.startswith("I built"))
    if "physical" in abstract.text.lower():
        abstract.text = ". ".join(s for s in abstract.text.split(". ") if not (
            "physical" in s.lower() and ("pending" in s.lower() or "prepar" in s.lower()))).strip()
    abstract.add_run(" On real camera inputs, the frozen policy showed relative steering sensitivity, yet it made zero stopping requests on 18 near-marker frames.")
    paragraph(doc, stop, "On December 7, the Go2 remained stationary for an initial original/swap pair and four additional layouts. A placed the upright red marker left of the shorter blue bin. B swapped those objects. C removed the blue station and recorded the farther red marker. D moved the red marker nearer. A, B, C and D provided 19, 18, 19 and 18 additional native 1920 × 1080 frames respectively. The two initial layouts supplied 10 each. The lab capture retained host receipt times. The camera SDK did not expose frame exposure timestamps in this workflow.")
    paragraph(doc, stop, "The frozen corrective checkpoint was verified against its SHA-256 manifest. Both canonical prompts were evaluated on each unchanged recorded frame using the usual crop, CLIP preprocessing and original geometry features. The stop threshold remained 0.98. The recorded operator setup labels establish layout identity. Exact camera-to-marker distances, board dimensions and independent measurement records were unavailable. The 0.34 × 0.52 m simulated panel face and suggested 1.38 m and 0.43 m camera-face depths are nominal design targets. The physical red panel and blue bin differed in geometry, and the red face in D lay slightly right of center.")
    add_figure(doc, stop, "camera_swap.png", "Figure 5. Genuine A/B Go2 marker regions and median native model proposals. Masking was applied for publication after the policy calls. Regions retain their recorded image coordinates.")
    layout = evidence["q2"]["layouts"]
    table(doc, stop, "Table 5. Frozen native-input outputs on the four physical layouts. Values are medians.",
          ("Layout / prompt","Frames","Forward (m/s)","Yaw (rad/s)","Stop score","CPU (ms)"),
          [(f"{key} / {target}",row["frames"],f"{row['vx_mps']:+.3f}",f"{row['yaw_radps']:+.3f}",
            f"{row['stop_probability']:.2e}",f"{row['cpu_ms']:.1f}")
           for key in "ABCD" for target,row in layout[key]["prompts"].items()])
    paragraph(doc, stop, "The left-target prompt gave a more positive yaw than the right-target prompt on 37/37 paired frames in A/B, and only 3/37 pairs gave opposite yaw signs. Positive yaw means left in the simulation convention. Both prompts had negative median yaws in both layouts. B’s red center fell near the camera midpoint, so its absolute turn-sign check was unscored. Relative steering responded to the instruction. These frames cannot establish reliable goal selection, a physical steering response or closed-loop performance.")
    add_figure(doc, stop, "camera_distance.png", "Figure 6. Farther and near red-marker observations and median proposals. The near red prompt produced zero stops on 18 frames. Camera regions were masked after inference.")
    paragraph(doc, stop, "Warmed single-prompt CPU medians were roughly 0.50 s across the four layouts and exclude JPEG decoding and model loading. On the red prompt, median forward proposals were 0.211 m/s on the farther scene and 0.213 m/s on the near scene, with zero stops in either. The near red median stop score was 3.43 × 10⁻¹⁷. A simulated single-red reference at the nominal near distance also failed to request a stop. This suggests a stopping generalization gap, with no validated real-world standoff or distance-response curve.")
    paragraph(doc, stop, "The baseline color test uses a fixed channel-dominance threshold and an unweighted mean centroid plus a full bounding extent. Background artifacts can expand the extents even when most selected pixels are on the board. Blue masks occurred on all 37 frames in the C/D setup with no designated blue station. Two independent ablations held the frozen checkpoint fixed. Filtering to the largest connected color component changed the A red median yaw from −0.029 to +0.132 rad/s and made the blue prompt’s yaw positive. Center-cover resize to 160 × 96 for the CLIP input alone also changed outputs. Neither test yielded consistent steering and stopping. Physical camera framing, varied panel appearance, background colors and the learned stop head remain plausible contributors.")
    paragraph(doc, stop, "Only recorded observations and offline model proposals were used in the lab comparison. The physical robot remained stationary with motion control disabled.")
    for p in doc.paragraphs:
        if p.text.startswith("Slide 8 [1]"):
            p.text = ("Slide 8 [1] requests training data and code, a detailed README, a Word report and a GitHub-linked YouTube video covering simulation and the real dog. The project repository contains the frozen simulation results and privacy-screened stationary hardware evidence. The physical video shows the actual acquisition and offline proposals. YouTube URLs are entered after upload. https://github.com/CakeSlime/ENGR6010-FinalExam")
        if p.text.startswith("[5] O’Donnell"):
            p.add_run(" Physical results and provenance: submission/evidence/physical/README.md and results.json.")


def main(args):
    if args.source.resolve() == args.out.resolve():
        raise ValueError("Provide a separate output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    evidence = json.loads((FIG.parent / "results.json").read_text())
    for name, update in zip(NAMES,(q1,q2),strict=True):
        doc = Document(args.source / (name+".docx"))
        update(doc,evidence)
        for para, following in zip(doc.paragraphs, doc.paragraphs[1:]):
            if para._p.xpath(".//w:drawing") and following.text.startswith("Figure "):
                para.paragraph_format.keep_with_next = True
                following.paragraph_format.keep_together = True
        doc.save(args.out / (name+".docx"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"final_reports")
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
