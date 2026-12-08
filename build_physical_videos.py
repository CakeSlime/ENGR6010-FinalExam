"""Build captioned stationary Go2 demonstration videos and combined uploads."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path

import av
from PIL import Image, ImageDraw

from build_submission_videos import BG, ROOT, Slide, WIDTH, HEIGHT, FPS, encode, font
from build_physical_submission import DEFAULT_RUN, FIGURES, excerpt

VIDEOS = ROOT / "submission/videos"


class PhysicalSlide(Slide):
    def __init__(self, question, title, caption=""):
        super().__init__(question,title,caption)
        self.draw.rectangle((49,18,900,56),fill=BG)
        self.text(53,27,f"ENGR 6010  /  {question}  /  PHYSICAL GO2  /  STATIONARY",17,bold=True)


def board(question,title,image,caption):
    slide = PhysicalSlide(question,title,caption)
    with Image.open(image) as view:
        slide.photo(view, 58, 129, 1164, 460)
    return slide.image


def camera_clip(question, source_file, scratch, original=False):
    frames = []
    times = []
    scratch.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in source_file.read_text().splitlines()]
    origin = records[0]["host_receipt"]
    for sample in records:
        path = scratch / (sample["mask_stem"]+".png")
        excerpt(sample,path)
        moment = sample["host_receipt"]-origin
        times.append(moment if original else moment / 1e9)
        frames.append(board(question, "Recorded Go2 camera excerpt", path,
                     "Playback follows host receipt timing. The camera saw real markers while the robot remained stationary. The background was masked after acquisition."))
    def render(t):
        return frames[max(0,bisect_right(times,t)-1)]
    return max(1,times[-1]+.40), render


def phone_clip(question, video):
    with av.open(str(video)) as container:
        decoded = []
        for frame in container.decode(video=0):
            if frame.time is None:
                continue
            if frame.time > 10.0:
                break
            decoded.append((frame.time, frame.to_image()))
    if len(decoded)<2:
        raise ValueError("Approved phone excerpt is empty")
    # The input is the separately reviewed and sanitized excerpt, not the source phone recording.
    base=decoded[0][0]
    times=[moment-base for moment,_ in decoded]
    frames=[im for _,im in decoded]
    def render(t):
        slide=PhysicalSlide(question,"Stationary Unitree Go2 in the lab",
                            "External phone footage shows the lab setup. Sensor and shadow-mode results are shown separately. Motion control stayed disabled.")
        slide.photo(frames[max(0,bisect_right(times,t)-1)],58,129,1164,460)
        return slide.image
    return times[-1]+.08,render


def scenes_q1(run,scratch,phone):
    title = PhysicalSlide("Q1","Sensor integration on the real Go2",
                          "This physical portion shows stationary acquisition. Measured navigation and forecasting outcomes in the companion segment are from simulation.")
    title.paragraph(58,174,"SDK2 over Ethernet delivered real camera images, point clouds and odometry.",1040,31)
    title.metric(58,355,"10 Hz","cadence needed by the model")
    title.metric(516,355,"≈4 Hz","raw clouds with camera off")
    title.metric(920,355,"0","physical forecasts scored")
    clips = [(7,title.image)]
    if phone:
        clips.append(phone_clip("Q1",phone))
    clips.append(camera_clip("Q1",run/"original_features/features.jsonl",scratch/"q1-original",original=True))
    clips.extend([
        (9,board("Q1","Observed LiDAR point clouds",FIGURES/"lidar.png",
                 "Raw and deskewed samples shown in their recorded coordinate frames. Only observed points within 2 m are plotted.")),
        (7,board("Q1","Stationary odometry",FIGURES/"odometry.png",
                 "Position and yaw offsets show estimator variation during stationary acquisition.")),
        (11,board("Q1","Delivered cadence falls short",FIGURES/"cadence.png",
                  "Raw delivery fell from about 4 Hz with the camera off to 1.9 Hz with it on. The deskewed stream remained below 1 Hz.")),
    ])
    final=PhysicalSlide("Q1","Why forecast scoring remained unavailable",
                        "The real-dog evidence establishes acquisition. The learned Q1 policy was never used to move the physical robot.")
    final.paragraph(60,170,"The 10 Mb/s link received about 9.85 Mb/s. It briefly negotiated 100 Mb/s eleven times and logged four receive CRC errors.",1120,31)
    final.paragraph(60,320,"Network load plausibly contributed. A verified scan sequence needs 0.10 s spacing, calibrated body-frame range bins, synchronized odometry and accepted actions.",1120,29)
    clips.append((11,final.image))
    return clips


def scenes_q2(run,scratch,phone):
    title = PhysicalSlide("Q2","Instructions on real Go2 camera frames",
                          "The frozen policy ran offline on genuine recorded frames. Velocity and stop outputs are proposals.")
    title.paragraph(58,174,"Four additional layouts contributed 74 physical frames. Both canonical instructions were evaluated on each frame.",1080,31)
    title.metric(58,354,"37/37","relative steering agreement")
    title.metric(505,354,"3/37","opposite yaw signs")
    title.metric(933,354,"0/18","near-red stop requests")
    clips=[(8,title.image)]
    if phone:
        clips.append(phone_clip("Q2",phone))
    clips.append(camera_clip("Q2",run/"scene_A/features/features.jsonl",scratch/"q2-A"))
    clips.extend([
        (9,board("Q2","Original and swapped physical views",FIGURES/"camera_initial.png",
                 "Recorded CPU proposals are paired by image and instruction. Turn direction did not consistently select the requested marker.")),
        (12,board("Q2","The upright comparison",FIGURES/"camera_swap.png",
                  "In A/B the left prompt produced more leftward yaw on every pair, but opposite signs appeared only three times.")),
        (11,board("Q2","Farther and near red observations",FIGURES/"camera_distance.png",
                  "Median forward proposals were 0.211 and 0.213 m/s. The near scene produced zero stop requests.")),
    ])
    last=PhysicalSlide("Q2","Transfer limits",
                       "The robot stayed stationary. Physical navigation and stopping remain unverified.")
    last.paragraph(60,160,"Blue-colored background pixels triggered the original mask even with no designated blue station.",1100,30)
    last.paragraph(60,278,"The red panel and blue bin differed from the matched simulation panels. The measured policy call was about 0.50 s per instruction on CPU.",1100,30)
    last.paragraph(60,420,"Geometry filtering and image resizing changed proposals without consistently fixing the response.",1100,29)
    clips.append((10,last.image))
    return clips


def concatenate(sources, path, transition_seconds):
    if path.exists():
        raise FileExistsError(path)
    temporary=path.with_suffix(".tmp.mp4")
    from fractions import Fraction
    with av.open(str(temporary),"w",options={"movflags":"+faststart"}) as out:
        stream=out.add_stream("libx264",rate=FPS)
        stream.width,stream.height=WIDTH,HEIGHT
        stream.pix_fmt="yuv420p"
        stream.options={"crf":"20","preset":"veryfast"}
        index=0
        for source_index, item in enumerate(sources):
            with av.open(str(item)) as source:
                final_card = source.streams.video[0].frames - round(transition_seconds * FPS)
                for frame_index, frame in enumerate(source.decode(video=0)):
                    if source_index == 0 and frame_index >= final_card:
                        image = frame.to_image()
                        draw = ImageDraw.Draw(image)
                        draw.rectangle((42, 614, 1236, 712), fill=BG)
                        draw.text((55, 626), "Stationary Go2 evidence follows. Navigation outcomes above were measured in MuJoCo.",
                                  font=font(22), fill="#F6FAFE")
                        frame = av.VideoFrame.from_image(image)
                    shot=frame.reformat(width=WIDTH,height=HEIGHT,format="yuv420p")
                    shot.pts=index
                    shot.time_base=Fraction(1,FPS)
                    for packet in stream.encode(shot):
                        out.mux(packet)
                    index+=1
        for packet in stream.encode():
            out.mux(packet)
    with av.open(str(temporary)) as check:
        if check.streams.video[0].frames != index:
            raise ValueError("Combined video lost frames")
    temporary.rename(path)


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    for question, name, generate, phone in (
        ("Q1", "Q1_DreamerV3", scenes_q1, args.q1_phone),
        ("Q2", "Q2_VLA", scenes_q2, args.q2_phone),
    ):
        physical=args.out/(name+"_Physical.mp4")
        if not args.combine_only:
            encode(physical,generate(args.run,args.work,phone or args.approved_phone))
        concatenate((VIDEOS/(name+"_Simulation.mp4"),physical),args.out/(name+"_Simulation_and_Physical.mp4"), 6 if question == "Q1" else 7)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--approved-phone",type=Path)
    parser.add_argument("--q1-phone", type=Path, help="Reviewed Q1 excerpt; overrides --approved-phone for Q1")
    parser.add_argument("--q2-phone", type=Path, help="Reviewed Q2 excerpt; overrides --approved-phone for Q2")
    parser.add_argument("--combine-only",action="store_true")
    main(parser.parse_args())
