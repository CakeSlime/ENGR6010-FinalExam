#!/usr/bin/env python3
"""Presenter-paced, offline-first ENGR 6010 presentation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

import q1
import q2
from sections import ENDING, INTRO, load_physical
from ui import Canvas, HEIGHT, ROOT, WIDTH, SceneState, color, font, letterbox

SCENES = [*INTRO, *q1.SCENES, *q2.SCENES, *ENDING]
SECTIONS = {
    "1": ("intro", "Inspection task"),
    "2": ("q1", "DreamerV3"),
    "3": ("q2", "Vision–language–action"),
    "4": ("physical", "Go2 evidence"),
    "5": ("conclusions", "Conclusions"),
}
SECTION_TEXT = {
    "intro": "FINAL EXAM",
    "q1": "QUESTION 1  ·  DREAMERV3 WORLD MODEL",
    "q2": "QUESTION 2  ·  VISION–LANGUAGE–ACTION POLICY",
    "physical": "PHYSICAL GO2 EVIDENCE",
    "conclusions": "ENGINEERING CONCLUSIONS",
}
PROJECT = "ENGR 6010  /  MIDDLE TENNESSEE STATE UNIVERSITY"
CLEAN_KEYS = {"space", "right", "left", "r", "p", "f", "h", "q", "escape"}
ANIMATION_KEY = {
    "q1-sensors": ("a", "s", "d"),
    "q1-rssm": ("a", "s", "d"),
    "q1-symlog": ("aa", "sss", "d", "dd"),
    "q1-imagination": ("a", "s", "d"),
    "q1-forecast": ("a", "s", "d", "w"),
    "q1-navigation": ("a", "s", "d"),
    "q2-grounding": ("c", "m", "cm", "b", "bc", "bm", "bcm", "l"),
    "q2-results": ("b",),
    "q2-navigation": ("t", "tt", "ttt"),
    "physical": ("s", "d", "m", "n", "o", "v", "e"),
}


class Deck:
    def __init__(self, offline=False, physical=None, fullscreen=False):
        self.index = 0
        self.section_positions = {
            section: next(i for i, scene in enumerate(SCENES) if scene.section == section)
            for section, _ in SECTIONS.values()
        }
        self.states = [SceneState(offline=offline, physical=physical) for _ in SCENES]
        self.elapsed = 0.0
        self.flash = 1.0
        self.paused = False
        self.help = False
        self.running = True
        self.fullscreen = fullscreen

    @property
    def scene(self):
        return SCENES[self.index]

    @property
    def state(self):
        return self.states[self.index]

    def leave(self):
        if self.scene.on_leave:
            self.scene.on_leave(self.state)

    def restart(self):
        self.elapsed = 0
        self.state.revision += 1
        self.paused = False

    def switch(self, index, stage=0):
        if index != self.index:
            self.leave()
            self.index = index
            self.flash = 0
        self.state.stage = stage
        self.restart()

    def step(self, direction):
        stage = self.state.stage + direction
        if 0 <= stage < self.scene.stages:
            self.switch(self.index, stage)
        elif 0 <= self.index + direction < len(SCENES):
            index = self.index + direction
            self.switch(index, 0 if direction > 0 else SCENES[index].stages - 1)

    def tick(self, seconds):
        if not self.paused and not self.help:
            self.elapsed += seconds
        self.flash = min(1.0, self.flash + seconds / 0.20)

    def key(self, name):
        if name in ("space", "right", "left"):
            self.step(-1 if name == "left" else 1)
        elif name == "r":
            self.restart()
        elif name == "p":
            self.paused = not self.paused
        elif name == "h":
            self.help = not self.help
        elif name == "f":
            self.fullscreen = not self.fullscreen
        elif name in ("escape", "q"):
            self.running = False
        elif name in SECTIONS:
            self.switch(self.section_positions[SECTIONS[name][0]])
            self.help = False
        elif name in self.scene.controls:
            revision = self.state.revision
            self.scene.controls[name][1](self.state)
            if self.state.revision != revision:
                self.restart()

    def draw(self):
        c = Canvas()
        scene = self.scene
        accent = "teal" if scene.section == "q2" else "blue"
        c.rect((0, 0, WIDTH, 8), accent)
        c.text(96, 41, SECTION_TEXT[scene.section], 19, accent, True)
        c.text(1824, 40, PROJECT, 17, "muted", anchor="rt")
        size = next(size for size in range(62, 33, -1) if font(size, True).getlength(scene.title) <= 1728)
        c.text(95, 89, scene.title, size, "ink", True)
        subtitle = scene.subtitle.removeprefix("QUESTION 2 · ")
        c.text(97, 174, subtitle, 27, "muted", max_width=1700)
        c.line((96, 234), (1824, 234), "rule", 2)
        scene.draw(c, self.state, self.elapsed)
        self.footer(c, accent)
        if self.help:
            self.draw_help(c)
        return c

    def footer(self, c, accent):
        c.line((96, 976), (1824, 976), "rule", 2)
        x = 96
        if self.scene.controls:
            for key, (caption, _) in self.scene.controls.items():
                c.text(x, 1005, key.upper(), 19, accent, True)
                c.text(x + 26, 1005, caption, 19, "muted")
                x += 48 + round(font(19).getlength(caption))
        else:
            last = self.index == len(SCENES) - 1
            c.text(x, 1005, "Q / ESC" if last else "SPACE / →", 19, accent, True)
            c.text(x + 121, 1005, "Exit" if last else "Next", 19, "muted")
        stage = f"   ·   BUILD {self.state.stage+1}/{self.scene.stages}" if self.scene.stages > 1 else ""
        mode = "PAUSED   ·   " if self.paused else ""
        c.text(1824, 1005, f"{mode}{self.index+1:02d} / {len(SCENES):02d}{stage}   ·   H KEYS",
               19, "muted", True, anchor="rt")
        c.line((96, 1056), (1824, 1056), "rule", 3)
        c.line((96, 1056), (96 + (self.index+1)/len(SCENES)*1728, 1056), accent, 3)

    def draw_help(self, c):
        dim = Image.new("RGB", c.surface.size, color("dark"))
        c.surface.paste(Image.blend(c.surface, dim, .58))
        c.panel((267, 184, 1653, 925))
        c.text_boxes.clear()
        c.text(318, 230, "Presentation controls", 48, bold=True)
        c.text(318, 314, "Navigation", 27, "blue", True)
        items = (
            ("Space / →", "Next scene or build"), ("←", "Previous scene or build"),
            ("R", "Replay current animation"), ("P", "Pause or resume"),
            ("F", "Toggle fullscreen"), ("H", "Close this menu"), ("Q / Esc", "Exit"),
        )
        for i, (key, meaning) in enumerate(items):
            y = 381 + i * 62
            c.text(318, y, key, 27, "navy", True)
            c.text(503, y, meaning, 26, "muted")
        c.line((970, 317), (970, 853), "rule", 2)
        c.text(1024, 314, "Jump to a section", 27, "teal", True)
        for i, (key, (_, label)) in enumerate(SECTIONS.items()):
            y = 381 + i * 63
            c.text(1024, y, key, 27, "teal", True)
            c.text(1080, y, label, 26, "ink")
        if self.scene.controls:
            keys = "  ·  ".join(key.upper() for key in self.scene.controls)
            c.text(1024, 749, f"Current controls   {keys}", 24, "muted")
            c.text(1024, 800, "See the scene footer for each action.", 22, "muted")


def layout_bounds(canvas):
    return [
        (label, box) for label, box in canvas.text_boxes
        if box[0] < 0 or box[1] < 0 or box[2] > WIDTH or box[3] > HEIGHT
    ]


def display_image(canvas, size):
    left, top, width, height = letterbox(*size)
    out = Image.new("RGB", size, color("dark"))
    out.paste(canvas.surface.resize((width, height), Image.Resampling.LANCZOS), (left, top))
    return out


def export_scenes(folder, size, scene_id=None, variants=True, physical=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, scene in enumerate(SCENES):
        if scene_id and scene.id != scene_id:
            continue
        moment = 12.0 if scene.id.endswith("navigation") else 6.0 if scene.id == "q1-imagination" else 2.5
        targets = [(f"build-{stage+1:02d}", stage, moment, None)
                   for stage in range(scene.stages)]
        if variants:
            if scene.id.endswith(("navigation", "imagination")):
                targets.append(("initial", 0, 0.0, None))
            targets.extend((f"key-{key}", scene.stages-1, 4.5, key)
                           for key in ANIMATION_KEY.get(scene.id, ()))
        for tag, stage, moment, key in targets:
            deck = Deck(offline=True, physical=physical)
            deck.switch(i, stage)
            if key:
                for item in key:
                    deck.key(item)
                deck.draw()
            deck.elapsed = moment
            frame = deck.draw()
            if clipped := layout_bounds(frame):
                raise ValueError(f"{scene.id} {tag} has clipped text: {clipped}")
            path = folder / f"{i+1:02d}-{scene.id}-{tag}.png"
            display_image(frame, size).save(path, compress_level=4)
            paths.append(path)
    return paths


def run_window(deck, size, scripted_keys=None):
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    def change_mode():
        flags = pygame.FULLSCREEN if deck.fullscreen else pygame.RESIZABLE
        resolution = pygame.display.get_desktop_sizes()[0] if deck.fullscreen else window_size
        return pygame.display.set_mode(resolution, flags)

    pygame.display.init()
    window_size = size
    try:
        screen = change_mode()
        pygame.display.set_caption("ENGR 6010 · Autonomous Intelligent Inspection")
        timer = pygame.time.Clock()
        if scripted_keys is not None:
            for key in scripted_keys:
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.key.key_code(key)))
        while deck.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    deck.running = False
                elif event.type == pygame.KEYDOWN:
                    was = deck.fullscreen
                    deck.key(pygame.key.name(event.key))
                    if deck.fullscreen != was:
                        if not was:
                            window_size = screen.get_size()
                        screen = change_mode()
            frame = deck.draw().surface
            if deck.flash < 1:
                fade = Image.new("RGB", frame.size, color("paper"))
                frame = Image.blend(fade, frame, .82 + .18 * deck.flash)
            native = pygame.image.frombytes(frame.tobytes(), frame.size, "RGB")
            x, y, w, h = letterbox(*screen.get_size())
            screen.fill(color("dark"))
            screen.blit(pygame.transform.smoothscale(native, (w, h)), (x, y))
            pygame.display.flip()
            deck.tick(min(timer.tick(30) / 1000, .14))
    finally:
        deck.leave()
        pygame.quit()


def parse_size(text):
    try:
        width, height = map(int, text.lower().split("x"))
        if not (320 <= width <= 7680 and 180 <= height <= 4320):
            raise ValueError
        return width, height
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use a window size such as 1366x768") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fullscreen", action="store_true")
    mode.add_argument("--windowed", action="store_true", help="Open a resizable window (default)")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--section", choices=[item[0] for item in SECTIONS.values()])
    start.add_argument("--scene", choices=[scene.id for scene in SCENES])
    parser.add_argument("--offline", action="store_true", help="Use archival evidence and disable local model workers")
    parser.add_argument("--size", type=parse_size, default=(1366, 768), help="Window or export size")
    parser.add_argument("--export", type=Path, help="Render headless PNG screenshots")
    parser.add_argument("--export-figures", type=Path, help="Export 1920x1080 diagrams and charts")
    parser.add_argument("--smoke-test", action="store_true", help="Exercise headless controls and evidence")
    parser.add_argument("--physical-dir", type=Path, help="Local go2_lab.sh analysis or bundled capture root")
    parser.add_argument("--physical-video", type=Path, help="Optional approved local clip for a valid capture")
    args = parser.parse_args()
    if args.smoke_test:
        return subprocess.call(
            [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "presentation/tests"), "-v"], cwd=ROOT
        )
    physical = load_physical(args.physical_dir, args.physical_video)
    if args.export:
        paths = export_scenes(args.export, args.size, args.scene, physical=physical)
        print(f"Exported {len(paths)} screenshots to {args.export}")
        return 0
    if args.export_figures:
        names = ("task", "q1-rssm", "q1-symlog", "q1-imagination", "q1-forecast", "q2-architecture", "q2-results")
        for name in names:
            export_scenes(args.export_figures, (WIDTH, HEIGHT), name, variants=False, physical=physical)
        print(f"Exported diagrams and figures to {args.export_figures}")
        return 0
    deck = Deck(args.offline, physical, fullscreen=args.fullscreen)
    if args.scene:
        deck.switch(next(i for i, scene in enumerate(SCENES) if scene.id == args.scene))
    if args.section:
        deck.switch(deck.section_positions[args.section])
    run_window(deck, args.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
