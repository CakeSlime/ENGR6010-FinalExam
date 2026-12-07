"""Drawing primitives and scene contract for the offline presentation."""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from bisect import bisect_right

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageSequence

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 1920, 1080

PALETTE = {
    "paper": "#f3f5f7",
    "ink": "#14283a",
    "muted": "#4a6173",
    "navy": "#183a52",
    "blue": "#21638e",
    "teal": "#13715e",
    "red": "#a03b44",
    "amber": "#9c570e",
    "white": "#ffffff",
    "rule": "#c9d5de",
    "soft": "#e6eef3",
    "dark": "#102634",
}


def color(name):
    return PALETTE.get(name, name)


@lru_cache(maxsize=96)
def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=55)
def still(path):
    with Image.open(path) as image:
        return image.convert("RGB")


@lru_cache(maxsize=8)
def animation(path):
    times = [0.0]
    frames = []
    with Image.open(path) as sequence:
        for frame in ImageSequence.Iterator(sequence):
            frames.append(frame.convert("RGB"))
            times.append(times[-1] + max(frame.info.get("duration", 100), 10) / 1000)
    return frames, times


def fit_media(frame, size, fill):
    resize = ImageOps.fit if fill else ImageOps.contain
    return resize(frame, size, Image.Resampling.LANCZOS)


@lru_cache(maxsize=32)
def fitted_media(path, index, size, fill):
    frame = still(path) if index is None else animation(path)[0][index]
    return fit_media(frame, size, fill)


@dataclass(frozen=True)
class Scene:
    id: str
    title: str
    subtitle: str
    section: str
    draw: object
    stages: int = 1
    controls: dict = field(default_factory=dict)
    on_leave: object = None


@dataclass
class SceneState:
    offline: bool
    stage: int = 0
    values: dict = field(default_factory=dict)
    physical: object = None
    revision: int = 0


class Canvas:
    def __init__(self):
        self.surface = Image.new("RGB", (WIDTH, HEIGHT), color("paper"))
        self.draw = ImageDraw.Draw(self.surface)
        self.text_boxes = []

    def rect(self, box, fill=None, outline=None, width=1, radius=0):
        kwargs = dict(fill=color(fill), outline=color(outline), width=width)
        if radius:
            self.draw.rounded_rectangle(box, radius=radius, **kwargs)
        else:
            self.draw.rectangle(box, **kwargs)

    def panel(self, box, fill="white", outline="rule"):
        self.rect(box, fill, outline, radius=16)

    def line(self, p0, p1, color="ink", width=3):
        self.path((p0, p1), color, width)

    def path(self, points, color="ink", width=3):
        points = list(points)
        if len(points) > 1:
            self.draw.line(points, fill=PALETTE.get(color, color), width=width, joint="curve")

    def circle(self, x, y, r, fill=None, outline=None, width=1):
        self.draw.ellipse((x-r, y-r, x+r, y+r), fill=color(fill), outline=color(outline), width=width)

    def text(self, x, y, value, size=28, color="ink", bold=False, anchor="lt",
             max_width=None, spacing=8):
        face = font(int(size), bold)
        lines = []
        for paragraph in str(value).split("\n"):
            if not max_width or face.getlength(paragraph) <= max_width:
                lines.append(paragraph)
                continue
            line = ""
            for word in paragraph.split():
                candidate = f"{line} {word}" if line else word
                if line and face.getlength(candidate) > max_width:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
        pitch = size + spacing + 3
        boxes = []
        for i, line in enumerate(lines):
            if not line:
                continue
            at = (x, y + i * pitch)
            box = self.draw.textbbox(at, line, font=face, anchor=anchor)
            self.text_boxes.append((line, box))
            self.draw.text(at, line, font=face, fill=PALETTE.get(color, color), anchor=anchor)
            boxes.append(box)
        return boxes

    def pill(self, x, y, label, color="teal", size=18):
        width = round(font(size, True).getlength(label)) + 28
        self.rect((x, y, x + width, y + size + 18), PALETTE.get(color, color), radius=8)
        self.text(x + 14, y + 8, label, size=size, color="white", bold=True)
        return width

    def place(self, frame, box, fill):
        x0, y0, x1, y1 = map(int, box)
        size = (x1 - x0, y1 - y0)
        self.paste_center(fit_media(frame, size, fill), (x0, y0, x1, y1))

    def paste_center(self, fitted, box):
        x0, y0, x1, y1 = map(int, box)
        self.surface.paste(fitted, (x0 + (x1 - x0 - fitted.width)//2, y0 + (y1 - y0 - fitted.height)//2))

    def file_media(self, path, index, box, fill):
        x0, y0, x1, y1 = map(int, box)
        fitted = fitted_media(Path(path), index, (x1 - x0, y1 - y0), fill)
        self.paste_center(fitted, (x0, y0, x1, y1))

    def missing(self, box):
        x0, y0, x1, y1 = box
        self.rect(box, "soft", "rule", radius=8)
        self.text((x0 + x1)/2, (y0 + y1)/2, "Media unavailable", 22, "muted", anchor="mm")

    def image(self, path, box, fill=False):
        try:
            self.file_media(path, None, box, fill)
        except (OSError, TypeError, ValueError):
            self.missing(box)

    def gif(self, path, box, t, loop=False, fill=False):
        try:
            frames, times = animation(Path(path))
            moment = max(0.0, t)
            if loop:
                moment %= times[-1]
            index = min(bisect_right(times, moment) - 1, len(frames) - 1)
            self.file_media(path, index, box, fill)
        except (OSError, TypeError, ValueError, IndexError):
            self.missing(box)


def letterbox(width, height):
    """Keep the 16:9 canvas undistorted at every supported window size."""
    scale = min(width / WIDTH, height / HEIGHT)
    w, h = round(WIDTH * scale), round(HEIGHT * scale)
    return ((width - w) // 2, (height - h) // 2, w, h)
