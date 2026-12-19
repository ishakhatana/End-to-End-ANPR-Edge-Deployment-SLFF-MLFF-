"""Synthetic Indian plates for OCR pre-training.

Motivation (EDA, Task 1): only ~1.8k real transcribed training crops, a
heavy single-line bias (~70%), and a long tail of rare letters (Q, X, Z, V).
A CTC recogniser trained only on that data sits on the "predict the prior"
plateau for many epochs on CPU. Rendering grammar-valid plates fixes all
three: unlimited alignment signal, a chosen 1-line / 2-line ratio, and a
uniform character distribution.

Rendering is deliberately simple - the realism comes from the same
:class:`~anpr.train.augment.OcrAugment` used on real crops, applied on top.
Fonts are the DejaVu faces bundled with matplotlib, so the generator is
identical inside the Docker image and on any machine.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from cv2 import INTER_AREA, resize
from PIL import Image, ImageDraw, ImageFont

from anpr.data.plate_text import STATE_CODES

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONTS = ("DejaVuSans-Bold.ttf", "DejaVuSansMono-Bold.ttf", "DejaVuSans.ttf")
SERIES_LETTERS = [c for c in string.ascii_uppercase if c not in "IO"]  # I/O avoided on real series
# (background, text) colour schemes: private, commercial, EV, rental, old/dirty
SCHEMES = [
    ((235, 235, 235), (20, 20, 20)),
    ((30, 200, 245), (15, 15, 15)),  # BGR yellow
    ((60, 140, 40), (240, 240, 240)),  # BGR green
    ((15, 15, 15), (40, 210, 245)),
    ((190, 200, 205), (40, 40, 40)),
]
SCHEME_P = [0.45, 0.3, 0.08, 0.07, 0.10]
CONTEXT = 0.15  # same context margin as the real crop cache


def random_plate_text(rng: np.random.Generator) -> tuple[str, int]:
    """Return a grammar-valid registration and the index where a 2-line plate breaks."""
    if rng.random() < 0.05:  # BH series: YY BH NNNN XX
        text = f"{rng.integers(21, 27):02d}BH{rng.integers(0, 10000):04d}" + "".join(
            rng.choice(SERIES_LETTERS, size=int(rng.integers(1, 3)))
        )
        return text, 4
    state = str(rng.choice(list(STATE_CODES)))
    rto = f"{rng.integers(1, 100):02d}" if rng.random() < 0.85 else str(rng.integers(1, 10))
    series = "".join(rng.choice(SERIES_LETTERS, size=int(rng.choice([0, 1, 2, 2, 2, 3]))))
    number = f"{rng.integers(1, 10000):04d}"
    head = state + rto
    # Most two-line plates break after the RTO code; some after the series.
    split = len(head) if rng.random() < 0.75 or not series else len(head) + len(series)
    return head + series + number, split


@dataclass
class SynthPlates:
    """Deterministic (per index) generator of ``(BGR crop with context, text, layout)``."""

    seed: int = 0
    two_line_ratio: float = 0.5
    height: int = 96

    def __post_init__(self) -> None:
        self._fonts = [str(FONT_DIR / f) for f in FONTS if (FONT_DIR / f).is_file()]
        if not self._fonts:
            raise FileNotFoundError(f"no DejaVu fonts under {FONT_DIR}")

    def __call__(self, index: int) -> tuple[np.ndarray, str, str]:
        """Render sample ``index`` (same index -> same plate)."""
        rng = np.random.default_rng([self.seed, index])
        text, split = random_plate_text(rng)
        two_line = rng.random() < self.two_line_ratio
        bg, fg = SCHEMES[int(rng.choice(len(SCHEMES), p=SCHEME_P))]
        font_path = self._fonts[int(rng.integers(len(self._fonts)))]
        lines = [text[:split], text[split:]] if two_line else [text]
        plate = self._render(lines, bg, fg, font_path, rng)
        return self._with_context(plate, rng), text, "two_line" if two_line else "single_line"

    def _render(
        self, lines: list[str], bg: tuple, fg: tuple, font_path: str, rng: np.random.Generator
    ) -> np.ndarray:
        line_h = 64
        font = ImageFont.truetype(font_path, size=line_h)
        widths = [font.getbbox(s)[2] - font.getbbox(s)[0] for s in lines]
        pad_x, pad_y, gap = int(rng.integers(10, 30)), int(rng.integers(8, 20)), int(rng.integers(4, 16))
        w = max(widths) + 2 * pad_x
        h = len(lines) * line_h + (len(lines) - 1) * gap + 2 * pad_y + 10
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)
        y = pad_y
        for s, lw in zip(lines, widths, strict=True):
            draw.text(((w - lw) // 2, y - font.getbbox(s)[1] // 2), s, font=font, fill=fg)
            y += line_h + gap
        draw.rectangle([2, 2, w - 3, h - 3], outline=fg, width=int(rng.integers(1, 4)))
        arr = np.asarray(img)
        # Real Indian fonts are condensed: squeeze horizontally by 0.65-0.95.
        squeeze = rng.uniform(0.65, 0.95)
        return resize(arr, (max(8, int(arr.shape[1] * squeeze)), arr.shape[0]), interpolation=INTER_AREA)

    def _with_context(self, plate: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        ph, pw = plate.shape[:2]
        mh, mw = int(ph * CONTEXT), int(pw * CONTEXT)
        canvas = rng.integers(0, 256, size=(ph + 2 * mh, pw + 2 * mw, 3)).astype(np.uint8)
        canvas[:] = (canvas.astype(np.float32) * 0.3 + rng.integers(0, 180) * 0.7).astype(np.uint8)
        canvas[mh : mh + ph, mw : mw + pw] = plate
        scale = self.height / canvas.shape[0]
        return resize(canvas, (max(8, int(canvas.shape[1] * scale)), self.height), interpolation=INTER_AREA)
