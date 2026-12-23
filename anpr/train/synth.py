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

import cv2
import matplotlib
import numpy as np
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


# Plate styles (Task 1 gap: real two-wheeler / auto / hand-painted plates are scarce).
#   car          - HSRP-like printed plate, 1- or 2-line (``two_line_ratio``)
#   two_wheeler  - small stacked plate: tight line gap, narrow, thinner strokes
#   auto         - commercial auto-rickshaw plate: yellow, stacked, bold
#   painted      - characters painted straight onto a truck/auto body: no border,
#                  coloured textured background, irregular size / baseline / spacing
STYLES = ("car", "two_wheeler", "auto", "painted")
STYLE_P_DEFAULT = (1.0, 0.0, 0.0, 0.0)
# BGR (arrays are consumed as OpenCV BGR): body paints for hand-painted plates
BODY_COLOURS = [(20, 120, 230), (30, 190, 240), (40, 40, 200), (150, 90, 30), (60, 140, 40), (230, 230, 230)]


@dataclass
class SynthPlates:
    """Deterministic (per index) generator of ``(BGR crop with context, text, layout)``."""

    seed: int = 0
    two_line_ratio: float = 0.5
    height: int = 96
    style_p: tuple[float, ...] = STYLE_P_DEFAULT  # car, two_wheeler, auto, painted

    def __post_init__(self) -> None:
        self._fonts = [str(FONT_DIR / f) for f in FONTS if (FONT_DIR / f).is_file()]
        if not self._fonts:
            raise FileNotFoundError(f"no DejaVu fonts under {FONT_DIR}")

    def __call__(self, index: int) -> tuple[np.ndarray, str, str]:
        """Render sample ``index`` (same index -> same plate)."""
        rng = np.random.default_rng([self.seed, index])
        text, split = random_plate_text(rng)
        p = np.asarray(self.style_p, dtype=float)
        style = STYLES[int(rng.choice(len(STYLES), p=p / p.sum()))]
        font_path = self._fonts[int(rng.integers(len(self._fonts)))]
        if style == "car":
            two_line = rng.random() < self.two_line_ratio
            bg, fg = SCHEMES[int(rng.choice(len(SCHEMES), p=SCHEME_P))]
            lines = [text[:split], text[split:]] if two_line else [text]
            plate = self._render(lines, bg, fg, font_path, rng)
        else:
            two_line = rng.random() < 0.9  # these vehicle types mostly carry stacked plates
            lines = [text[:split], text[split:]] if two_line else [text]
            plate = self._render_style(style, lines, font_path, rng)
        return self._with_context(plate, rng), text, "two_line" if two_line else "single_line"

    def _render_style(
        self, style: str, lines: list[str], font_path: str, rng: np.random.Generator
    ) -> np.ndarray:
        """Character-by-character rendering with style-specific geometry and jitter."""
        if style == "two_wheeler":
            bg, fg = SCHEMES[int(rng.choice([0, 1], p=[0.8, 0.2]))]
            size, gap, jitter, border, stroke = (
                int(rng.integers(44, 56)),
                int(rng.integers(0, 6)),
                0.02,
                True,
                0,
            )
        elif style == "auto":
            bg, fg = SCHEMES[1] if rng.random() < 0.8 else SCHEMES[2]
            size, gap, jitter, border, stroke = (
                int(rng.integers(56, 70)),
                int(rng.integers(4, 12)),
                0.03,
                rng.random() < 0.6,
                1,
            )
        else:  # painted
            bg = BODY_COLOURS[int(rng.integers(len(BODY_COLOURS)))]
            fg = (20, 20, 20) if sum(bg) > 300 else (235, 235, 235)
            size, gap, jitter, border, stroke = (
                int(rng.integers(52, 72)),
                int(rng.integers(6, 22)),
                0.09,
                False,
                int(rng.integers(0, 3)),
            )
        font = ImageFont.truetype(font_path, size=size)
        rows = []
        for line in lines:
            glyphs = []
            for ch in line:
                s_ch = max(12, int(size * (1 + rng.uniform(-jitter, jitter) * 1.3)))
                f_ch = font if s_ch == size else ImageFont.truetype(font_path, size=s_ch)
                box = f_ch.getbbox(ch, stroke_width=stroke)
                g = Image.new("RGBA", (int(box[2] - box[0]) + 4, int(size * 1.3)), (0, 0, 0, 0))
                ImageDraw.Draw(g).text(
                    (2 - box[0], int(size * 0.15) - box[1] + rng.uniform(-jitter, jitter) * size),
                    ch,
                    font=f_ch,
                    fill=fg + (255,),
                    stroke_width=stroke,
                    stroke_fill=fg + (255,),
                )
                if jitter > 0.05:
                    g = g.rotate(rng.uniform(-6, 6), resample=Image.Resampling.BICUBIC, expand=False)
                glyphs.append(g)
            spacing = [int(size * rng.uniform(0.02, 0.06 + jitter)) for _ in glyphs]
            width = sum(g.width for g in glyphs) + sum(spacing[:-1])
            row = Image.new("RGBA", (width, int(size * 1.3)), (0, 0, 0, 0))
            x = 0
            for g, sp in zip(glyphs, spacing, strict=True):
                row.alpha_composite(g, (x, 0))
                x += g.width + sp
            rows.append(row)
        pad_x, pad_y = int(rng.integers(8, 24)), int(rng.integers(6, 16))
        w = max(r.width for r in rows) + 2 * pad_x
        h = sum(r.height for r in rows) + gap * (len(rows) - 1) + 2 * pad_y
        canvas = Image.new("RGBA", (w, h), bg + (255,))
        y = pad_y
        for r in rows:
            canvas.alpha_composite(r, ((w - r.width) // 2, y))
            y += r.height + gap
        if border:
            ImageDraw.Draw(canvas).rectangle(
                [2, 2, w - 3, h - 3], outline=fg + (255,), width=int(rng.integers(1, 4))
            )
        arr = np.asarray(canvas.convert("RGB")).astype(np.int16)
        if style == "painted":  # brush texture and paint wear
            arr += rng.normal(0, 10, arr.shape).astype(np.int16)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        squeeze = rng.uniform(0.75, 1.0) if style != "two_wheeler" else rng.uniform(0.65, 0.85)
        return cv2.resize(
            arr, (max(8, int(arr.shape[1] * squeeze)), arr.shape[0]), interpolation=cv2.INTER_AREA
        )

    def _render(
        self, lines: list[str], bg: tuple, fg: tuple, font_path: str, rng: np.random.Generator
    ) -> np.ndarray:
        line_h = 64
        font = ImageFont.truetype(font_path, size=line_h)
        widths = [int(font.getbbox(s)[2] - font.getbbox(s)[0]) for s in lines]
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
        return cv2.resize(
            arr, (max(8, int(arr.shape[1] * squeeze)), arr.shape[0]), interpolation=cv2.INTER_AREA
        )

    def _with_context(self, plate: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        ph, pw = plate.shape[:2]
        mh, mw = int(ph * CONTEXT), int(pw * CONTEXT)
        canvas = rng.integers(0, 256, size=(ph + 2 * mh, pw + 2 * mw, 3)).astype(np.uint8)
        canvas[:] = (canvas.astype(np.float32) * 0.3 + rng.integers(0, 180) * 0.7).astype(np.uint8)
        canvas[mh : mh + ph, mw : mw + pw] = plate
        scale = self.height / canvas.shape[0]
        return cv2.resize(
            canvas, (max(8, int(canvas.shape[1] * scale)), self.height), interpolation=cv2.INTER_AREA
        )
