"""Helpers shared by the dataset parsers."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from anpr.data.layout import DEFAULT_AR_THRESHOLD, resolve_layout
from anpr.data.plate_text import normalize, split_lines
from anpr.data.schema import BBox, PlateAnnotation

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def make_plate(
    bbox: BBox,
    raw_text: str | None,
    layout_label: str | None = None,
    ar_threshold: float = DEFAULT_AR_THRESHOLD,
) -> PlateAnnotation:
    """Build a :class:`PlateAnnotation` with normalised text and resolved layout."""
    lines = split_lines(raw_text)
    layout, layout_source = resolve_layout(bbox, layout_label, lines, ar_threshold)
    text = normalize(raw_text) or None
    return PlateAnnotation(
        bbox=bbox,
        text=text,
        raw_text=raw_text,
        layout=layout,
        layout_source=layout_source,
        lines=lines if len(lines) > 1 else (),
    )


def image_size(path: Path) -> tuple[int, int]:
    """Read ``(width, height)`` from the image header without decoding pixels.

    Returns ``(0, 0)`` if the file is missing or unreadable; the EDA reports
    such images as anomalies instead of crashing the whole run.
    """
    try:
        with Image.open(path) as im:
            return im.size
    except (OSError, ValueError) as exc:
        logger.warning("cannot read image %s: %s", path, exc)
        return 0, 0


def find_image(directory: Path, stem: str) -> Path | None:
    """Locate ``stem`` with any common image suffix inside ``directory``."""
    if (directory / stem).is_file():
        return directory / stem
    for suffix in IMAGE_SUFFIXES:
        for cand in (directory / f"{stem}{suffix}", directory / f"{stem}{suffix.upper()}"):
            if cand.is_file():
                return cand
    return None
