r"""Single-line vs two-line plate layout resolution.

Layout labels arrive with different reliability depending on the source, so we
resolve them in priority order and record the provenance:

1. An explicit layout field in the annotation (most reliable).
2. A line separator in the transcription (``"KA01\\nAB1234"``).
3. The plate box aspect ratio (fallback, calibrated on sources that have (1)).

Indian plate geometry motivates the aspect-ratio rule: a single-line car plate
is ~500x120 mm (AR ~4.2), two-line car/2W/3W/truck plates are ~340x200 mm or
~285x200 mm (AR ~1.4-1.7). Perspective, crop margins and loose boxes blur the
boundary, so the threshold is calibrated on labelled data in the EDA (see
``docs/task1_data_analysis.md``) rather than assumed.
"""

from __future__ import annotations

import math

from anpr.data.schema import BBox, LayoutSource, PlateLayout

# Decision boundary on width/height, calibrated by the EDA on the 589 plates with an
# annotated layout (balanced accuracy plateau = 2.40; see docs/task1_data_analysis.md).
DEFAULT_AR_THRESHOLD = 2.4


def layout_from_label(label: str | None) -> PlateLayout:
    """Map a dataset's layout string to :class:`PlateLayout`."""
    if not label:
        return PlateLayout.UNKNOWN
    key = label.strip().lower().replace("-", "_").replace(" ", "_")
    if key in {"single_line", "single", "one_line", "1", "1_line"}:
        return PlateLayout.SINGLE_LINE
    if key in {"two_line", "double", "double_line", "2", "2_line", "multi_line"}:
        return PlateLayout.TWO_LINE
    return PlateLayout.UNKNOWN


def layout_from_aspect_ratio(bbox: BBox, threshold: float = DEFAULT_AR_THRESHOLD) -> PlateLayout:
    """Infer layout from box geometry (wide => single line)."""
    ar = bbox.aspect_ratio
    if math.isnan(ar):
        return PlateLayout.UNKNOWN
    return PlateLayout.SINGLE_LINE if ar >= threshold else PlateLayout.TWO_LINE


def resolve_layout(
    bbox: BBox,
    label: str | None = None,
    lines: tuple[str, ...] = (),
    ar_threshold: float = DEFAULT_AR_THRESHOLD,
) -> tuple[PlateLayout, LayoutSource]:
    """Resolve a plate's layout and report which evidence was used."""
    explicit = layout_from_label(label)
    if explicit is not PlateLayout.UNKNOWN:
        return explicit, LayoutSource.ANNOTATION
    if len(lines) >= 2:
        return PlateLayout.TWO_LINE, LayoutSource.TEXT
    inferred = layout_from_aspect_ratio(bbox, ar_threshold)
    if inferred is not PlateLayout.UNKNOWN:
        return inferred, LayoutSource.ASPECT_RATIO
    return PlateLayout.UNKNOWN, LayoutSource.NONE
