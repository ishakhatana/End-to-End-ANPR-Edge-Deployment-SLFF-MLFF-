"""Unified, source-agnostic annotation schema.

Every dataset parser converts its native format (CSV, Pascal VOC, COCO) into
these dataclasses, so the EDA, training and evaluation code never needs to know
where a sample came from. Coordinates are always absolute pixels in the
original image, ``(x_min, y_min, x_max, y_max)``, with ``x_max``/``y_max``
exclusive-style (width = ``x_max - x_min``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class PlateLayout(str, Enum):
    """Physical text layout of a licence plate."""

    SINGLE_LINE = "single_line"
    TWO_LINE = "two_line"
    UNKNOWN = "unknown"


class LayoutSource(str, Enum):
    """Where a plate's layout label came from (provenance matters for EDA)."""

    ANNOTATION = "annotation"  # given explicitly by the dataset
    AUDIT = "audit"  # set by a manual audit (data_audits/layout_audit.csv)
    TEXT = "text"  # derived from a line separator in the transcription
    ASPECT_RATIO = "aspect_ratio"  # inferred from the box geometry
    NONE = "none"


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in absolute pixel coordinates."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        """Box width in pixels (may be <= 0 for degenerate annotations)."""
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        """Box height in pixels (may be <= 0 for degenerate annotations)."""
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        """Box area in square pixels; 0 for degenerate boxes."""
        return max(self.width, 0.0) * max(self.height, 0.0)

    @property
    def aspect_ratio(self) -> float:
        """Width / height; ``nan`` when the height is not positive."""
        return self.width / self.height if self.height > 0 else float("nan")

    @property
    def center(self) -> tuple[float, float]:
        """Box centre ``(cx, cy)`` in pixels."""
        return (self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0

    def is_degenerate(self, min_size: float = 1.0) -> bool:
        """Return True if either side is smaller than ``min_size`` pixels."""
        return self.width < min_size or self.height < min_size

    def is_inside(self, width: int, height: int, tol: float = 1.0) -> bool:
        """Return True if the box lies within an image of ``width`` x ``height``."""
        return (
            self.x_min >= -tol
            and self.y_min >= -tol
            and self.x_max <= width + tol
            and self.y_max <= height + tol
        )

    def iou(self, other: BBox) -> float:
        """Intersection-over-union with another box."""
        ix = max(0.0, min(self.x_max, other.x_max) - max(self.x_min, other.x_min))
        iy = max(0.0, min(self.y_max, other.y_max) - max(self.y_min, other.y_min))
        inter = ix * iy
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        """Return True if ``(x, y)`` lies inside the box."""
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float) -> BBox:
        """Build from COCO-style ``(x, y, width, height)``."""
        return cls(x, y, x + w, y + h)

    @classmethod
    def from_yolo(cls, cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> BBox:
        """Build from normalised YOLO ``(cx, cy, w, h)``."""
        return cls(
            (cx - w / 2) * img_w,
            (cy - h / 2) * img_h,
            (cx + w / 2) * img_w,
            (cy + h / 2) * img_h,
        )


@dataclass
class PlateAnnotation:
    """One licence plate: box, transcription and layout."""

    bbox: BBox
    text: str | None  # normalised (A-Z0-9 only); None if not transcribed
    raw_text: str | None = None  # exactly as found in the source annotation
    layout: PlateLayout = PlateLayout.UNKNOWN
    layout_source: LayoutSource = LayoutSource.NONE
    lines: tuple[str, ...] = ()  # per-line text when the source provides it


@dataclass
class VehicleAnnotation:
    """One vehicle box with its (source-specific) class name."""

    bbox: BBox
    category: str  # canonical class, see ``taxonomy.CANONICAL_VEHICLE_CLASSES``
    source_category: str  # class name exactly as in the source dataset


@dataclass
class ImageRecord:
    """One image and everything annotated on it."""

    source: str  # dataset key, e.g. "witvix_trucks"
    image_id: str  # unique within the source
    path: Path
    width: int
    height: int
    split: str = "unassigned"
    plates: list[PlateAnnotation] = field(default_factory=list)
    vehicles: list[VehicleAnnotation] = field(default_factory=list)
    attributes: dict[str, str] = field(default_factory=dict)  # e.g. light=night

    @property
    def uid(self) -> str:
        """Globally unique id across all sources."""
        return f"{self.source}/{self.image_id}"
