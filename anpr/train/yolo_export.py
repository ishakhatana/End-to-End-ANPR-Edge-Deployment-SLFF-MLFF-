"""Export unified records to Ultralytics-YOLO dataset folders.

Two detection datasets are produced from the same records and splits used
by the EDA (so leakage grouping carries over):

* ``plates``   - 1 class (``plate``) from all plate sources.
* ``vehicles`` - the 8 canonical vehicle classes from UVH-26.

Images are **symlinked**, never copied, and labels are written in YOLO
``cls cx cy w h`` (normalised) format. Boxes are clipped to the image; boxes
that are degenerate after clipping are dropped and counted.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from anpr.data.schema import BBox, ImageRecord
from anpr.data.splits import stable_hash
from anpr.data.taxonomy import CANONICAL_VEHICLE_CLASSES

logger = logging.getLogger(__name__)

PLATE_CLASSES: tuple[str, ...] = ("plate",)


@dataclass(frozen=True)
class ExportStats:
    """Counts reported after an export."""

    images: dict[str, int]
    boxes: dict[str, int]
    dropped_boxes: int


def yolo_line(cls: int, box: BBox, width: int, height: int) -> str | None:
    """One YOLO label line, or ``None`` if the clipped box is degenerate."""
    x0, y0 = max(box.x_min, 0.0), max(box.y_min, 0.0)
    x1, y1 = min(box.x_max, float(width)), min(box.y_max, float(height))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
    return f"{cls} {cx:.6f} {cy:.6f} {(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}"


def _safe_name(rec: ImageRecord) -> str:
    return f"{rec.source}__{rec.image_id.replace('/', '__')}{rec.path.suffix.lower()}"


def export_yolo(
    records: list[ImageRecord],
    out_dir: Path,
    task: str,
    max_images: dict[str, int] | None = None,
) -> ExportStats:
    """Write a YOLO dataset for ``task`` (``plates`` or ``vehicles``) into ``out_dir``.

    ``max_images`` caps images per split (stable-hash order, so a smaller cap is
    a subset of a larger one) - used to scope CPU training runs.
    """
    if task == "plates":
        names, pick = PLATE_CLASSES, [r for r in records if r.plates]
    elif task == "vehicles":
        names, pick = CANONICAL_VEHICLE_CLASSES, [r for r in records if r.vehicles]
    else:
        raise ValueError(f"unknown task {task}")
    cls_id = {n: i for i, n in enumerate(names)}
    images: dict[str, int] = {}
    boxes: dict[str, int] = {}
    dropped = 0
    for split in ("train", "val"):
        subset = sorted(
            (r for r in pick if r.split == split and r.path.is_file()), key=lambda r: stable_hash(r.uid)
        )
        if max_images and split in max_images:
            subset = subset[: max_images[split]]
        img_dir, lbl_dir = out_dir / "images" / split, out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        n_boxes = 0
        for rec in subset:
            name = _safe_name(rec)
            link = img_dir / name
            if not link.exists():
                os.symlink(rec.path.resolve(), link)
            if task == "plates":
                items = [(0, p.bbox) for p in rec.plates]
            else:
                items = [(cls_id[v.category], v.bbox) for v in rec.vehicles]
            lines = []
            for c, b in items:
                line = yolo_line(c, b, rec.width, rec.height)
                if line is None:
                    dropped += 1
                else:
                    lines.append(line)
            n_boxes += len(lines)
            (lbl_dir / f"{Path(name).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        images[split], boxes[split] = len(subset), n_boxes
    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(names)),
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    stats = ExportStats(images, boxes, dropped)
    logger.info("exported %s: %s", task, stats)
    return stats
