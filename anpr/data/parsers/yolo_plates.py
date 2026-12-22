"""Parsers for two CC0 plate-*detection* datasets in YOLO format.

Both carry boxes only (no plate text), so they supervise the plate detector
and nothing else. They were added after an out-of-distribution test showed
that the plate detector, trained on near-field photos, misses many plates in
highway video frames (see ``docs/task1_data_analysis.md`` section 8).

* ``kedarsai_plates`` - *Indian License Plates with Labels* (Kaggle, CC0).
  ``images/<name>`` + ``labels/<name>.txt``. Mixed close-ups, two-wheelers
  and plate crops. Images without a label file are skipped (unlabelled).
* ``deepakat002_highway`` - *Indian vehicle number plate YOLO annotation*
  (Kaggle, CC0). ``vid-N/frame-K.jpg`` + ``.txt``: 1920x1080 frames from three
  fixed cameras over a multi-lane highway, the closest public match to an MLFF
  gantry view. The split is fixed by video: ``vid-3`` is the held-out val
  video (:data:`DEEPAKAT_VAL_VIDEOS`) and the other two train, so no camera
  view sits on both sides. A hash split cannot do this here: with only three
  groups it would send two of three videos to val.

YOLO lines are ``cls cx cy w h`` normalised to the image; every class is a plate.
"""

from __future__ import annotations

import logging
from pathlib import Path

from anpr.data.parsers.common import IMAGE_SUFFIXES, image_size, make_plate
from anpr.data.schema import BBox, ImageRecord

logger = logging.getLogger(__name__)

KEDARSAI = "kedarsai_plates"
DEEPAKAT = "deepakat002_highway"
DEEPAKAT_VAL_VIDEOS = frozenset({"vid-3"})


def read_yolo_boxes(label: Path, width: int, height: int) -> list[BBox]:
    """Read a YOLO label file into pixel boxes (malformed lines are skipped)."""
    boxes: list[BBox] = []
    for line in label.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:])
        boxes.append(
            BBox(
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            )
        )
    return boxes


def _record(source: str, image_id: str, img: Path, label: Path, group: str | None) -> ImageRecord | None:
    try:
        width, height = image_size(img)
    except OSError:
        logger.warning("%s: cannot read %s", source, img)
        return None
    plates = [make_plate(b, None) for b in read_yolo_boxes(label, width, height)]
    attributes = {"group": group} if group else {}
    return ImageRecord(source, image_id, img, width, height, plates=plates, attributes=attributes)


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def _find(root: Path, marker: str) -> Path:
    """Locate the folder that contains ``marker`` (archives may add a wrapper dir)."""
    if (root / marker).exists():
        return root
    for cand in sorted(root.rglob(marker)):
        return cand.parent
    raise FileNotFoundError(f"{marker} not found under {root}")


def parse_kedarsai(root: Path) -> list[ImageRecord]:
    """Parse ``kedarsai_plates`` (``images/`` + ``labels/``)."""
    root = _find(root, "labels")
    records = []
    for img in _images(root / "images"):
        label = root / "labels" / f"{img.stem}.txt"
        if not label.is_file():
            continue
        rec = _record(KEDARSAI, img.stem, img, label, None)
        if rec is not None:
            records.append(rec)
    return records


def parse_deepakat(root: Path) -> list[ImageRecord]:
    """Parse ``deepakat002_highway`` (``vid-N/frame-K.{jpg,txt}``), grouped by video."""
    root = _find(root, "classes.txt")
    records = []
    for vid in sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("vid")):
        for img in _images(vid):
            label = img.with_suffix(".txt")
            if not label.is_file():
                continue
            rec = _record(DEEPAKAT, f"{vid.name}/{img.stem}", img, label, vid.name)
            if rec is not None:
                rec.split = "val" if vid.name in DEEPAKAT_VAL_VIDEOS else "train"
                records.append(rec)
    return records
