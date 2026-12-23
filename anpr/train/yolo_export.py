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


def plate_lines_in_crop(rec: ImageRecord, x0: int, y0: int, x1: int, y1: int) -> list[str]:
    """YOLO label lines, in crop coordinates, for the plates whose centre lies in the crop."""
    lines = []
    for p in rec.plates:
        cx, cy = p.bbox.center
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            continue
        b = p.bbox
        line = yolo_line(0, BBox(b.x_min - x0, b.y_min - y0, b.x_max - x0, b.y_max - y0), x1 - x0, y1 - y0)
        if line is not None:
            lines.append(line)
    return lines


def export_vehicle_crops(
    records: list[ImageRecord],
    out_dir: Path,
    vehicle_weights: Path,
    pad: float = 0.05,
    imgsz: int = 640,
    conf: float = 0.25,
    max_per_split: dict[str, int] | None = None,
    keep_negatives: bool = False,
) -> dict[str, int]:
    """Append plate-detector samples cut the way the deployed cascade cuts them.

    Whole highway frames are the wrong input for a plate detector that runs on
    vehicle crops: at ``imgsz`` 512 a 24-px plate in a 1080p frame shrinks to
    about 6 px. So each frame goes through the vehicle detector, each vehicle
    box is padded by ``pad`` (as in :class:`anpr.models.pipeline.AnprPipeline`)
    and cut out, and the plates whose centre lies inside become its labels.
    Crops with no labelled plate are dropped unless ``keep_negatives``: in
    highway footage most of them are distant vehicles whose plates were simply
    not annotated, so as negatives they would teach the model to miss plates.
    Crops are written as JPEG
    (they are new pixels, not links) into ``out_dir/images/<split>``.
    """
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(vehicle_weights))
    counts: dict[str, int] = {}
    for split in ("train", "val"):
        subset = sorted((r for r in records if r.split == split), key=lambda r: stable_hash(r.uid))
        img_dir, lbl_dir = out_dir / "images" / split, out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        cap = (max_per_split or {}).get(split)
        for rec in subset:
            if cap is not None and n >= cap:
                break
            frame = cv2.imread(str(rec.path))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            res = model.predict(frame, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
            for k, (vx0, vy0, vx1, vy1) in enumerate(res.boxes.xyxy.tolist()):
                px, py = (vx1 - vx0) * pad, (vy1 - vy0) * pad
                x0, y0 = int(max(vx0 - px, 0)), int(max(vy0 - py, 0))
                x1, y1 = int(min(vx1 + px, w)), int(min(vy1 + py, h))
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                lines = plate_lines_in_crop(rec, x0, y0, x1, y1)
                if not lines and not keep_negatives:
                    continue
                stem = f"{rec.source}__{rec.image_id.replace('/', '__')}__v{k}"
                cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame[y0:y1, x0:x1])
                (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                n += 1
        counts[split] = n
    logger.info("vehicle-crop export: %s", counts)
    return counts
