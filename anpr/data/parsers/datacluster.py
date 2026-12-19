"""Parser for the DataCluster Labs *Indian Number Plates* sample (Pascal VOC).

Each ``annotations/<name>.xml`` holds ``number_plate`` objects whose
transcription is stored in a ``number_plate_text`` attribute. There is no
layout field, so layout comes from line separators in the text (if any) or
from the calibrated aspect-ratio rule.
"""

from __future__ import annotations

import logging
from pathlib import Path

from anpr.data.layout import DEFAULT_AR_THRESHOLD
from anpr.data.parsers.common import find_image, image_size, make_plate
from anpr.data.parsers.voc import parse_voc
from anpr.data.schema import ImageRecord

logger = logging.getLogger(__name__)

SOURCE = "datacluster_plates"
TEXT_KEYS = ("number_plate_text", "plate_text", "text", "license_plate_text")
PLATE_NAMES = {"number_plate", "license_plate", "licence_plate", "plate", "numberplate"}


ANNOTATION_DIRS = ("annotations", "Annotations")
IMAGE_DIRS = ("images", "Images", "JPEGImages")


def _find_dir(root: Path, names: tuple[str, ...]) -> Path:
    """Return the first existing sub-directory of ``root`` among ``names``."""
    for name in names:
        if (root / name).is_dir():
            return root / name
    raise FileNotFoundError(f"none of {names} found under {root}")


def parse(root: Path, ar_threshold: float = DEFAULT_AR_THRESHOLD) -> list[ImageRecord]:
    """Parse all VOC files under ``root/annotations`` (or ``Annotations``)."""
    ann_dir = _find_dir(root, ANNOTATION_DIRS)
    try:
        images_dir = _find_dir(root, IMAGE_DIRS)
    except FileNotFoundError:
        images_dir = root / "images"
    records: list[ImageRecord] = []
    for xml_path in sorted(ann_dir.glob("*.xml")):
        try:
            ann = parse_voc(xml_path)
        except (ValueError, OSError) as exc:  # malformed file -> reported, skipped
            logger.warning("skipping %s: %s", xml_path, exc)
            continue
        path = find_image(images_dir, Path(ann.filename).name) or find_image(images_dir, xml_path.stem)
        path = path or images_dir / ann.filename
        width, height = ann.width, ann.height
        if width <= 0 or height <= 0:
            width, height = image_size(path)
        plates = []
        for obj in ann.objects:
            if obj.name.strip().lower() not in PLATE_NAMES:
                continue
            raw = next((obj.attributes[k] for k in TEXT_KEYS if obj.attributes.get(k)), None)
            plates.append(make_plate(obj.bbox, raw, ar_threshold=ar_threshold))
        records.append(
            ImageRecord(
                source=SOURCE,
                image_id=xml_path.stem,
                path=path,
                width=width,
                height=height,
                plates=plates,
                attributes={"xml_size": f"{ann.width}x{ann.height}"},
            )
        )
    return records
