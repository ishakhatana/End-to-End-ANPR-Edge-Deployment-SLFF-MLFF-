"""Parser for UVH-26 (IISc AIM, Bengaluru Safe-City CCTV), COCO JSON.

We use the majority-voting consensus labels (``UVH-26-MV-*.json``). Only the
images that were actually downloaded (a reproducible subset, see
``anpr.data.download``) are returned, so the EDA works on any subset size.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from anpr.data.schema import BBox, ImageRecord, VehicleAnnotation
from anpr.data.taxonomy import to_canonical

SOURCE = "uvh26"


def parse_coco_split(
    json_path: Path, images_root: Path, split: str, require_file: bool = True
) -> list[ImageRecord]:
    """Parse one COCO JSON file into records for ``split``."""
    coco = json.loads(json_path.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    anns: dict[int, list[VehicleAnnotation]] = defaultdict(list)
    for a in coco.get("annotations", []):
        name = cats.get(a["category_id"], str(a["category_id"]))
        anns[a["image_id"]].append(
            VehicleAnnotation(
                bbox=BBox.from_xywh(*a["bbox"]),
                category=to_canonical(name),
                source_category=name,
            )
        )
    records: list[ImageRecord] = []
    for img in coco.get("images", []):
        path = images_root / img["file_name"]
        if require_file and not path.is_file():
            continue
        records.append(
            ImageRecord(
                source=SOURCE,
                image_id=f"{split}/{img['file_name']}",
                path=path,
                width=int(img.get("width", 0)),
                height=int(img.get("height", 0)),
                split=split,
                vehicles=anns.get(img["id"], []),
            )
        )
    return records


def parse(root: Path) -> list[ImageRecord]:
    """Parse every ``UVH-26-*`` split found under ``root``."""
    records: list[ImageRecord] = []
    for split, folder in (("train", "UVH-26-Train"), ("val", "UVH-26-Val")):
        split_dir = root / folder
        json_files = sorted(split_dir.glob("UVH-26-MV-*.json"))
        if not json_files:
            continue
        records.extend(parse_coco_split(json_files[0], split_dir / "images", split))
    return records
