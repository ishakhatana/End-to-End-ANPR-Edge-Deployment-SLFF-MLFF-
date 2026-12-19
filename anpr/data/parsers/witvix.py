"""Parser for the Witvix *Indian Truck License Plates (LPD+LPR) sample*.

Layout on disk (after download)::

    images/img_0001.jpg
    plates.csv     image, plate_index, crop, x_min, y_min, x_max, y_max,
                   plate_text, state_code, layout
    metadata.csv   image, width, height, n_plates, state_codes, light

``plate_text`` is written top line first for two-line plates, with no
separator, and ``layout`` is given explicitly - which makes this source the
calibration set for the aspect-ratio layout heuristic.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from anpr.data.parsers.common import find_image, image_size, make_plate
from anpr.data.schema import BBox, ImageRecord, PlateAnnotation

SOURCE = "witvix_trucks"


def _stem(name: str) -> str:
    return Path(name).stem


def _find_root(root: Path) -> Path:
    """Locate the folder holding plates.csv (the zip may add a wrapper dir)."""
    if (root / "plates.csv").is_file():
        return root
    for cand in sorted(root.rglob("plates.csv")):
        return cand.parent
    raise FileNotFoundError(f"plates.csv not found under {root}")


def parse(root: Path) -> list[ImageRecord]:
    """Parse the dataset rooted at ``root`` into :class:`ImageRecord` objects."""
    root = _find_root(root)
    meta: dict[str, dict[str, str]] = {}
    meta_csv = root / "metadata.csv"
    if meta_csv.is_file():
        with meta_csv.open(newline="", encoding="utf-8") as fh:
            meta = {_stem(row["image"]): row for row in csv.DictReader(fh)}

    plates: dict[str, list[PlateAnnotation]] = defaultdict(list)
    with (root / "plates.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            box = BBox(
                float(row["x_min"]),
                float(row["y_min"]),
                float(row["x_max"]),
                float(row["y_max"]),
            )
            plates[_stem(row["image"])].append(
                make_plate(box, row.get("plate_text"), layout_label=row.get("layout"))
            )

    records: list[ImageRecord] = []
    images_dir = root / "images"
    stems = sorted(set(meta) | set(plates))
    for stem in stems:
        path = find_image(images_dir, stem) or images_dir / f"{stem}.jpg"
        m = meta.get(stem, {})
        if m.get("width") and m.get("height"):
            width, height = int(float(m["width"])), int(float(m["height"]))
        else:
            width, height = image_size(path)
        attrs = {"light": m["light"]} if m.get("light") else {}
        records.append(
            ImageRecord(
                source=SOURCE,
                image_id=stem,
                path=path,
                width=width,
                height=height,
                plates=plates.get(stem, []),
                attributes=attrs,
            )
        )
    return records
