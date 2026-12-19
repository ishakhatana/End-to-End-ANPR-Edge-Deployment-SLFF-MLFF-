"""Synthetic mini-datasets in each source's native format.

Tests never need network access or the real data: these fixtures reproduce
the on-disk layout of every source (CSV, Pascal VOC, COCO) with a handful of
generated images, including deliberate anomalies.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


def _write_image(path: Path, w: int, h: int, seed: int, dark: bool = False) -> None:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 60 if dark else 255, size=(h, w, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def make_witvix(root: Path) -> Path:
    """Witvix layout: images/, plates.csv, metadata.csv (inside a wrapper dir)."""
    base = root / "wrapper"
    rows = [
        ("img_0001", 0, 100, 100, 160, 140, "KA01AB1234", "KA", "two_line"),
        ("img_0001", 1, 300, 200, 500, 240, "MH12DE1433", "MH", "single_line"),
        ("img_0002", 0, 50, 60, 62, 70, "RJ14GB9999", "RJ", "two_line"),  # tiny
        ("img_0003", 0, 10, 10, 90, 60, "XX99ZZ0000", "XX", "two_line"),  # bad state
        ("img_0004", 0, 600, 400, 680, 450, "22BH1234AA", "", "two_line"),  # BH series
    ]
    base.mkdir(parents=True, exist_ok=True)
    with (base / "plates.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "image",
                "plate_index",
                "crop",
                "x_min",
                "y_min",
                "x_max",
                "y_max",
                "plate_text",
                "state_code",
                "layout",
            ]
        )
        for r in rows:
            w.writerow([f"{r[0]}.jpg", r[1], f"plates/{r[0]}_{r[1]}.jpg", *r[2:6], r[6], r[7], r[8]])
    with (base / "metadata.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "width", "height", "n_plates", "state_codes", "light"])
        for i, light in enumerate(["day", "night", "day", "night"], 1):
            w.writerow([f"img_{i:04d}.jpg", 640, 480, 1, "", light])
    for i in range(1, 5):
        _write_image(base / "images" / f"img_{i:04d}.jpg", 640, 480, seed=i, dark=i % 2 == 0)
    return root


VOC_TEMPLATE = """<annotation><filename>{fn}</filename><size><width>{w}</width><height>{h}</height></size>
{objects}</annotation>"""
VOC_OBJ_CVAT = """<object><name>number_plate</name><bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin>
<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox><attributes><attribute><name>number_plate_text</name>
<value>{text}</value></attribute></attributes></object>"""
VOC_OBJ_FLAT = """<object><name>number_plate</name><number_plate_text>{text}</number_plate_text>
<bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>"""


def make_datacluster(root: Path) -> Path:
    """DataCluster layout: images/*.jpg + annotations/*.xml."""
    specs = [
        ("image_0001", 800, 600, VOC_OBJ_CVAT, dict(x0=100, y0=100, x1=300, y1=150, text="DL 3C AF 0001")),
        ("image_0002", 800, 600, VOC_OBJ_FLAT, dict(x0=200, y0=200, x1=280, y1=250, text="TN09\nBX4321")),
        (
            "image_0003",
            800,
            600,
            VOC_OBJ_FLAT,
            dict(x0=200, y0=200, x1=900, y1=250, text="12345"),
        ),  # outside + bad grammar
    ]
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    for i, (stem, w, h, tmpl, kw) in enumerate(specs):
        xml = VOC_TEMPLATE.format(fn=f"{stem}.jpg", w=w, h=h, objects=tmpl.format(**kw))
        (root / "annotations" / f"{stem}.xml").write_text(xml)
        _write_image(root / "images" / f"{stem}.jpg", w, h, seed=100 + i)
    # Exact duplicate of image_0001 -> near-duplicate detection must fire.
    (root / "images" / "image_0004.jpg").write_bytes((root / "images" / "image_0001.jpg").read_bytes())
    xml = VOC_TEMPLATE.format(
        fn="image_0004.jpg",
        w=800,
        h=600,
        objects=VOC_OBJ_FLAT.format(x0=1, y0=1, x1=50, y1=20, text="KA05MN1111"),
    )
    (root / "annotations" / "image_0004.xml").write_text(xml)
    return root


def make_uvh26(root: Path) -> Path:
    """UVH-26 layout: UVH-26-Val/UVH-26-MV-Val.json + images/<sub>/<n>.png."""
    split = root / "UVH-26-Val"
    cats = [
        {"id": i, "name": n} for i, n in enumerate(["2-Wheeler", "3-Wheeler", "Hatchback", "Truck", "Bus"], 1)
    ]
    images, anns = [], []
    aid = 1
    for i in range(1, 4):
        fn = f"000/{i}.png"
        images.append({"id": i, "file_name": fn, "width": 320, "height": 240})
        _write_image(split / "images" / fn, 320, 240, seed=200 + i)
        for k in range(i + 1):
            anns.append(
                {
                    "id": aid,
                    "image_id": i,
                    "category_id": (k % 5) + 1,
                    "bbox": [10 + 40 * k, 20, 30, 30],
                    "area": 900,
                }
            )
            aid += 1
    # Duplicate box with a conflicting class (consensus noise).
    anns.append({"id": aid, "image_id": 3, "category_id": 4, "bbox": [10, 20, 30, 30], "area": 900})
    images.append({"id": 99, "file_name": "000/99.png", "width": 320, "height": 240})  # not downloaded
    (split / "UVH-26-MV-Val.json").write_text(
        json.dumps({"images": images, "annotations": anns, "categories": cats})
    )
    return root


SS_XML = """<annotation><folder>x</folder><filename>{fn}</filename><size><width>400</width>
<height>300</height><depth>3</depth></size><object><name>{text}</name><bndbox><xmin>100</xmin>
<ymin>200</ymin><xmax>220</xmax><ymax>230</ymax></bndbox></object></annotation>"""


def make_saisirishan(root: Path) -> Path:
    """Kaggle (Sai Sirisha et al.) layout: plate text stored as the VOC object name."""
    items = [
        ("State-wise_OLX/KA", "KA1", "KA05MN1234", 300),
        ("State-wise_OLX/KA", "KA2", "KA05MN1234", 300),  # same pixels as KA1 -> duplicate
        ("video_images", "video3_10", "MH02EK4399", 301),
        ("video_images", "video3_11", "MH02EK4399", 302),
        ("google_images", "abc", "DL3CAY2231", 303),
    ]
    for folder, stem, text, seed in items:
        d = root / folder
        d.mkdir(parents=True, exist_ok=True)
        _write_image(d / f"{stem}.jpg", 400, 300, seed=seed)
        (d / f"{stem}.xml").write_text(SS_XML.format(fn=f"{stem}.jpg", text=text))
    return root


@pytest.fixture()
def data_root(tmp_path: Path) -> Path:
    """A data root with all three sources present."""
    make_witvix(tmp_path / "witvix_trucks")
    make_datacluster(tmp_path / "datacluster_plates")
    make_uvh26(tmp_path / "uvh26")
    make_saisirishan(tmp_path / "saisirishan_plates")
    return tmp_path
