"""Link every labelled plate to the vehicle it is mounted on (derived labels).

The plate datasets have plate boxes and text but **no vehicle class**, so the
EDA could not say how many plates come from two-wheelers, autos, cars or
trucks - the vehicle types the brief ties to 1-line vs 2-line plates. This
module runs the trained vehicle detector (Task 2) on every plate image and
assigns each plate to the detected vehicle whose box contains the plate
centre (highest confidence first, then the smallest box, so a car parked
behind a truck does not steal the truck's plate). Plates with no containing
vehicle get ``unknown`` (e.g. close-up photos where the vehicle fills the
frame and is not detected as a whole).

Which detector: the **COCO-pretrained YOLO11n**, not our UVH-26 fine-tune.
Plate photos are near-field close-ups, far from UVH-26's distant CCTV view;
a manual check showed our fine-tune calling trucks "bus" and cars
"three_wheeler" (1 of 17 "three_wheeler" calls was an auto), while COCO's
car / motorcycle classes were right 7/8 and 8/8. COCO has no auto-rickshaw
class and confuses trucks, buses and SUVs, so results are reported in coarse,
audited groups (``vehicle_group``): ``two_wheeler``, ``car``, ``heavy``
(truck / bus; Witvix plates are heavy by dataset construction) and
``unknown`` (no vehicle box contains the plate - mostly close-ups).

The result is written to ``data_audits/plate_vehicle_class.csv`` and
committed, so the Docker EDA can use it without PyTorch. These are *model
predictions*, not ground truth; the manual check is in
``data_audits/plate_vehicle_check.csv``.

Usage::

    python -m anpr.eda.plate_vehicle --data-root datasets --weights weights/yolo11n.pt
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

from anpr.data.registry import load_all
from anpr.data.schema import BBox

logger = logging.getLogger("anpr.eda.plate_vehicle")

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "data_audits" / "plate_vehicle_class.csv"
FIELDS = ["uid", "plate_idx", "vehicle_class", "vehicle_group", "vehicle_conf", "vehicle_box", "model"]

# Sources whose description fixes the vehicle type (Witvix = commercial trucks/buses).
SOURCE_GROUP = {"witvix_trucks": "heavy"}


def vehicle_group(source: str, vehicle_class: str) -> str:
    """Coarse, audited grouping used for reporting (see module docstring for accuracy)."""
    if source in SOURCE_GROUP:
        return SOURCE_GROUP[source]
    return {"two_wheeler": "two_wheeler", "car": "car", "bus": "heavy", "truck": "heavy"}.get(
        vehicle_class, "unknown"
    )


def assign(plate: BBox, vehicles: list[tuple[BBox, str, float]]) -> tuple[str, float, BBox | None]:
    """Pick the vehicle a plate belongs to (``unknown`` if none contains its centre)."""
    cx, cy = plate.center
    hits = [v for v in vehicles if v[0].contains_point(cx, cy)]
    if not hits:
        return "unknown", 0.0, None
    box, cls, conf = max(hits, key=lambda v: (round(v[2], 2), -v[0].area))
    return cls, conf, box


# COCO class -> canonical class, for the COCO-pretrained detector (no auto-rickshaw class in COCO).
COCO_TO_CANONICAL = {
    "car": "car",
    "motorcycle": "two_wheeler",
    "bus": "bus",
    "truck": "truck",
    "bicycle": "bicycle",
}


def run(data_root: Path, weights: Path, out: Path, imgsz: int = 640, conf: float = 0.25) -> Path:
    """Detect vehicles on every plate image and write the plate -> vehicle table."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    coco = "person" in model.names.values()  # COCO-pretrained weights: keep vehicle classes only
    records = [r for r in load_all(data_root) if r.plates and r.path.is_file()]
    rows = []
    for i, rec in enumerate(records, 1):
        res = model.predict(str(rec.path), imgsz=imgsz, conf=conf, verbose=False, device="cpu")[0]
        vehicles = []
        boxes = zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist(), strict=True)
        for xyxy, c, s in boxes:
            name = model.names[int(c)]
            if coco:
                if name not in COCO_TO_CANONICAL:
                    continue
                name = COCO_TO_CANONICAL[name]
            vehicles.append((BBox(*xyxy), name, float(s)))
        for idx, plate in enumerate(rec.plates):
            cls, score, box = assign(plate.bbox, vehicles)
            rows.append(
                {
                    "uid": rec.uid,
                    "plate_idx": idx,
                    "vehicle_class": cls,
                    "vehicle_group": vehicle_group(rec.source, cls),
                    "vehicle_conf": round(score, 3),
                    "vehicle_box": (
                        ""
                        if box is None
                        else f"{box.x_min:.0f},{box.y_min:.0f},{box.x_max:.0f},{box.y_max:.0f}"
                    ),
                    "model": weights.name,
                }
            )
        if i % 200 == 0:
            logger.info("%d/%d images", i, len(records))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("wrote %d plate->vehicle links to %s", len(rows), out)
    return out


def load(path: Path = DEFAULT_OUT, column: str = "vehicle_group") -> dict[tuple[str, int], str]:
    """Read the committed table as ``{(uid, plate_idx): vehicle_group}`` (empty if absent)."""
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {(r["uid"], int(r["plate_idx"])): r[column] for r in csv.DictReader(fh)}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Link plates to vehicle classes with the trained detector.")
    ap.add_argument("--data-root", type=Path, default=Path("datasets"))
    ap.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args.data_root, args.weights, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
