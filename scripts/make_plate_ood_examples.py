"""Draw labelled plates vs. plate-detector v1 / v2 on held-out highway frames.

Writes ``docs/assets/eda/examples/f8_highway_plates.png``: three frames of the
held-out video (``deepakat002_highway`` vid-3) run through the full cascade
(vehicle detector -> padded crop -> plate detector). Green = labelled plate,
red = v1 detection, blue = v2 detection. Under each frame, a zoom of the
largest labelled plate.

Usage::

    python scripts/make_plate_ood_examples.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from anpr.data.parsers.yolo_plates import DEEPAKAT_VAL_VIDEOS, parse_deepakat
from anpr.data.schema import BBox
from anpr.models.pipeline import load_image

GREEN, RED, BLUE = (60, 180, 60), (40, 40, 230), (230, 120, 20)


def cascade(frame: np.ndarray, vehicle: YOLO, plate: YOLO, pad: float = 0.05) -> list[BBox]:
    """Plate boxes found by vehicle -> crop -> plate, in frame coordinates."""
    h, w = frame.shape[:2]
    out = []
    for vx0, vy0, vx1, vy1 in vehicle.predict(frame, imgsz=640, conf=0.25, verbose=False)[
        0
    ].boxes.xyxy.tolist():
        px, py = (vx1 - vx0) * pad, (vy1 - vy0) * pad
        x0, y0 = int(max(vx0 - px, 0)), int(max(vy0 - py, 0))
        x1, y1 = int(min(vx1 + px, w)), int(min(vy1 + py, h))
        res = plate.predict(frame[y0:y1, x0:x1], imgsz=512, conf=0.25, verbose=False)[0]
        out += [BBox(a + x0, b + y0, c + x0, d + y0) for a, b, c, d in res.boxes.xyxy.tolist()]
    return out


def draw(img: np.ndarray, boxes: list[BBox], colour: tuple[int, int, int], t: int) -> None:
    """Rectangles in place."""
    for b in boxes:
        cv2.rectangle(img, (int(b.x_min), int(b.y_min)), (int(b.x_max), int(b.y_max)), colour, t)


def main() -> None:
    """Render the figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("datasets/deepakat002_highway"))
    ap.add_argument("--v1", type=Path, default=Path("checkpoints/plate_yolo11n_512_best.pt"))
    ap.add_argument("--v2", type=Path, default=Path("checkpoints/plate_yolo11n_512_v2_best.pt"))
    ap.add_argument("--vehicle", type=Path, default=Path("checkpoints/vehicle_yolo11n_640_best.pt"))
    ap.add_argument("--out", type=Path, default=Path("docs/assets/eda/examples/f8_highway_plates.png"))
    args = ap.parse_args()
    vehicle, v1, v2 = YOLO(str(args.vehicle)), YOLO(str(args.v1)), YOLO(str(args.v2))
    recs = [r for r in parse_deepakat(args.root) if r.attributes["group"] in DEEPAKAT_VAL_VIDEOS]
    recs = sorted(recs, key=lambda r: -len(r.plates))[:3]
    panels = []
    for rec in recs:
        frame = load_image(rec.path)
        vis = frame.copy()
        draw(vis, [p.bbox for p in rec.plates], GREEN, 6)
        draw(vis, cascade(frame, vehicle, v1), RED, 3)
        draw(vis, cascade(frame, vehicle, v2), BLUE, 3)
        big = max(rec.plates, key=lambda p: p.bbox.area).bbox
        cx, cy = big.center
        x0, y0 = int(max(cx - 160, 0)), int(max(cy - 90, 0))
        zoom = cv2.resize(vis[y0 : y0 + 180, x0 : x0 + 320], (640, 360), interpolation=cv2.INTER_NEAREST)
        top = cv2.resize(vis[300:1080], (640, 390))
        panels.append(np.vstack([top, np.full((6, 640, 3), 255, np.uint8), zoom]))
    sep = np.full((panels[0].shape[0], 6, 3), 255, np.uint8)
    body = np.hstack([p if i == 0 else np.hstack([sep, p]) for i, p in enumerate(panels)])
    legend = np.full((44, body.shape[1], 3), 255, np.uint8)
    x = 12
    for label, colour in (("labelled plate", GREEN), ("plate detector v1", RED), ("plate detector v2", BLUE)):
        cv2.rectangle(legend, (x, 12), (x + 30, 32), colour, -1)
        cv2.putText(legend, label, (x + 40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
        x += 330
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.vstack([legend, body]))
    print(args.out)


if __name__ == "__main__":
    main()
