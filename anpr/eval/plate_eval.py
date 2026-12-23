r"""Compare plate-detector checkpoints per source, and through the full cascade.

Two views, written to ``--out``:

1. **Detector view** (``by_source.csv``): Ultralytics ``val`` of each
   checkpoint on each source's slice of an exported YOLO val folder
   (``core`` = the four EDA sources, ``kedarsai_plates``, ``deepakat002_highway``
   vehicle crops).
2. **Cascade view** (``cascade.csv``): the deployed cascade
   (vehicle detector -> padded vehicle crop -> plate detector) on whole
   highway frames of the held-out video, matched to the labels at IoU 0.5 and
   0.3, with recall by labelled plate height. This is the number that matters
   for MLFF, because it includes the vehicle stage and the crop geometry.

Usage::

    python -m anpr.eval.plate_eval \\
        --checkpoint v1=checkpoints/plate_yolo11n_512_best.pt \\
        --checkpoint v2=runs/detect/plate_yolo11n_512_v2/weights/best.pt \\
        --yolo-dir datasets/_yolo/plates_v2 --out reports/plate_eval
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from anpr.data.parsers.yolo_plates import DEEPAKAT, DEEPAKAT_VAL_VIDEOS, parse_deepakat
from anpr.data.schema import BBox

if TYPE_CHECKING:  # typing only; ultralytics is imported lazily at runtime
    from ultralytics import YOLO

logger = logging.getLogger("anpr.eval.plate")

CORE = "core"
EXTRA_PREFIXES = ("kedarsai_plates", DEEPAKAT)
VEHICLE_WEIGHTS = Path("checkpoints/vehicle_yolo11n_640_best.pt")
HEIGHT_BINS: tuple[tuple[float, float], ...] = ((0, 16), (16, 24), (24, 40), (40, float("inf")))


def slice_name(file_name: str) -> str:
    """Which evaluation slice an exported file belongs to."""
    source = file_name.split("__", 1)[0]
    return source if source in EXTRA_PREFIXES else CORE


def make_slices(yolo_dir: Path, work: Path) -> dict[str, Path]:
    """Symlink the val split of ``yolo_dir`` into one YOLO folder per slice."""
    out: dict[str, Path] = {}
    for img in sorted((yolo_dir / "images" / "val").iterdir()):
        name = slice_name(img.name)
        root = work / name
        if name not in out:
            (root / "images" / "val").mkdir(parents=True)
            (root / "labels" / "val").mkdir(parents=True)
            (root / "data.yaml").write_text(
                f"path: {root}\ntrain: images/val\nval: images/val\nnames:\n  0: plate\n"
            )
            out[name] = root / "data.yaml"
        os.symlink(img.resolve(), root / "images" / "val" / img.name)
        label = yolo_dir / "labels" / "val" / f"{img.stem}.txt"
        os.symlink(label.resolve(), root / "labels" / "val" / label.name)
    return out


def match_recall(gts: list[BBox], preds: list[BBox], iou: float) -> tuple[list[bool], int]:
    """Greedy one-to-one matching; returns per-GT hit flags and the unmatched-prediction count."""
    used: set[int] = set()
    hits = []
    for g in gts:
        best, best_iou = None, iou
        for i, p in enumerate(preds):
            if i in used:
                continue
            v = g.iou(p)
            if v >= best_iou:
                best, best_iou = i, v
        if best is not None:
            used.add(best)
        hits.append(best is not None)
    return hits, len(preds) - len(used)


def cascade_eval(
    plate_weights: Path,
    vehicle_weights: Path,
    frames_root: Path,
    pad: float = 0.05,
    plate_imgsz: int = 512,
) -> dict[str, float | int | str]:
    """Run vehicle -> crop -> plate on the held-out highway video and score it."""
    import cv2
    from ultralytics import YOLO

    vehicle, plate = YOLO(str(vehicle_weights)), YOLO(str(plate_weights))
    records = [r for r in parse_deepakat(frames_root) if r.attributes["group"] in DEEPAKAT_VAL_VIDEOS]
    heights: list[float] = []
    flags: dict[float, list[bool]] = {0.5: [], 0.3: []}
    false_pos = {0.5: 0, 0.3: 0}
    for rec in records:
        frame = cv2.imread(str(rec.path))
        if frame is None:
            logger.warning("cannot read %s", rec.path)
            continue
        h, w = frame.shape[:2]
        preds: list[BBox] = []
        vehicles = vehicle.predict(frame, imgsz=640, conf=0.25, verbose=False)[0].boxes.xyxy.tolist()
        for vx0, vy0, vx1, vy1 in vehicles:
            px, py = (vx1 - vx0) * pad, (vy1 - vy0) * pad
            x0, y0 = int(max(vx0 - px, 0)), int(max(vy0 - py, 0))
            x1, y1 = int(min(vx1 + px, w)), int(min(vy1 + py, h))
            res = plate.predict(frame[y0:y1, x0:x1], imgsz=plate_imgsz, conf=0.25, verbose=False)[0]
            preds += [BBox(a + x0, b + y0, c + x0, d + y0) for a, b, c, d in res.boxes.xyxy.tolist()]
        gts = [p.bbox for p in rec.plates]
        heights += [g.height for g in gts]
        for thr in flags:
            hit, fp = match_recall(gts, preds, thr)
            flags[thr] += hit
            false_pos[thr] += fp
    hts = np.array(heights)
    out: dict[str, float | int | str] = {"frames": len(records), "plates": len(heights)}
    for thr, hit in flags.items():
        tp = int(np.sum(hit))
        out[f"recall@{thr}"] = round(tp / max(len(hit), 1), 3)
        out[f"precision@{thr}"] = round(tp / max(tp + false_pos[thr], 1), 3)
    hit3 = np.array(flags[0.3])
    for lo, hi in HEIGHT_BINS:
        sel = (hts >= lo) & (hts < hi)
        label = f"{int(lo)}-{int(hi)}px" if hi != float("inf") else f">={int(lo)}px"
        out[f"recall@0.3 h {label}"] = f"{int(hit3[sel].sum())}/{int(sel.sum())}"
    return out


def detector_val(model: YOLO, data: Path, imgsz: int, work: str) -> dict[str, float | int]:
    """Ultralytics val of ``model`` on one slice; rounded headline metrics."""
    v = model.val(
        data=str(data), imgsz=imgsz, batch=16, device="cpu", plots=False, verbose=False, project=work
    )
    return {
        "images": len(list((data.parent / "images" / "val").iterdir())),
        "mAP50": round(float(v.box.map50), 3),
        "mAP50_95": round(float(v.box.map), 3),
        "precision": round(float(v.box.mp), 3),
        "recall": round(float(v.box.mr), 3),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--checkpoint", action="append", required=True, help="name=path (repeatable)")
    parser.add_argument("--yolo-dir", type=Path, default=Path("datasets/_yolo/plates_v2"))
    parser.add_argument("--frames-root", type=Path, default=Path("datasets") / DEEPAKAT)
    parser.add_argument("--vehicle-weights", type=Path, default=VEHICLE_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--out", type=Path, default=Path("reports/plate_eval"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from ultralytics import YOLO

    ckpts = dict(c.split("=", 1) for c in args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, cascade_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        slices = make_slices(args.yolo_dir, Path(tmp))
        for name, path in ckpts.items():
            model = YOLO(path)
            for sl, data in slices.items():
                rows.append({"checkpoint": name, "slice": sl, **detector_val(model, data, args.imgsz, tmp)})
                logger.info("%s", rows[-1])
            cascade = cascade_eval(Path(path), args.vehicle_weights, args.frames_root)
            cascade_rows.append({"checkpoint": name, **cascade})
            logger.info("%s", cascade_rows[-1])
    for file, table in (("by_source.csv", rows), ("cascade.csv", cascade_rows)):
        with (args.out / file).open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (args.out / "summary.json").write_text(json.dumps({"by_source": rows, "cascade": cascade_rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
