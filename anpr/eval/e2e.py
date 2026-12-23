"""End-to-end evaluation of the deployed cascade on the validation split.

Every validation image of the plate sources goes through exactly the code
that would be deployed (:class:`anpr.models.pipeline.AnprPipeline`: vehicle
detector -> full-resolution vehicle crop -> plate detector -> OCR -> grammar
repair). Each labelled plate is then matched to at most one predicted plate
(greedy, highest IoU first) and its fate is recorded stage by stage:

* ``vehicle_found`` - a detected vehicle box contains the plate centre
  (or the frame had no vehicle and the whole-frame fallback ran);
* ``detected`` - a predicted plate overlaps it with IoU >= 0.5
  (``best_iou`` is kept, so looser thresholds can be applied later);
* ``read`` / ``exact`` / ``ed`` - the OCR text of the matched prediction
  after grammar repair, and its edit distance to the reference.

A plate that is not detected counts as an empty read (edit distance = its
length), so end-to-end exact match and CER penalise detection misses, as a
toll system would. Predicted plates that match no labelled plate are written
separately: they are the false reads that cost precision.

Outputs (``--out``): ``plates.csv`` (one row per labelled plate),
``false_reads.csv``, ``summary.json`` and ``by_<slice>.csv`` tables.

Usage::

    python -m anpr.eval.e2e --out reports/e2e/whole
    python -m anpr.eval.e2e --no-whole-frame --out reports/e2e/gated
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from anpr.data.registry import load_all
from anpr.data.schema import BBox, ImageRecord
from anpr.eval.metrics import edit_distance, score
from anpr.models.pipeline import AnprPipeline, VehicleRead, load_image

logger = logging.getLogger("anpr.eval.e2e")

PLATE_SOURCES = ("witvix_trucks", "saisirishan_plates", "datacluster_plates")
DEFAULT_CKPTS = {
    "vehicle": Path("checkpoints/vehicle_yolo11n_640_best.pt"),
    "plate": Path("checkpoints/plate_yolo11n_512_v2_best.pt"),
    "ocr": Path("checkpoints/ocr_fold_ctc_best.pt"),
}
IOU_MATCH = 0.5
HEIGHT_BINS = [0, 16, 24, 40, 80, float("inf")]
HEIGHT_LABELS = ["<16px", "16-24px", "24-40px", "40-80px", ">=80px"]


def greedy_match(gts: list[BBox], preds: list[BBox]) -> tuple[list[int | None], list[float]]:
    """Match each GT box to at most one prediction, highest IoU first.

    Returns, per GT, the index of its matched prediction (``None`` if no pair
    reaches :data:`IOU_MATCH`) and its best IoU with any prediction.
    """
    pairs = sorted(
        ((gts[g].iou(preds[p]), g, p) for g in range(len(gts)) for p in range(len(preds))), reverse=True
    )
    match: list[int | None] = [None] * len(gts)
    used: set[int] = set()
    for iou, g, p in pairs:
        if iou < IOU_MATCH:
            break
        if match[g] is None and p not in used:
            match[g] = p
            used.add(p)
    best = [max((gts[g].iou(b) for b in preds), default=0.0) for g in range(len(gts))]
    return match, best


def evaluate_image(rec: ImageRecord, out: list[VehicleRead]) -> tuple[list[dict], list[dict]]:
    """Plate-level rows and false reads for one image."""
    preds = [(v, p) for v in out for p in v.plates]
    boxes = [p.bbox for _, p in preds]
    gts = [p.bbox for p in rec.plates]
    match, best = greedy_match(gts, boxes)
    vehicles = [v.bbox for v in out if v.bbox is not None]
    fallback = any(v.bbox is None for v in out)
    rows = []
    for i, (gt, m, b) in enumerate(zip(rec.plates, match, best, strict=True)):
        cx, cy = gt.bbox.center
        vehicle_found = fallback or any(v.contains_point(cx, cy) for v in vehicles)
        owner, read = preds[m] if m is not None else (None, None)
        ref = gt.text or ""
        text = read.text if read else ""
        rows.append(
            {
                "uid": rec.uid,
                "plate_idx": i,
                "source": rec.source,
                "light": rec.attributes.get("light", "unknown"),
                "layout": gt.layout.value,
                "box_h": round(gt.bbox.height, 1),
                "has_text": bool(gt.text),
                "ref": ref,
                "vehicle_found": vehicle_found,
                "via_fallback": owner is not None and owner.bbox is None,  # plate not inside any vehicle box
                "vehicle_class": owner.category if owner is not None else "",
                "detected": read is not None,
                "best_iou": round(b, 3),
                "det_conf": round(read.det_conf, 3) if read else 0.0,
                "pred_box": (
                    ",".join(
                        str(round(v))
                        for v in (read.bbox.x_min, read.bbox.y_min, read.bbox.x_max, read.bbox.y_max)
                    )
                    if read
                    else ""
                ),
                "raw": read.raw_text if read else "",
                "read": text,
                "ocr_conf": round(read.ocr_conf, 3) if read else 0.0,
                "valid": bool(read and read.valid),
                "ed": edit_distance(text, ref) if gt.text else -1,
                "exact": bool(gt.text) and text == ref,
            }
        )
    used = {m for m in match if m is not None}
    false_reads = [
        {
            "uid": rec.uid,
            "x_min": round(p.bbox.x_min),
            "y_min": round(p.bbox.y_min),
            "x_max": round(p.bbox.x_max),
            "y_max": round(p.bbox.y_max),
            "det_conf": round(p.det_conf, 3),
            "read": p.text,
            "valid": p.valid,
            "best_iou": round(max((g.iou(p.bbox) for g in gts), default=0.0), 3),
        }
        for k, (_, p) in enumerate(preds)
        if k not in used
    ]
    return rows, false_reads


def run(records: list[ImageRecord], pipe: AnprPipeline) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Run the cascade on every record; returns plate rows, false reads and seconds per image."""
    rows: list[dict] = []
    false_reads: list[dict] = []
    t0 = time.perf_counter()
    for i, rec in enumerate(records):
        r, f = evaluate_image(rec, pipe(load_image(rec.path)))
        rows += r
        false_reads += f
        if (i + 1) % 50 == 0:
            logger.info("%d / %d images", i + 1, len(records))
    secs = (time.perf_counter() - t0) / max(len(records), 1)
    return pd.DataFrame(rows), pd.DataFrame(false_reads), secs


def summarise(df: pd.DataFrame, false_reads: pd.DataFrame) -> dict:
    """Stage funnel, detection P/R and end-to-end OCR metrics."""
    txt = df[df.has_text]
    e2e = score(list(txt.read), list(txt.ref))
    det = txt[txt.detected]
    on_detected = score(list(det.read), list(det.ref))
    n_pred = int(df.detected.sum()) + len(false_reads)
    return {
        "images": int(df.uid.nunique()),
        "plates": len(df),
        "plates_with_text": len(txt),
        "funnel": {
            "labelled_plates": len(txt),
            "vehicle_found": int(txt.vehicle_found.sum()),
            "plate_detected_iou50": int(txt.detected.sum()),
            "read_exactly": int(txt.exact.sum()),
        },
        "detection": {
            "recall_iou50": round(float(df.detected.mean()), 4),
            "recall_iou30": round(float((df.best_iou >= 0.3).mean()), 4),
            "precision_iou50": round(int(df.detected.sum()) / max(n_pred, 1), 4),
            "false_reads": len(false_reads),
            "false_reads_valid_format": int(false_reads.valid.sum()) if len(false_reads) else 0,
            "plates_without_vehicle": int(df.via_fallback.sum()),
            # Box level: share of format-valid reads lying on a labelled plate (not text correctness).
            "box_precision_valid_reads": round(
                int((df.detected & df.valid).sum())
                / max(
                    int((df.detected & df.valid).sum())
                    + (int(false_reads.valid.sum()) if len(false_reads) else 0),
                    1,
                ),
                4,
            ),
        },
        "end_to_end": e2e.as_dict(),
        "ocr_on_detected": on_detected.as_dict(),
    }


CONF_THRESHOLDS = (0.0, 0.8, 0.9, 0.95, 0.98)


def billing_table(df: pd.DataFrame, n_false_valid: int) -> pd.DataFrame:
    """Text precision and coverage of format-valid reads at several OCR-confidence thresholds.

    This is the operating curve of a toll system that bills a read automatically
    only when it passes the plate-format check and the OCR is confident enough,
    and sends everything else to manual review. Format-valid reads that land on
    no labelled plate are counted as wrong at every threshold (their confidence
    is not compared), so the precision is a lower bound.
    """
    txt = df[df.has_text & df.detected & df.valid]
    rows = []
    for t in CONF_THRESHOLDS:
        billed = txt[txt.ocr_conf >= t]
        right = int(billed.exact.sum())
        rows.append(
            {
                "min_ocr_conf": t,
                "billed_reads": len(billed),
                "correct": right,
                "text_precision": round(right / max(len(billed) + n_false_valid, 1), 3),
                "plates_billed_correctly": round(right / max(int(df.has_text.sum()), 1), 3),
            }
        )
    return pd.DataFrame(rows)


def slice_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """End-to-end metrics per value of ``by`` (plates with a transcription only)."""
    out = []
    for key, g in df[df.has_text].groupby(by):
        s = score(list(g.read), list(g.ref))
        out.append(
            {
                by: key,
                "n": len(g),
                "detected": round(float(g.detected.mean()), 3),
                "exact": round(s.exact_match, 3),
                "cer": round(s.cer, 3),
                "off_by_1": round(s.edit_buckets.get("1", 0.0), 3),
                "off_by_2": round(s.edit_buckets.get("2", 0.0), 3),
                "off_by_3plus": round(s.edit_buckets.get("3+", 0.0), 3),
            }
        )
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--vehicle", type=Path, default=DEFAULT_CKPTS["vehicle"])
    parser.add_argument("--plate", type=Path, default=DEFAULT_CKPTS["plate"])
    parser.add_argument("--ocr", type=Path, default=DEFAULT_CKPTS["ocr"])
    parser.add_argument(
        "--whole-frame",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also run the plate detector on the whole frame (default); --no-whole-frame: vehicle-gated",
    )
    parser.add_argument(
        "--nms-containment",
        type=float,
        default=None,
        help="also suppress plate boxes lying this much inside a stronger one (e.g. 0.7)",
    )
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N images")
    parser.add_argument("--out", type=Path, default=Path("reports/e2e"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    records = [
        r
        for r in load_all(args.data_root, sources=list(PLATE_SOURCES))
        if r.split == "val" and r.plates and r.path.is_file()
    ][: args.limit]
    logger.info("evaluating %d validation images", len(records))
    pipe = AnprPipeline(
        args.vehicle, args.plate, args.ocr, whole_frame=args.whole_frame, nms_containment=args.nms_containment
    )
    df, false_reads, secs = run(records, pipe)
    df["height_bin"] = pd.cut(df.box_h, HEIGHT_BINS, labels=HEIGHT_LABELS, right=False).astype(str)

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "plates.csv", index=False)
    false_reads.to_csv(args.out / "false_reads.csv", index=False)
    summary = summarise(df, false_reads)
    summary["cpu_seconds_per_image"] = round(secs, 3)
    summary["mode"] = "whole_frame" if args.whole_frame else "vehicle_gated"
    n_false_valid = int(false_reads.valid.sum()) if len(false_reads) else 0
    billing = billing_table(df, n_false_valid)
    billing.to_csv(args.out / "billing.csv", index=False)
    summary["billing"] = billing.to_dict(orient="records")
    invalid = df[df.has_text & df.detected & ~df.valid]
    summary["format_check"] = {
        "reads_failing_format": len(invalid),
        "of_which_exact": int(invalid.exact.sum()),
    }
    summary["nms_containment"] = args.nms_containment
    summary["checkpoints"] = {"vehicle": str(args.vehicle), "plate": str(args.plate), "ocr": str(args.ocr)}
    for by in ("layout", "source", "light", "height_bin"):
        table = slice_table(df, by)
        table.to_csv(args.out / f"by_{by}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
        summary[f"by_{by}"] = table.to_dict(orient="records")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    logger.info("summary: %s", json.dumps({k: summary[k] for k in ("funnel", "detection", "end_to_end")}))
    return 0


def _json_default(obj: object) -> object:
    if isinstance(obj, np.integer | np.floating):
        return obj.item()
    raise TypeError(type(obj))


if __name__ == "__main__":
    sys.exit(main())
