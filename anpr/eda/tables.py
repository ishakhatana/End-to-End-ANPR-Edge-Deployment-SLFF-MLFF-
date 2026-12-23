"""Flatten :class:`ImageRecord` objects into analysis-ready DataFrames."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import pandas as pd

from anpr.data.layout import layout_from_aspect_ratio
from anpr.data.plate_text import char_class_pattern, parse, repair
from anpr.data.schema import ImageRecord
from anpr.eda.image_stats import compute_image_stats, crop_sharpness
from anpr.eda.stats import estimated_char_height, projected_plate_height

logger = logging.getLogger(__name__)


@dataclass
class EdaTables:
    """The three tables every EDA step works from."""

    images: pd.DataFrame
    plates: pd.DataFrame
    vehicles: pd.DataFrame


def _image_row(rec: ImageRecord) -> tuple[dict, list[float]]:
    stats = compute_image_stats(rec.path)
    row = {
        "uid": rec.uid,
        "source": rec.source,
        "split": rec.split,
        "path": str(rec.path),
        "width": rec.width,
        "height": rec.height,
        "megapixels": rec.width * rec.height / 1e6,
        "n_plates": len(rec.plates),
        "n_vehicles": len(rec.vehicles),
        "light": rec.attributes.get("light", "unknown"),
        "subset": rec.attributes.get("subset", ""),
        "group": rec.attributes.get("group", ""),
        "readable": stats.readable,
        "file_exists": rec.path.is_file(),
        "decoded_width": stats.decoded_width,
        "decoded_height": stats.decoded_height,
        "brightness": stats.brightness,
        "contrast": stats.contrast,
        "sharpness": stats.sharpness,
        "dhash": stats.dhash,
    }
    # Plate-crop sharpness needs full-resolution pixels; only decode if needed.
    sharp: list[float] = []
    img = cv2.imread(str(rec.path), cv2.IMREAD_COLOR) if rec.plates and stats.readable else None
    if img is not None:
        for p in rec.plates:
            b = p.bbox
            sharp.append(crop_sharpness(img, (int(b.x_min), int(b.y_min), int(b.x_max), int(b.y_max))))
    else:
        sharp = [float("nan")] * len(rec.plates)
    return row, sharp


def build_tables(records: list[ImageRecord], ar_threshold: float = 2.4, workers: int = 4) -> EdaTables:
    """Build image / plate / vehicle tables (decodes every image once)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_image_row, records))

    image_rows, plate_rows, vehicle_rows = [], [], []
    for rec, (img_row, sharp) in zip(records, results, strict=True):
        image_rows.append(img_row)
        w, h = max(rec.width, 1), max(rec.height, 1)
        for idx, p in enumerate(rec.plates):
            b = p.bbox
            cx, cy = b.center
            parsed = parse(p.text) if p.text else None
            fix = repair(p.text) if p.text else None
            plate_rows.append(
                {
                    "uid": rec.uid,
                    "plate_idx": idx,
                    "source": rec.source,
                    "split": rec.split,
                    "light": img_row["light"],
                    "x_min": b.x_min,
                    "y_min": b.y_min,
                    "x_max": b.x_max,
                    "y_max": b.y_max,
                    "box_w": b.width,
                    "box_h": b.height,
                    "aspect_ratio": b.aspect_ratio,
                    "area_frac": b.area / (w * h),
                    "cx_norm": cx / w,
                    "cy_norm": cy / h,
                    "inside_image": b.is_inside(rec.width, rec.height),
                    "degenerate": b.is_degenerate(),
                    "text": p.text or "",
                    "raw_text": p.raw_text or "",
                    "has_text": bool(p.text),
                    "n_chars": len(p.text or ""),
                    "pattern": char_class_pattern(p.text or ""),
                    "layout": p.layout.value,
                    "layout_source": p.layout_source.value,
                    "layout_ar_pred": layout_from_aspect_ratio(b, ar_threshold).value,
                    "format": parsed.format.value if parsed else "no_text",
                    "state": parsed.state if parsed and parsed.state else "",
                    "state_known": bool(parsed and parsed.state_known),
                    "valid_format": bool(parsed and parsed.is_valid),
                    "repair": fix.text if fix else "",
                    "repair_swaps": fix.swaps if fix else 0,
                    "repair_pairs": (
                        ",".join(f"{(p.text or '')[i]}->{fix.text[i]}" for i in fix.positions) if fix else ""
                    ),
                    "crop_sharpness": sharp[idx] if idx < len(sharp) else float("nan"),
                }
            )
        for v in rec.vehicles:
            b = v.bbox
            vehicle_rows.append(
                {
                    "uid": rec.uid,
                    "source": rec.source,
                    "split": rec.split,
                    "category": v.category,
                    "source_category": v.source_category,
                    "x_min": b.x_min,
                    "y_min": b.y_min,
                    "x_max": b.x_max,
                    "y_max": b.y_max,
                    "box_w": b.width,
                    "box_h": b.height,
                    "sqrt_area": b.area**0.5,
                    "area_frac": b.area / (w * h),
                    "aspect_ratio": b.aspect_ratio,
                    "cx_norm": b.center[0] / w,
                    "cy_norm": b.center[1] / h,
                    "inside_image": b.is_inside(rec.width, rec.height),
                    "degenerate": b.is_degenerate(),
                }
            )
    plates_df = pd.DataFrame(plate_rows)
    vehicles_df = pd.DataFrame(vehicle_rows)
    if not plates_df.empty:
        plates_df["est_char_h"] = estimated_char_height(plates_df["box_h"], plates_df["layout"])
    if not vehicles_df.empty:
        vehicles_df["proj_plate_h"] = projected_plate_height(vehicles_df)
    return EdaTables(images=pd.DataFrame(image_rows), plates=plates_df, vehicles=vehicles_df)
