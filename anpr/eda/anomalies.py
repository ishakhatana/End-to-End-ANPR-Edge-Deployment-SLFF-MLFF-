"""Rule-based anomaly / annotation-noise detection.

Each check is a small pure function over the EDA tables returning rows of a
common anomaly table, so checks are individually unit-testable and the report
can group findings by ``kind``. Thresholds are module constants with the
reasoning next to them.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from anpr.eda.tables import EdaTables

# OCR needs roughly >= 8-10 px of character height. On a two-line plate a
# character is ~35-40% of the plate height, on a single-line plate ~65-70%,
# so a 16 px plate is unreadable when two-line and marginal when single-line.
PLATE_MIN_HEIGHT_PX = 16
PLATE_SMALL_HEIGHT_PX = 24
VEHICLE_MIN_SIDE_PX = 16  # below this even the vehicle detector struggles
PLATE_AR_RANGE = (0.8, 7.0)  # outside: almost certainly a bad box
DARK_BRIGHTNESS = 50.0  # mean gray level (0-255) on downscaled image
DUP_HASH_BITS = 4  # dHash Hamming distance for "near duplicate"
DUP_IOU = 0.7  # two boxes this overlapping in one image = duplicate label
TEXT_LEN_RANGE = (6, 11)  # shortest/longest plausible Indian registration

COLUMNS = ["source", "uid", "object", "index", "kind", "severity", "detail"]


def _rows(df: pd.DataFrame, obj: str, kind: str, severity: str, detail: object) -> list[dict]:
    out = []
    for _, r in df.iterrows():
        out.append(
            {
                "source": r["source"],
                "uid": r["uid"],
                "object": obj,
                "index": int(r.get("plate_idx", -1)) if obj == "plate" else -1,
                "kind": kind,
                "severity": severity,
                "detail": detail(r) if callable(detail) else detail,
            }
        )
    return out


def image_checks(images: pd.DataFrame) -> list[dict]:
    """Unreadable / size-mismatched / empty / dark images."""
    rows: list[dict] = []
    if images.empty:
        return rows
    rows += _rows(
        images[~images["readable"]],
        "image",
        "unreadable_image",
        "error",
        lambda r: "cannot decode file" if r.get("file_exists", True) else "image file missing (label exists)",
    )
    ok = images[images["readable"] & (images["width"] > 0)]
    mismatch = ok[(ok["decoded_width"] != ok["width"]) | (ok["decoded_height"] != ok["height"])]
    rows += _rows(
        mismatch,
        "image",
        "size_mismatch",
        "error",
        lambda r: f"annotated {r.width}x{r.height} vs decoded {r.decoded_width}x{r.decoded_height}",
    )
    empty = images[(images["n_plates"] == 0) & (images["n_vehicles"] == 0)]
    rows += _rows(empty, "image", "no_annotations", "warning", "image has no labels")
    dark = images[images["brightness"] < DARK_BRIGHTNESS]
    rows += _rows(dark, "image", "very_dark", "info", lambda r: f"brightness={r.brightness:.0f}")
    return rows


def _popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


def near_duplicates(images: pd.DataFrame, max_bits: int = DUP_HASH_BITS) -> pd.DataFrame:
    """All image pairs whose dHash differs by <= ``max_bits`` bits."""
    ok = images[images["readable"]].reset_index(drop=True)
    hashes = ok["dhash"].astype("uint64").to_numpy()
    pairs = []
    for i in range(len(hashes) - 1):
        dist = _popcount64(np.bitwise_xor(hashes[i + 1 :], hashes[i]))
        for j in np.nonzero(dist <= max_bits)[0]:
            a, b = ok.iloc[i], ok.iloc[i + 1 + j]
            pairs.append(
                {
                    "uid_a": a["uid"],
                    "uid_b": b["uid"],
                    "split_a": a["split"],
                    "split_b": b["split"],
                    "source_a": a["source"],
                    "source_b": b["source"],
                    "hamming": int(dist[j]),
                    "cross_split": a["split"] != b["split"],
                }
            )
    return pd.DataFrame(
        pairs,
        columns=["uid_a", "uid_b", "split_a", "split_b", "source_a", "source_b", "hamming", "cross_split"],
    )


def duplicate_rows(dups: pd.DataFrame) -> list[dict]:
    """Convert near-duplicate pairs into anomaly rows (leakage = error)."""
    rows = []
    for _, d in dups.iterrows():
        rows.append(
            {
                "source": d["source_a"],
                "uid": d["uid_a"],
                "object": "image",
                "index": -1,
                "kind": "split_leakage" if d["cross_split"] else "near_duplicate",
                "severity": "error" if d["cross_split"] else "warning",
                "detail": f"~ {d['uid_b']} (hamming {d['hamming']})",
            }
        )
    return rows


def plate_checks(plates: pd.DataFrame) -> list[dict]:
    """Geometry, resolution, transcription and layout-consistency checks."""
    rows: list[dict] = []
    if plates.empty:
        return rows
    rows += _rows(plates[plates["degenerate"]], "plate", "degenerate_box", "error", "w or h < 1px")
    rows += _rows(plates[~plates["inside_image"]], "plate", "box_outside_image", "error", "box exceeds image")
    tiny = plates[plates["box_h"] < PLATE_MIN_HEIGHT_PX]
    rows += _rows(tiny, "plate", "plate_too_small", "warning", lambda r: f"h={r.box_h:.0f}px {r.layout}")
    small = plates[(plates["box_h"] >= PLATE_MIN_HEIGHT_PX) & (plates["box_h"] < PLATE_SMALL_HEIGHT_PX)]
    rows += _rows(small, "plate", "plate_small", "info", lambda r: f"h={r.box_h:.0f}px {r.layout}")
    lo, hi = PLATE_AR_RANGE
    odd = plates[(plates["aspect_ratio"] < lo) | (plates["aspect_ratio"] > hi)]
    rows += _rows(odd, "plate", "extreme_aspect_ratio", "warning", lambda r: f"AR={r.aspect_ratio:.2f}")
    rows += _rows(plates[~plates["has_text"]], "plate", "missing_text", "warning", "no transcription")
    texted = plates[plates["has_text"]]
    bad_fmt = texted[texted["format"] == "invalid"]
    rows += _rows(
        bad_fmt,
        "plate",
        "invalid_format",
        "warning",
        lambda r: (
            f"'{r.text}' ({r.pattern})" + (f" -> fix '{r.repair}' [{r.repair_pairs}]" if r.repair else "")
        ),
    )
    unk = texted[(texted["format"] == "standard") & ~texted["state_known"]]
    rows += _rows(unk, "plate", "unknown_state_code", "warning", lambda r: f"state='{r.state}' in '{r.text}'")
    a, b = TEXT_LEN_RANGE
    odd_len = texted[(texted["n_chars"] < a) | (texted["n_chars"] > b)]
    rows += _rows(
        odd_len, "plate", "text_length_outlier", "warning", lambda r: f"{r.n_chars} chars '{r.text}'"
    )
    known = plates[(plates["layout_source"] == "annotation") & (plates["layout"] != plates["layout_ar_pred"])]
    rows += _rows(
        known,
        "plate",
        "layout_vs_geometry_mismatch",
        "info",
        lambda r: f"label={r.layout} AR={r.aspect_ratio:.2f}",
    )
    rows += _overlapping_boxes(plates, "plate", "duplicate_plate_box")
    return rows


def vehicle_checks(vehicles: pd.DataFrame) -> list[dict]:
    """Geometry and duplicate/conflicting-class checks for vehicle boxes."""
    rows: list[dict] = []
    if vehicles.empty:
        return rows
    rows += _rows(vehicles[vehicles["degenerate"]], "vehicle", "degenerate_box", "error", "w or h < 1px")
    rows += _rows(
        vehicles[~vehicles["inside_image"]], "vehicle", "box_outside_image", "error", "box exceeds image"
    )
    tiny = vehicles[(vehicles["box_w"] < VEHICLE_MIN_SIDE_PX) | (vehicles["box_h"] < VEHICLE_MIN_SIDE_PX)]
    rows += _rows(
        tiny,
        "vehicle",
        "vehicle_too_small",
        "info",
        lambda r: f"{r.box_w:.0f}x{r.box_h:.0f}px {r.category}",
    )
    rows += _overlapping_boxes(vehicles, "vehicle", "duplicate_vehicle_box", class_col="category")
    return rows


def _overlapping_boxes(df: pd.DataFrame, obj: str, kind: str, class_col: str | None = None) -> list[dict]:
    """Pairs of boxes within one image with IoU >= ``DUP_IOU``."""
    rows = []
    for uid, grp in df.groupby("uid"):
        if len(grp) < 2:
            continue
        boxes = grp[["x_min", "y_min", "x_max", "y_max"]].to_numpy(float)
        for i, j in itertools.combinations(range(len(boxes)), 2):
            iou = box_iou(boxes[i], boxes[j])
            if iou < DUP_IOU:
                continue
            ci = grp.iloc[i][class_col] if class_col else ""
            cj = grp.iloc[j][class_col] if class_col else ""
            conflict = class_col is not None and ci != cj
            rows.append(
                {
                    "source": grp.iloc[i]["source"],
                    "uid": uid,
                    "object": obj,
                    "index": i,
                    "kind": "class_conflict_box" if conflict else kind,
                    "severity": "warning",
                    "detail": f"IoU={iou:.2f}" + (f" {ci} vs {cj}" if conflict else ""),
                }
            )
    return rows


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two ``[x0, y0, x1, y1]`` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def find_anomalies(tables: EdaTables) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every check. Returns ``(anomalies, near_duplicate_pairs)``."""
    dups = near_duplicates(tables.images) if not tables.images.empty else pd.DataFrame()
    rows = (
        image_checks(tables.images)
        + (duplicate_rows(dups) if not dups.empty else [])
        + plate_checks(tables.plates)
        + vehicle_checks(tables.vehicles)
    )
    return pd.DataFrame(rows, columns=COLUMNS), dups
