"""Summary statistics and the layout-threshold calibration."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from anpr.data.plate_text import ALPHABET


@dataclass(frozen=True)
class LayoutCalibration:
    """Best aspect-ratio threshold for single- vs two-line, on labelled plates."""

    threshold: float
    balanced_accuracy: float
    plateau: tuple[float, float]  # range of thresholds achieving the best score
    n_labelled: int
    confusion: dict[str, int]  # keys: tp_two, fn_two, tp_single, fn_single


def calibrate_layout_threshold(
    plates: pd.DataFrame, grid: np.ndarray | None = None
) -> LayoutCalibration | None:
    """Sweep AR thresholds on plates whose layout was *annotated*.

    Balanced accuracy is used because the calibration source (trucks) is
    ~70% two-line; plain accuracy would favour always predicting two-line.
    """
    lab = plates[(plates["layout_source"] == "annotation") & plates["aspect_ratio"].notna()]
    lab = lab[lab["layout"].isin(["single_line", "two_line"])]
    if lab.empty or lab["layout"].nunique() < 2:
        return None
    grid = grid if grid is not None else np.round(np.arange(1.5, 4.51, 0.05), 2)
    is_two = (lab["layout"] == "two_line").to_numpy()
    ar = lab["aspect_ratio"].to_numpy()
    scores = []
    for t in grid:
        pred_two = ar < t
        tpr_two = (pred_two & is_two).sum() / max(is_two.sum(), 1)
        tpr_single = (~pred_two & ~is_two).sum() / max((~is_two).sum(), 1)
        scores.append(float((tpr_two + tpr_single) / 2))
    scores_arr = np.array(scores)
    best_idx = np.flatnonzero(np.isclose(scores_arr, scores_arr.max()))
    # Several thresholds can tie (a clean gap between the classes); take the
    # middle of the tied plateau - the max-margin choice, most robust to the
    # AR shrinkage caused by perspective in deployment.
    lo, hi = float(grid[best_idx[0]]), float(grid[best_idx[-1]])
    t = round((lo + hi) / 2, 2)
    pred_two = ar < t
    return LayoutCalibration(
        threshold=t,
        balanced_accuracy=float(scores_arr.max()),
        plateau=(lo, hi),
        n_labelled=len(lab),
        confusion={
            "tp_two": int((pred_two & is_two).sum()),
            "fn_two": int((~pred_two & is_two).sum()),
            "tp_single": int((~pred_two & ~is_two).sum()),
            "fn_single": int((pred_two & ~is_two).sum()),
        },
    )


def character_frequencies(texts: pd.Series) -> pd.Series:
    """Count of each ``0-9A-Z`` character across all transcriptions."""
    counts = Counter("".join(texts.dropna()))
    return pd.Series({c: counts.get(c, 0) for c in ALPHABET}, name="count")


def positional_class_matrix(texts: pd.Series, max_len: int = 11) -> pd.DataFrame:
    """Share of digits per character position (reveals the plate grammar)."""
    rows = []
    for pos in range(max_len):
        chars = [t[pos] for t in texts.dropna() if len(t) > pos]
        if not chars:
            continue
        rows.append(
            {
                "position": pos,
                "n": len(chars),
                "digit_share": sum(c.isdigit() for c in chars) / len(chars),
            }
        )
    return pd.DataFrame(rows)


def overview(tables_images: pd.DataFrame, plates: pd.DataFrame, vehicles: pd.DataFrame) -> pd.DataFrame:
    """One row per (source, split) with the headline counts."""
    img = tables_images.groupby(["source", "split"]).size().rename("images")
    parts = [img]
    if not plates.empty:
        parts.append(plates.groupby(["source", "split"]).size().rename("plates"))
        parts.append(
            plates[plates["layout"] == "two_line"]
            .groupby(["source", "split"])
            .size()
            .rename("two_line_plates")
        )
        parts.append(
            plates[plates["has_text"]].groupby(["source", "split"]).size().rename("plates_with_text")
        )
    if not vehicles.empty:
        parts.append(vehicles.groupby(["source", "split"]).size().rename("vehicles"))
    out = pd.concat(parts, axis=1).fillna(0).astype(int).reset_index()
    return out


def percentiles(series: pd.Series, qs: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)) -> dict[str, float]:
    """Named percentiles of a numeric series (empty dict if no data)."""
    s = series.dropna()
    if s.empty:
        return {}
    return {f"p{int(q * 100)}": float(s.quantile(q)) for q in qs}


# HSRP geometry (MoRTH): character height ~65 mm on all plates. Plate heights:
# single-line rear car plate 120 mm, two-line plates ~200 mm. So a character
# occupies ~54% of a single-line plate's height and ~33% of a two-line plate's.
CHAR_HEIGHT_FRACTION = {"single_line": 0.54, "two_line": 0.33, "unknown": 0.43}


def estimated_char_height(box_h: pd.Series, layout: pd.Series) -> pd.Series:
    """Estimate per-character pixel height from plate height and layout."""
    return box_h * layout.map(CHAR_HEIGHT_FRACTION).fillna(CHAR_HEIGHT_FRACTION["unknown"])


# Physical widths (mm) used to project a plate onto a detected vehicle box.
# plate_w / vehicle_w and plate aspect ratio per canonical class - rough,
# documented assumptions (rear view; side/oblique views overestimate width).
PLATE_PROJECTION = {
    "car": (500 / 1700, 500 / 120),
    "van_lcv": (340 / 1800, 340 / 200),
    "truck": (340 / 2500, 340 / 200),
    "bus": (340 / 2600, 340 / 200),
    "three_wheeler": (285 / 1300, 285 / 200),
    "two_wheeler": (285 / 700, 285 / 200),
}


def projected_plate_height(vehicles: pd.DataFrame) -> pd.Series:
    """Rough plate pixel height implied by each vehicle box width (NaN if no rule)."""
    ratio = vehicles["category"].map(lambda c: PLATE_PROJECTION.get(c, (np.nan, np.nan))[0])
    ar = vehicles["category"].map(lambda c: PLATE_PROJECTION.get(c, (np.nan, np.nan))[1])
    return vehicles["box_w"] * ratio / ar
