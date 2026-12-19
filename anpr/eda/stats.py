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
    best: LayoutCalibration | None = None
    for t in grid:
        pred_two = ar < t
        tpr_two = (pred_two & is_two).sum() / max(is_two.sum(), 1)
        tpr_single = (~pred_two & ~is_two).sum() / max((~is_two).sum(), 1)
        bacc = float((tpr_two + tpr_single) / 2)
        if best is None or bacc > best.balanced_accuracy:
            best = LayoutCalibration(
                threshold=float(t),
                balanced_accuracy=bacc,
                n_labelled=len(lab),
                confusion={
                    "tp_two": int((pred_two & is_two).sum()),
                    "fn_two": int((~pred_two & is_two).sum()),
                    "tp_single": int((~pred_two & ~is_two).sum()),
                    "fn_single": int((pred_two & ~is_two).sum()),
                },
            )
    return best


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
