"""Failure clustering for the end-to-end evaluation.

Every labelled plate that the pipeline does not read exactly is described on
two independent axes, both computed from measurements (box overlap, the edit
script, the plate grammar, plate height, sharpness, glare), never from manual
tags, so the clustering is reproducible:

* **What went wrong - one cluster per failure.** The first rule below that
  holds. The order follows the pipeline: a plate the detector missed is a
  detection failure, whatever else is true of it.
* **Under which image conditions - flags.** ``small`` (< 24 px tall),
  ``blurred`` (sharpness in the lowest 20% of validation plates) and
  ``night_glare`` (night image or >= 5% saturated pixels). Crossing the two
  axes shows, for example, whether look-alike swaps come from blurred plates.

Clusters, in rule order:

1. ``missed_plate`` - no predicted plate overlaps it (IoU < 0.3).
2. ``loose_box`` - best overlap 0.3-0.5: found, but boxed too badly to match.
3. ``label_noise`` - the *reference* breaks the Indian plate grammar, the read does not.
4. ``two_line_mapping`` - two-line plate whose read swaps the lines, drops a
   line, or gets one line almost entirely wrong while the other is right.
5. ``edge_truncation`` - only leading / trailing characters are missing
   (the crop clips the plate edge).
6. ``repeated_char_collapse`` - only deletions of a character that equals its
   neighbour ("11" read as "1"): the CTC failure mode for doubled characters.
7. ``confusable_chars`` - every error is a letter<->digit swap inside a
   look-alike group (0/O/D/Q, 8/B, 1/I, 5/S, 2/Z, 6/G, 7/T, 4/A).
8. ``same_class_swap`` - every error (at most 2) swaps a digit for another
   digit or a letter for another letter (5/6, 8/9, N/H, W/N): the plate
   grammar cannot detect these.
9. ``multi_error`` - anything else: mixed substitutions, insertions and
   deletions (stylised or decorated plates, occlusion, dirt, small or blurred
   plates).

Besides the primary cluster, every plate (failed or not) gets the boolean
*conditions* (small, blurred, night/glare, two-line, invalid reference), so
the report can show how much each condition raises the failure rate.

Usage::

    python -m anpr.eval.failures --e2e reports/e2e/whole --out reports/failures
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from anpr.data.plate_text import BH_RE, STANDARD_RE, confusable_group
from anpr.eval.metrics import edit_distance, edit_ops

logger = logging.getLogger("anpr.eval.failures")

CLUSTERS = (
    "missed_plate",
    "loose_box",
    "label_noise",
    "two_line_mapping",
    "edge_truncation",
    "repeated_char_collapse",
    "confusable_chars",
    "same_class_swap",
    "multi_error",
)
CONDITIONS = ("small", "blurred", "night_glare")
SMALL_PX = 24.0
BLUR_QUANTILE = 0.20
GLARE_FRACTION = 0.05


def two_line_split(text: str) -> tuple[str, str] | None:
    """Split a plate into its usual (top, bottom) lines, if it follows a known format.

    Standard plates stack ``state + RTO`` over ``series + number``
    (``KA01`` / ``AB1234``); BH-series plates stack ``yy + BH`` over
    ``number + series``.
    """
    if m := STANDARD_RE.match(text):
        return m["state"] + m["rto"], m["series"] + m["num"]
    if m := BH_RE.match(text):
        return m["year"] + "BH", m["num"] + m["series"]
    return None


def two_line_error(pred: str, ref: str) -> str | None:
    """Name the line-level error on a two-line plate, or ``None`` if there is none.

    ``line_swap``: bottom line read before the top line. ``line_dropped``:
    the read is (almost) just one of the lines. ``line_garbled``: one line is
    read almost entirely wrong (>= half its characters) while the other is right.
    """
    split = two_line_split(ref)
    if split is None or pred == ref:
        return None
    top, bottom = split
    if pred == bottom + top:
        return "line_swap"
    if len(pred) <= max(len(top), len(bottom)) + 1 and (
        edit_distance(pred, top) <= 1 or edit_distance(pred, bottom) <= 1
    ):
        return "line_dropped"
    # Errors per line: walk the edit script, attributing each op to the reference line it touches.
    errors = [0, 0]
    pos = 0
    for op, r, _ in edit_ops(pred, ref):
        line = 0 if pos < len(top) else 1
        if op != "match":
            errors[line] += 1
        if r:
            pos += 1
    lengths = (len(top), len(bottom))
    for k in (0, 1):
        if errors[k] >= max(2, lengths[k] / 2) and errors[1 - k] == 0:
            return "line_garbled"
    return None


def is_edge_truncation(pred: str, ref: str) -> bool:
    """Check whether the read is the reference with only leading and/or trailing characters missing."""
    return bool(pred) and len(pred) < len(ref) and pred in ref


def _errors(pred: str, ref: str) -> list[tuple[str, str, str]]:
    return [o for o in edit_ops(pred, ref) if o[0] != "match"]


def is_repeated_char_collapse(pred: str, ref: str) -> bool:
    """Check whether the only errors are lost copies of a doubled character ("11" -> "1")."""
    if len(pred) >= len(ref):
        return False
    # Every deletion must remove a character whose neighbour in the reference is the same character.
    i = 0
    for op, r, _ in edit_ops(pred, ref):
        if op == "del" and not ((i > 0 and ref[i - 1] == r) or (i + 1 < len(ref) and ref[i + 1] == r)):
            return False
        if op in ("sub", "ins"):
            return False
        if r:
            i += 1
    return True


def is_same_class_swap(pred: str, ref: str, max_errors: int = 2) -> bool:
    """Check whether every error (at most ``max_errors``) swaps digit for digit or letter for letter."""
    ops = _errors(pred, ref)
    return 0 < len(ops) <= max_errors and all(op == "sub" and r.isdigit() == p.isdigit() for op, r, p in ops)


def is_confusable_only(pred: str, ref: str) -> bool:
    """Check whether every error is a substitution within one look-alike group."""
    ops = [o for o in edit_ops(pred, ref) if o[0] != "match"]
    return bool(ops) and all(
        op == "sub" and (g := confusable_group(r)) is not None and p in g for op, r, p in ops
    )


def glare_fraction(img_bgr: np.ndarray) -> float:
    """Share of near-saturated pixels (V >= 250 in HSV)."""
    v = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[..., 2]
    return float((v >= 250).mean())


def assign_cluster(row: pd.Series) -> str:
    """Primary failure cluster of one non-exact plate: the first rule that holds (module docstring)."""
    pred, ref = str(row.read or ""), str(row.ref)
    rules = (
        ("missed_plate", lambda: row.best_iou < 0.3),
        ("loose_box", lambda: not row.detected),
        ("label_noise", lambda: not row.ref_valid and row.valid),
        ("two_line_mapping", lambda: row.layout == "two_line" and two_line_error(pred, ref) is not None),
        ("edge_truncation", lambda: is_edge_truncation(pred, ref)),
        ("repeated_char_collapse", lambda: is_repeated_char_collapse(pred, ref)),
        ("confusable_chars", lambda: is_confusable_only(pred, ref)),
        ("same_class_swap", lambda: is_same_class_swap(pred, ref)),
    )
    return next((name for name, holds in rules if holds()), "multi_error")


def add_condition_flags(df: pd.DataFrame, blur_threshold: float) -> pd.DataFrame:
    """Add the image-condition flags (``small``, ``blurred``, ``night_glare``)."""
    df["small"] = df.box_h < SMALL_PX
    df["blurred"] = df.sharpness < blur_threshold
    df["night_glare"] = (df.light == "night") | (df.glare >= GLARE_FRACTION)
    return df


def char_confusions(df: pd.DataFrame) -> pd.DataFrame:
    """Count reference -> predicted character substitutions over detected plates."""
    pairs: Counter[tuple[str, str]] = Counter()
    for pred, ref in zip(df.read.fillna(""), df.ref, strict=True):
        for op, r, p in edit_ops(pred, ref):
            if op == "sub":
                pairs[(r, p)] += 1
            elif op == "del":
                pairs[(r, "<missing>")] += 1
            elif op == "ins":
                pairs[("<extra>", p)] += 1
    rows = [
        {"ref": r, "pred": p, "count": c, "confusable": bool((g := confusable_group(r)) and p in g)}
        for (r, p), c in pairs.most_common()
    ]
    return pd.DataFrame(rows)


def load_inputs(e2e_dir: Path, eda_plates: Path, ocr_oracle: Path, cache_index: Path) -> pd.DataFrame:
    """Join end-to-end rows with EDA attributes, the OCR-on-GT-crop result and crop glare."""
    df = pd.read_csv(
        e2e_dir / "plates.csv", dtype={"ref": str, "read": str, "raw": str}, keep_default_na=False
    )
    df = df[df.has_text].copy()
    eda = pd.read_csv(
        eda_plates, usecols=["uid", "plate_idx", "crop_sharpness", "valid_format", "vehicle_group"]
    )
    df = df.merge(eda, on=["uid", "plate_idx"], how="left")
    df["sharpness"] = df.crop_sharpness.fillna(df.crop_sharpness.median())
    df["ref_valid"] = df.valid_format.fillna(True).astype(bool)
    oracle = pd.read_csv(ocr_oracle, dtype={"repaired": str}, keep_default_na=False)
    oracle = oracle.rename(columns={"repaired": "oracle_read"})[["uid", "plate_idx", "oracle_read"]]
    df = df.merge(oracle, on=["uid", "plate_idx"], how="left")
    df["oracle_exact"] = df.oracle_read == df.ref
    index = pd.read_csv(cache_index)[["uid", "plate_idx", "crop"]]
    df = df.merge(index, on=["uid", "plate_idx"], how="left")
    glare = []
    for crop in df.crop:
        img = cv2.imread(str(cache_index.parent / crop)) if isinstance(crop, str) else None
        glare.append(glare_fraction(img) if img is not None else 0.0)
    df["glare"] = glare
    return df


def condition_table(df: pd.DataFrame) -> pd.DataFrame:
    """Failure rate with and without each condition (how much each one hurts)."""
    conditions = {
        "small (<24 px)": df.small,
        "blurred (lowest 20%)": df.blurred,
        "night or glare": df.night_glare,
        "two-line": df.layout == "two_line",
        "reference breaks grammar": ~df.ref_valid,
    }
    fail = ~df.exact
    rows = []
    for name, mask in conditions.items():
        rows.append(
            {
                "condition": name,
                "plates_with": int(mask.sum()),
                "failure_rate_with": round(float(fail[mask].mean()), 3) if mask.any() else float("nan"),
                "failure_rate_without": round(float(fail[~mask].mean()), 3),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--e2e", type=Path, default=Path("reports/e2e/whole"))
    parser.add_argument("--eda-plates", type=Path, default=Path("reports/eda/tables/plates.csv"))
    parser.add_argument("--ocr-oracle", type=Path, default=Path("reports/ocr_eval/baseline/predictions.csv"))
    parser.add_argument("--cache-index", type=Path, default=Path("datasets/_cache/ocr_crops/index.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/failures"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    df = load_inputs(args.e2e, args.eda_plates, args.ocr_oracle, args.cache_index)
    blur_threshold = float(df.sharpness.quantile(BLUR_QUANTILE))
    df = add_condition_flags(df, blur_threshold)
    fails = df[~df.exact].copy()
    fails["cluster"] = [assign_cluster(r) for r in fails.itertuples()]
    fails["two_line_error"] = [
        two_line_error(str(r.read), str(r.ref)) if r.layout == "two_line" else None
        for r in fails.itertuples()
    ]
    # Which stage caused it: the OCR also fails on the hand-labelled crop -> OCR; else the detector's crop.
    fails["stage"] = np.where(
        fails.best_iou < 0.5, "detection", np.where(fails.oracle_exact, "crop_from_detector", "ocr")
    )
    args.out.mkdir(parents=True, exist_ok=True)
    fails.to_csv(args.out / "failures.csv", index=False)
    n = len(df)
    clusters = (
        fails.groupby("cluster")
        .agg(
            plates=("uid", "size"),
            ocr_right_on_gt_crop=("oracle_exact", "sum"),
            median_ed=("ed", "median"),
            small=("small", "sum"),
            blurred=("blurred", "sum"),
            night_glare=("night_glare", "sum"),
        )
        .reindex(CLUSTERS)
        .fillna(0)
        .reset_index()
    )
    clusters["share_of_failures"] = (clusters.plates / max(len(fails), 1)).round(3)
    clusters["exact_match_headroom_pt"] = (100 * clusters.plates / n).round(1)
    clusters.to_csv(args.out / "clusters.csv", index=False)
    confusions = char_confusions(fails[fails.detected])
    confusions.to_csv(args.out / "char_confusions.csv", index=False)
    conditions = condition_table(df)
    clean = df.ref_valid & ~df.small & ~df.blurred
    conditions.to_csv(args.out / "conditions.csv", index=False)
    summary = {
        "plates": n,
        "failures": len(fails),
        "blur_threshold_laplacian_var": round(blur_threshold, 1),
        "clusters": clusters.to_dict(orient="records"),
        "stage": fails.stage.value_counts().to_dict(),
        "two_line_errors": fails.two_line_error.value_counts().to_dict(),
        "confusable_share_of_substitutions": round(
            float(confusions[confusions.confusable]["count"].sum())
            / max(
                int(
                    confusions[~confusions.ref.isin(["<extra>"]) & (confusions.pred != "<missing>")][
                        "count"
                    ].sum()
                ),
                1,
            ),
            3,
        ),
        "conditions": conditions.to_dict(orient="records"),
        # Closest slice to the "standard plate, visible to the eye" wording of toll tenders.
        "clean_standard_plates": {
            "rule": "reference passes the plate grammar, plate >= 24 px tall, not in the blurred 20%",
            "plates": int(clean.sum()),
            "exact": round(float(df.exact[clean].mean()), 3) if clean.any() else None,
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    logger.info("clusters:\n%s", clusters.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
