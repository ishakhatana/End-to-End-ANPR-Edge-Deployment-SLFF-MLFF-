"""Manual layout audit: load, apply, and measure inferred-layout precision.

Sources without a layout field get their layout from the aspect-ratio rule.
A random sample of those plates was inspected by eye and recorded in
``data_audits/layout_audit.csv`` (``uid, plate_idx, inferred_layout,
audited_layout, note``). The audit (a) overrides the inferred label for the
audited plates and (b) gives the precision of the rule on out-of-calibration
data, which the EDA reports.
"""

from __future__ import annotations

import csv
from pathlib import Path

from anpr.data.schema import ImageRecord, LayoutSource, PlateLayout

DEFAULT_AUDIT_FILE = Path(__file__).resolve().parents[2] / "data_audits" / "layout_audit.csv"


def load_layout_audit(path: Path = DEFAULT_AUDIT_FILE) -> list[dict[str, str]]:
    """Read the audit CSV (empty list if absent)."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def apply_layout_audit(records: list[ImageRecord], rows: list[dict[str, str]]) -> int:
    """Override plate layouts with audited labels; returns plates changed."""
    by_key = {(r["uid"], int(r["plate_idx"])): r["audited_layout"] for r in rows}
    changed = 0
    for rec in records:
        for idx, plate in enumerate(rec.plates):
            label = by_key.get((rec.uid, idx))
            if label in (PlateLayout.SINGLE_LINE.value, PlateLayout.TWO_LINE.value):
                plate.layout = PlateLayout(label)
                plate.layout_source = LayoutSource.AUDIT
                changed += 1
    return changed


def audit_precision(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    """Precision of each inferred layout class against the audit (unclear rows excluded)."""
    out: dict[str, dict[str, float]] = {}
    for cls in (PlateLayout.SINGLE_LINE.value, PlateLayout.TWO_LINE.value):
        judged = [r for r in rows if r["inferred_layout"] == cls and r["audited_layout"] != "unclear"]
        correct = sum(r["audited_layout"] == cls for r in judged)
        out[cls] = {
            "n": len(judged),
            "correct": correct,
            "precision": correct / len(judged) if judged else float("nan"),
        }
    return out
