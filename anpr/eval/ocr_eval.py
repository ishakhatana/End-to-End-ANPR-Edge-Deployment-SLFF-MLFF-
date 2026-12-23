"""Evaluate an OCR checkpoint on the validation plate crops, sliced every useful way.

Usage::

    python -m anpr.eval.ocr_eval --checkpoint checkpoints/ocr_fold_ctc_best.pt --out reports/ocr_eval/baseline

Slices: layout (1-line / 2-line), source, **vehicle class** (from
``data_audits/plate_vehicle_class.csv``), lighting, and plate-height bin. For
every slice: exact match and CER, raw and after grammar repair, plus the
off-by-1 / off-by-2 / 3+ edit-distance buckets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

from anpr.data.plate_text import repair
from anpr.eda.plate_vehicle import load as load_vehicle_links
from anpr.eval.metrics import edit_distance, score
from anpr.models.export import load_ocr
from anpr.train.ocr_data import PlateCropDataset, collate, read_index

HEIGHT_BINS = [0, 16, 24, 40, 80, 10_000]
HEIGHT_LABELS = ["<16px", "16-24px", "24-40px", "40-80px", ">=80px"]


def predict(checkpoint: Path, cache_dir: Path, split: str = "val", batch: int = 64) -> pd.DataFrame:
    """One row per validation plate: reference, raw and repaired prediction, metadata."""
    model = load_ocr(checkpoint)
    rows = read_index(cache_dir / "index.csv", split)
    ds = PlateCropDataset(cache_dir, rows, model.cfg.height, model.cfg.width, augment=None)
    preds: list[str] = []
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            b = collate([ds[j] for j in range(i, min(i + batch, len(ds)))])
            preds += model.predict(b["images"])
    df = pd.DataFrame(rows)
    df["raw"] = preds
    df["repaired"] = [(fix.text if (fix := repair(p)) else p) for p in preds]
    links = load_vehicle_links()
    df["vehicle_class"] = [links.get((r.uid, int(r.plate_idx)), "unlinked") for r in df.itertuples()]
    df["height_bin"] = pd.cut(df.box_h.astype(float), HEIGHT_BINS, labels=HEIGHT_LABELS, right=False).astype(
        str
    )
    df["ed"] = [edit_distance(p, t) for p, t in zip(df.repaired, df.text, strict=True)]
    return df


def slice_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Metrics per value of column ``by``."""
    out = []
    for key, g in df.groupby(by):
        raw, fixed = score(list(g.raw), list(g.text)), score(list(g.repaired), list(g.text))
        out.append(
            {
                by: key,
                "n": len(g),
                "exact_raw": round(raw.exact_match, 3),
                "exact": round(fixed.exact_match, 3),
                "cer": round(fixed.cer, 3),
                "off_by_1": round(fixed.edit_buckets["1"], 3),
                "off_by_2": round(fixed.edit_buckets["2"], 3),
                "off_by_3plus": round(fixed.edit_buckets["3+"], 3),
            }
        )
    return pd.DataFrame(out).sort_values("n", ascending=False)


def evaluate(checkpoint: Path, cache_dir: Path, out: Path) -> dict[str, object]:
    """Write predictions and per-slice tables; return a summary."""
    out.mkdir(parents=True, exist_ok=True)
    df = predict(checkpoint, cache_dir)
    df.to_csv(out / "predictions.csv", index=False)
    summary: dict[str, object] = {
        "checkpoint": str(checkpoint),
        "overall": slice_table(df.assign(all="all"), "all").iloc[0].to_dict(),
    }
    for by in ("layout", "source", "vehicle_class", "light", "height_bin"):
        t = slice_table(df, by)
        t.to_csv(out / f"by_{by}.csv", index=False)
        summary[by] = t.to_dict(orient="records")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Evaluate an OCR checkpoint on validation plate crops.")
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ocr_fold_ctc_best.pt"))
    ap.add_argument("--cache-dir", type=Path, default=Path("datasets/_cache/ocr_crops"))
    ap.add_argument("--out", type=Path, default=Path("reports/ocr_eval/baseline"))
    ap.add_argument(
        "--data-root", type=Path, default=Path("datasets"), help="used to build a missing crop cache"
    )
    args = ap.parse_args(argv)
    if not (args.cache_dir / "index.csv").is_file():
        from anpr.data.registry import load_all
        from anpr.train.ocr_data import build_crop_cache

        build_crop_cache(load_all(args.data_root), args.cache_dir)
    s = evaluate(args.checkpoint, args.cache_dir, args.out)
    print(json.dumps({k: s[k] for k in ("overall", "layout", "vehicle_class")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
