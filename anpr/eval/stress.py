"""Controlled stress tests of the OCR for MLFF conditions the data barely covers.

The validation set has few plates that are tiny, motion-blurred, seen at a
steep angle or partly hidden, so those conditions are *simulated* on the
validation plates that are clean to start with (at least 40 px tall), one
condition at a time, at increasing strength. Each level is scored with the
same OCR and grammar repair as the pipeline. This isolates one cause per
curve, which real data mixes together.

* ``resolution`` - plate height after downscaling, 8-32 px (then resized
  as usual). MLFF plates are ~12 px tall at 1080p (Task 1, Finding 3).
* ``motion_blur`` - horizontal blur length as % of plate width. At 100 km/h
  a car moves 2.8 cm per ms of exposure, ~5.6% of a 50 cm plate.
* ``yaw`` - perspective, one side shortened as if seen from the side,
  0-60 degrees: side lanes of a gantry see plates at an angle.
* ``occlusion`` - share of plate width hidden from the left (a tailgating
  vehicle, a tow bar).

Usage::

    python -m anpr.eval.stress --out reports/stress
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from anpr.data.plate_text import repair
from anpr.eval.metrics import score
from anpr.models.export import load_ocr
from anpr.models.ocr import to_tensor
from anpr.train.ocr_data import PlateCropDataset, read_index

logger = logging.getLogger("anpr.eval.stress")

MS_PER_PERCENT = 1 / 5.6  # at 100 km/h: 2.78 cm per ms over a 50 cm plate = 5.6% of plate width per ms


def downscale(img: np.ndarray, plate_h: float) -> np.ndarray:
    """Shrink so the plate is ``plate_h`` px tall, then enlarge back (detail is lost, size is kept)."""
    h, w = img.shape[:2]
    f = min(plate_h / (h / 1.1), 1.0)  # crops carry a 5% margin on each side
    small = cv2.resize(img, (max(int(w * f), 2), max(int(h * f), 2)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def motion_blur(img: np.ndarray, percent_of_width: float) -> np.ndarray:
    """Horizontal box blur whose length is a share of the plate width."""
    k = int(round(img.shape[1] / 1.1 * percent_of_width / 100))
    if k < 2:
        return img
    kernel = np.full((1, k), 1.0 / k, dtype=np.float32)
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def yaw(img: np.ndarray, degrees: float) -> np.ndarray:
    """Perspective view from the side: width shrinks by cos(angle) and the far edge gets shorter."""
    if degrees <= 0:
        return img
    h, w = img.shape[:2]
    a = math.radians(degrees)
    new_w = w * math.cos(a)
    shrink = 0.5 * h * (1 - 1 / (1 + 0.35 * math.sin(a)))  # far edge shorter, a mild keystone
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    x0 = (w - new_w) / 2
    dst = np.array([[x0, 0], [x0 + new_w, shrink], [x0 + new_w, h - shrink], [x0, h]], dtype=np.float32)
    return cv2.warpPerspective(
        img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE
    )


def occlude(img: np.ndarray, percent_of_width: float) -> np.ndarray:
    """Hide the left part of the plate behind a dark bar."""
    out = img.copy()
    k = int(round(img.shape[1] * percent_of_width / 100))
    out[:, :k] = 30
    return out


TESTS: dict[str, tuple[Callable[[np.ndarray, float], np.ndarray], list[float], str]] = {
    "resolution": (downscale, [48, 32, 24, 20, 16, 12, 10, 8], "plate height (px)"),
    "motion_blur": (motion_blur, [0, 3, 6, 11, 17, 22, 33], "blur length (% of plate width)"),
    "yaw": (yaw, [0, 15, 30, 45, 60], "view angle (degrees)"),
    "occlusion": (occlude, [0, 5, 10, 20, 30], "plate width hidden (%)"),
}


def run(checkpoint: Path, cache_dir: Path, min_height: float = 40.0) -> pd.DataFrame:
    """Score every test at every level; one row per (test, level)."""
    model = load_ocr(checkpoint)
    rows = [r for r in read_index(cache_dir / "index.csv", "val") if float(r["box_h"]) >= min_height]
    ds = PlateCropDataset(cache_dir, rows, model.cfg.height, model.cfg.width, augment=None)
    crops = [ds.load(i) for i in range(len(ds))]
    refs = [r["text"] for r in rows]
    layouts = [r["layout"] for r in rows]
    logger.info("%d clean validation plates (>= %.0f px tall)", len(rows), min_height)
    out = []
    for name, (fn, levels, unit) in TESTS.items():
        for level in levels:
            batch = torch.stack([to_tensor(fn(c, level), model.cfg.height, model.cfg.width) for c in crops])
            with torch.no_grad():
                raw = model.predict(batch)
            preds = [(fix.text if (fix := repair(p)) else p) for p in raw]
            s = score(preds, refs)
            two = [i for i, lay in enumerate(layouts) if lay == "two_line"]
            s2 = score([preds[i] for i in two], [refs[i] for i in two])
            out.append(
                {
                    "test": name,
                    "level": level,
                    "unit": unit,
                    "n": s.n,
                    "exact": round(s.exact_match, 3),
                    "cer": round(s.cer, 3),
                    "exact_two_line": round(s2.exact_match, 3),
                    "exposure_ms_at_100kmh": (
                        round(level * MS_PER_PERCENT, 1) if name == "motion_blur" else None
                    ),
                }
            )
            logger.info("%s %s: exact %.3f", name, level, s.exact_match)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ocr_fold_ctc_best.pt"))
    parser.add_argument("--cache-dir", type=Path, default=Path("datasets/_cache/ocr_crops"))
    parser.add_argument("--min-height", type=float, default=40.0)
    parser.add_argument("--out", type=Path, default=Path("reports/stress"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    df = run(args.checkpoint, args.cache_dir, args.min_height)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "stress.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(df.to_dict(orient="records"), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
