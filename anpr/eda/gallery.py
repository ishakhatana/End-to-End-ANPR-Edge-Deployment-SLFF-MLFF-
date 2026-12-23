"""Galleries of unique / challenging samples for the report."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from anpr.eda.plots import LAYOUT_COLORS, SERIES, _save  # noqa: E402

CROP_MARGIN = 0.15


def plate_crop(path: str, row: pd.Series, margin: float = CROP_MARGIN) -> np.ndarray | None:
    """RGB crop around a plate box with a relative margin."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    mx, my = row.box_w * margin, row.box_h * margin
    x0, y0 = int(max(row.x_min - mx, 0)), int(max(row.y_min - my, 0))
    x1, y1 = int(min(row.x_max + mx, w)), int(min(row.y_max + my, h))
    if x1 <= x0 or y1 <= y0:
        return None
    return cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)


def plate_gallery(
    plates: pd.DataFrame, images: pd.DataFrame, title: str, out: Path, n: int = 12, cols: int = 4
) -> Path | None:
    """Grid of plate crops captioned with GT text, layout and size."""
    if plates.empty:
        return None
    paths = images.set_index("uid")["path"]
    sel = plates.head(n)
    rows = int(np.ceil(len(sel) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 1.9))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), sel.iterrows(), strict=False):
        crop = plate_crop(paths[r.uid], r)
        if crop is None:
            continue
        ax.imshow(crop)
        ax.set_title(
            f"{r.text or '<no text>'}\n{r.layout} | {r.box_w:.0f}x{r.box_h:.0f}px | {r.light}",
            fontsize=7.5,
            color=LAYOUT_COLORS.get(r.layout, "#191919"),
        )
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    return _save(fig, out)


def scene_gallery(
    vehicles: pd.DataFrame, images: pd.DataFrame, title: str, out: Path, uids: list[str]
) -> Path | None:
    """Full frames with vehicle boxes coloured by canonical class."""
    if not uids:
        return None
    cats = sorted(vehicles.category.unique())
    color = {c: SERIES[i % len(SERIES)] for i, c in enumerate(cats)}
    paths = images.set_index("uid")["path"]
    fig, axes = plt.subplots(1, len(uids), figsize=(5.2 * len(uids), 3.4))
    for ax, uid in zip(np.atleast_1d(axes), uids, strict=False):
        img = cv2.imread(paths[uid], cv2.IMREAD_COLOR)
        ax.axis("off")
        if img is None:
            continue
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        boxes = vehicles[vehicles.uid == uid]
        for _, b in boxes.iterrows():
            ax.add_patch(
                plt.Rectangle(
                    (b.x_min, b.y_min),
                    b.box_w,
                    b.box_h,
                    fill=False,
                    edgecolor=color[b.category],
                    linewidth=0.9,
                )
            )
        ax.set_title(f"{len(boxes)} vehicles", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color[c]) for c in cats]
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, cats, loc="lower center", ncol=len(cats), fontsize=8, frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def audit_gallery(
    audit_rows: list[dict[str, str]],
    plates: pd.DataFrame,
    images: pd.DataFrame,
    inferred: str,
    out: Path,
    cols: int = 8,
) -> Path | None:
    """Contact sheet of every manually audited plate whose layout was inferred as ``inferred``.

    Each crop is captioned with its index in ``data_audits/layout_audit.csv``
    (row number, header = 0) and the audited label, coloured green when the
    aspect-ratio rule agreed with the human audit and red when it did not.
    This is how the audit can be re-checked visually on any machine that has
    downloaded the data (the images themselves are never committed).
    """
    rows = [(i + 1, r) for i, r in enumerate(audit_rows) if r["inferred_layout"] == inferred]
    if not rows:
        return None
    paths = images.set_index("uid")["path"]
    by_key = plates.set_index(["uid", "plate_idx"])
    n_rows = int(np.ceil(len(rows) / cols))
    fig, axes = plt.subplots(n_rows, cols, figsize=(cols * 2.1, n_rows * 1.55))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    correct = 0
    for ax, (line_no, r) in zip(np.atleast_1d(axes).ravel(), rows, strict=False):
        key = (r["uid"], int(r["plate_idx"]))
        if key not in by_key.index or r["uid"] not in paths:
            ax.set_title(f"#{line_no} missing", fontsize=7)
            continue
        crop = plate_crop(paths[r["uid"]], by_key.loc[key])
        if crop is not None:
            ax.imshow(crop)
        ok = r["audited_layout"] == inferred
        correct += ok
        colour = "#008a17" if ok else ("#9c9c9c" if r["audited_layout"] == "unclear" else "#ec4647")
        ax.set_title(f"#{line_no}  audit: {r['audited_layout']}", fontsize=7, color=colour)
    judged = sum(r["audited_layout"] != "unclear" for _, r in rows)
    fig.suptitle(
        f"Layout audit - plates the aspect-ratio rule called '{inferred}': {correct}/{judged} confirmed "
        "(green = rule right, red = rule wrong, grey = unclear; #n = row in layout_audit.csv)",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    return _save(fig, out)
