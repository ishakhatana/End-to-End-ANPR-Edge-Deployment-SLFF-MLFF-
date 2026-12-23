"""Render one reference image per anomaly kind into docs/assets/eda/anomalies/.

Run after the EDA (needs the downloaded data and ``reports/eda/tables``)::

    python scripts/make_anomaly_examples.py

Same licensing rules as ``make_finding_examples.py``: boxes are drawn only on
UVH-26 (CC BY) and Witvix (CC BY-NC) images; crops from the CC BY-NC-ND
sources are shown unmodified with annotation outside the picture.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_finding_examples import (  # noqa: E402
    RED,
    TEXT,
    images,
    panel,
    plate_row,
    read_rgb,
    vehicles,
)

OUT = ROOT / "docs/assets/eda/anomalies"
anomalies = pd.read_csv(ROOT / "reports/eda/tables/anomalies.csv")
DRAWABLE = ("uvh26", "witvix_trucks")  # licences that allow drawing on the image


def save(fig: plt.Figure, kind: str) -> None:
    """Save the reference figure for one anomaly kind."""
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{kind}.png", dpi=100, facecolor="white")
    plt.close(fig)
    print("wrote", kind)


def first(kind: str, prefer: str | None = None) -> pd.Series:
    """First anomaly row of ``kind`` (optionally from the ``prefer`` source)."""
    rows = anomalies[anomalies.kind == kind]
    if prefer is not None and (rows.source == prefer).any():
        rows = rows[rows.source == prefer]
    return rows.iloc[0]


def plate_context(uid: str, idx: int, margin: float = 1.5) -> np.ndarray:
    """Wide unmodified excerpt around a plate (so a small plate is seen in context)."""
    r = plate_row(uid, idx)
    img = read_rgb(uid)
    h, w = img.shape[:2]
    mx, my = r.box_w * margin, r.box_h * margin * 2
    return img[
        int(max(r.y_min - my, 0)) : int(min(r.y_max + my, h)),
        int(max(r.x_min - mx, 0)) : int(min(r.x_max + mx, w)),
    ]


def plate_tight(uid: str, idx: int, pad: float = 0.1) -> np.ndarray:
    """Tight unmodified plate crop, enlarged with nearest-neighbour so real pixels stay visible."""
    r = plate_row(uid, idx)
    img = read_rgb(uid)
    h, w = img.shape[:2]
    px, py = r.box_w * pad, r.box_h * pad
    c = img[
        int(max(r.y_min - py, 0)) : int(min(r.y_max + py, h)),
        int(max(r.x_min - px, 0)) : int(min(r.x_max + px, w)),
    ]
    scale = max(1, int(120 / max(c.shape[0], 1)))
    return cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def plate_example(kind: str, prefer: str | None = None, title: str = "", note: str = "") -> None:
    """Context excerpt + pixel-exact plate crop for a plate-level anomaly."""
    a = first(kind, prefer)
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
    panel(left, plate_context(a.uid, int(a["index"])), title or a.uid.split("/", 1)[1][:45], TEXT, a.source)
    detail = textwrap.fill(f"detail: {a.detail}", 48)
    panel(right, plate_tight(a.uid, int(a["index"])), detail, RED, note or "plate crop (real pixels)")
    save(fig, kind)


def image_pair(kind: str, prefer: str | None = None) -> None:
    """Both images of a near-duplicate / leakage pair."""
    a = first(kind, prefer)
    other = a.detail.split("~ ", 1)[1].split(" (", 1)[0]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.6))
    for ax, uid in zip(axes, (a.uid, other), strict=True):
        split = images.loc[uid, "split"]
        panel(
            ax,
            read_rgb(uid),
            uid.split("/", 1)[1][:40],
            RED if kind == "split_leakage" else TEXT,
            f"split: {split}",
        )
    fig.suptitle(f"{kind}: {a.detail}", x=0.01, ha="left", fontsize=10, fontweight="bold")
    save(fig, kind)


def unreadable() -> None:
    """Text card: there is no picture to show for a file that cannot be decoded."""
    a = first("unreadable_image")
    path = Path(images.loc[a.uid, "path"])
    xml = path.with_suffix(".xml")
    state = f"{path.name}: {'present' if path.is_file() else 'MISSING from the dataset'}"
    fig, ax = plt.subplots(figsize=(8.5, 1.6))
    ax.axis("off")
    ax.text(
        0.01,
        0.5,
        f"{a.uid}\nlabel file {xml.name}: {'present' if xml.is_file() else 'missing'} | {state}\n"
        f"detail: {a.detail} - there is no image to show or train on.",
        fontsize=10,
        va="center",
        color=TEXT,
        family="monospace",
    )
    save(fig, "unreadable_image")


def size_mismatch() -> None:
    """Label boxes drawn at their annotated coordinates on the (narrower) real image."""
    a = first("size_mismatch", "uvh26")
    img = read_rgb(a.uid)
    for _, v in vehicles[vehicles.uid == a.uid].iterrows():
        cv2.rectangle(img, (int(v.x_min), int(v.y_min)), (int(v.x_max), int(v.y_max)), (236, 70, 71), 3)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    panel(ax, img, f"detail: {a.detail}", RED, "red = label boxes; boxes past the right edge are lost")
    save(fig, "size_mismatch")


def very_dark() -> None:
    """Show a whole night image with its brightness."""
    a = first("very_dark")
    fig, ax = plt.subplots(figsize=(5, 3.6))
    panel(ax, read_rgb(a.uid), f"detail: {a.detail} (0 = black, 255 = white)", TEXT, a.uid)
    save(fig, "very_dark")


def extreme_aspect_ratio() -> None:
    """Draw the implausible plate box on a Witvix image."""
    a = first("extreme_aspect_ratio", "witvix_trucks")
    r = plate_row(a.uid, int(a["index"]))
    img = read_rgb(a.uid)
    cv2.rectangle(img, (int(r.x_min), int(r.y_min)), (int(r.x_max), int(r.y_max)), (236, 70, 71), 4)
    pad = int(3 * max(r.box_w, r.box_h))
    h, w = img.shape[:2]
    view = img[
        max(int(r.y_min) - pad, 0) : min(int(r.y_max) + pad, h),
        max(int(r.x_min) - pad, 0) : min(int(r.x_max) + pad, w),
    ]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    panel(
        ax,
        view,
        f"detail: {a.detail} (upright plates: ~1.4-5)",
        RED,
        "box is right - the plate is mounted sideways;\nflagged for a human to confirm",
    )
    save(fig, "extreme_aspect_ratio")


def vehicle_too_small() -> None:
    """Show a tiny vehicle box in a UVH-26 frame with a pixel-exact zoom."""
    a = first("vehicle_too_small")
    v = vehicles[(vehicles.uid == a.uid) & ((vehicles.box_w < 16) | (vehicles.box_h < 16))].iloc[0]
    img = read_rgb(a.uid)
    zoom = img[int(v.y_min) - 20 : int(v.y_max) + 20, int(v.x_min) - 20 : int(v.x_max) + 20].copy()
    cv2.rectangle(
        img, (int(v.x_min) - 6, int(v.y_min) - 6), (int(v.x_max) + 6, int(v.y_max) + 6), (236, 70, 71), 4
    )
    cv2.rectangle(zoom, (20, 20), (20 + int(v.box_w), 20 + int(v.box_h)), (236, 70, 71), 1)
    zoom = cv2.resize(zoom, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 2.8), gridspec_kw={"width_ratios": [2, 1]})
    panel(left, img, a.uid, TEXT, "red = the tiny vehicle")
    panel(right, zoom, f"detail: {a.detail}", RED, "6x zoom, real pixels")
    save(fig, "vehicle_too_small")


def main() -> None:
    """Render every reference image."""
    unreadable()
    size_mismatch()
    image_pair("split_leakage")
    image_pair("near_duplicate", "saisirishan_plates")
    very_dark()
    plate_example(
        "plate_too_small", "saisirishan_plates", note="13 px: characters ~7 px tall, barely legible"
    )
    plate_example("plate_small", "witvix_trucks", note="23 px: readable, but at the edge")
    extreme_aspect_ratio()
    plate_example(
        "missing_text", "datacluster_plates", note="clearly readable (AP29 AN 0074), but never transcribed"
    )
    pick = anomalies[(anomalies.kind == "invalid_format") & anomalies.detail.str.contains("MH038C6247")]
    anomalies.loc[pick.index, "kind"] = "invalid_format_pick"
    plate_example("invalid_format_pick", note="plate reads MH 03 BC 6247: label typed 8 for B")
    (OUT / "invalid_format_pick.png").replace(OUT / "invalid_format.png")
    plate_example("unknown_state_code", note="the plate really reads HD02 NPO: not an Indian state code")
    plate_example("text_length_outlier", note="a temporary registration ('2020 TR'), not a normal plate")
    vehicle_too_small()


if __name__ == "__main__":
    main()
