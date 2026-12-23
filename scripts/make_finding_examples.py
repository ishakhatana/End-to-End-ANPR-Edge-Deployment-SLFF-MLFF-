"""Render one example figure per Task 1 finding into docs/assets/eda/examples/.

Run after the EDA (needs the downloaded data and ``reports/eda/tables``)::

    python scripts/make_finding_examples.py

Licensing of the excerpts shown (see docs/task1_data_analysis.md, "Image
credits"): UVH-26 is CC BY 4.0 and Witvix is CC BY-NC 4.0, so boxes may be
drawn on those images. The Sai Sirisha N. et al. and DataCluster images are
CC BY-NC-ND 4.0, which allows sharing the material "in whole or in part" for
non-commercial use but not adapted material: those crops are shown
**unmodified** (only scaled for display), with all annotation placed outside
the picture.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anpr.eda.plots import SERIES  # noqa: E402

TABLES = ROOT / "reports/eda/tables"
OUT = ROOT / "docs/assets/eda/examples"
RED, GREEN, GREY, TEXT = "#ec4647", "#008a17", "#666666", "#191919"

plates = pd.read_csv(TABLES / "plates.csv")
images = pd.read_csv(TABLES / "images.csv").set_index("uid")
vehicles = pd.read_csv(TABLES / "vehicles.csv")
dups = pd.read_csv(TABLES / "near_duplicates.csv")


def read_rgb(uid: str) -> np.ndarray:
    """Load a full image as RGB."""
    img = cv2.imread(images.loc[uid, "path"], cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(uid)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def plate_row(uid: str, idx: int = 0) -> pd.Series:
    """Return the plates-table row for one plate."""
    return plates[(plates.uid == uid) & (plates.plate_idx == idx)].iloc[0]


def crop(uid: str, idx: int = 0, margin: float = 0.25) -> np.ndarray:
    """Unmodified excerpt of the image around a plate."""
    r = plate_row(uid, idx)
    img = read_rgb(uid)
    h, w = img.shape[:2]
    mx, my = r.box_w * margin, r.box_h * margin
    return img[
        int(max(r.y_min - my, 0)) : int(min(r.y_max + my, h)),
        int(max(r.x_min - mx, 0)) : int(min(r.x_max + mx, w)),
    ]


def panel(ax: plt.Axes, img: np.ndarray, title: str, color: str = TEXT, sub: str = "") -> None:
    """Show an image with a caption above and an optional note below."""
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#e6e6e6")
    ax.set_title(title, fontsize=9, color=color, loc="left")
    if sub:
        ax.set_xlabel(sub, fontsize=8, color=GREY, loc="left")


def save(fig: plt.Figure, name: str, title: str) -> None:
    """Add a figure title and save."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=110, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def f1_layout() -> None:
    """Annotated layout + aspect ratio: works on trucks, fails in the wild."""
    w = plates[(plates.source == "witvix_trucks") & (plates.light == "day")]
    two = (
        w[w.layout == "two_line"].iloc[(w[w.layout == "two_line"].aspect_ratio - 1.5).abs().argsort()].iloc[0]
    )
    one = (
        w[w.layout == "single_line"]
        .iloc[(w[w.layout == "single_line"].aspect_ratio - 3.2).abs().argsort()]
        .iloc[0]
    )
    with (ROOT / "data_audits/layout_audit.csv").open() as fh:
        audit = list(csv.DictReader(fh))
    wrong = [(n, audit[n - 1]) for n in (3, 17, 20)]  # three different vehicles
    fig, axes = plt.subplots(1, 5, figsize=(15, 2.9), gridspec_kw={"width_ratios": [1, 1.6, 1.6, 1.6, 1.6]})
    panel(
        axes[0],
        crop(two.uid, two.plate_idx),
        f"two-line, AR {two.aspect_ratio:.2f}",
        GREEN,
        "Witvix: rule correct",
    )
    panel(
        axes[1],
        crop(one.uid, one.plate_idx),
        f"single-line, AR {one.aspect_ratio:.2f}",
        GREEN,
        "Witvix: rule correct",
    )
    for ax, (n, a) in zip(axes[2:], wrong, strict=True):
        r = plate_row(a["uid"], int(a["plate_idx"]))
        panel(
            ax,
            crop(a["uid"], int(a["plate_idx"])),
            f"AR {r.aspect_ratio:.2f} -> rule says two-line",
            RED,
            f"audit #{n}: actually single-line (tilted / tight box)",
        )
    save(
        fig,
        "f1_layout_geometry.png",
        "Finding 1 - box shape separates layouts on frontal truck photos, not in the wild",
    )


def f2_label_noise() -> None:
    """Invalid transcriptions that the grammar repairs with one swap."""
    picks = [
        ("saisirishan_plates/video_images/video6_710", "slip: repair is right", RED),
        ("saisirishan_plates/video_images/video8_920", "slip: repair is right", RED),
        (
            "saisirishan_plates/google_images/"
            "504e7c29-e1dc-48c9-ace6-738cf934e368___2017-skoda-octavia-rs-12.jpg",
            "real trade 'TC' plate: repair wrong",
            GREY,
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.9))
    for ax, (uid, note, colour) in zip(axes, picks, strict=True):
        r = plate_row(uid)
        panel(ax, crop(uid), f"label  {r.text}", colour, f"repair -> {r.repair} ({r.repair_pairs}); {note}")
    save(
        fig,
        "f2_label_noise.png",
        "Finding 2 - most invalid labels are D/0, 8/B slips; a few are real special plates",
    )


def f3_resolution() -> None:
    """UVH-26 frame: a typical car and its plate at native pixels."""
    cars = vehicles[(vehicles.category == "car") & (vehicles.source == "uvh26")]
    med = cars.proj_plate_h.median()
    car = cars.iloc[(cars.proj_plate_h - med).abs().argsort()].iloc[0]
    img = read_rgb(car.uid)
    shown = img.copy()
    for _, v in vehicles[vehicles.uid == car.uid].iterrows():
        cv2.rectangle(shown, (int(v.x_min), int(v.y_min)), (int(v.x_max), int(v.y_max)), (37, 125, 224), 2)
    cv2.rectangle(shown, (int(car.x_min), int(car.y_min)), (int(car.x_max), int(car.y_max)), (236, 70, 71), 4)
    zoom = img[int(car.y_min) : int(car.y_max), int(car.x_min) : int(car.x_max)]
    zoom = cv2.resize(zoom, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)  # show real pixels
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.9, 1]})
    panel(
        axes[0],
        shown,
        f"UVH-26 frame {img.shape[1]}x{img.shape[0]}, {len(vehicles[vehicles.uid == car.uid])} vehicles",
    )
    panel(
        axes[1],
        zoom,
        f"red car: {car.box_w:.0f}x{car.box_h:.0f} px (4x nearest-neighbour zoom)",
        RED,
        f"a 500 mm plate on it would be ~{car.box_w * 500 / 1700:.0f}x{car.proj_plate_h:.0f} px",
    )
    save(
        fig,
        "f3_mlff_resolution.png",
        "Finding 3 - in CCTV/MLFF views a median car plate is ~12 px tall at 1080p",
    )


def f4_leakage() -> None:
    """Exact duplicates under different file names + an official-split near-duplicate."""
    pair = dups[(dups.source_a == "saisirishan_plates") & (dups.hamming == 0)].iloc[0]
    uvh = dups[(dups.source_a == "uvh26") & dups.cross_split].iloc[0]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.1))
    for ax, uid in zip(axes[:2], (pair.uid_a, pair.uid_b), strict=True):
        panel(ax, read_rgb(uid), Path(uid).name[:38], TEXT, "same photo, different file name (dHash 0)")
    for ax, uid, split in zip(axes[2:], (uvh.uid_a, uvh.uid_b), (uvh.split_a, uvh.split_b), strict=True):
        panel(
            ax,
            read_rgb(uid),
            f"UVH-26 {uid.split('/', 1)[1]}",
            RED,
            f"official split: {split} (dHash {uvh.hamming})",
        )
    save(
        fig,
        "f4_leakage.png",
        "Finding 4 - duplicates hide under different names; a random split puts them in train AND val",
    )


def f5_night() -> None:
    """Witvix day vs night two-line plates with crop sharpness."""
    w = plates[(plates.source == "witvix_trucks") & (plates.layout == "two_line")]
    picks = []
    for light in ("day", "night"):
        g = w[w.light == light]
        med = g.crop_sharpness.median()
        picks += [
            g.iloc[(g.crop_sharpness - med).abs().argsort()].iloc[0],
            g.nsmallest(1, "crop_sharpness").iloc[0],
        ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9))
    labels = ["day - median", "day - blurriest", "night - median", "night - blurriest"]
    for ax, r, lab in zip(axes, picks, labels, strict=True):
        panel(
            ax,
            crop(r.uid, r.plate_idx),
            lab,
            GREEN if "day" in lab else RED,
            f"sharpness {r.crop_sharpness:.0f}",
        )
    save(fig, "f5_night.png", "Finding 5 - night plates: IR glare, motion blur, ~45% less sharp")


def f6_classes() -> None:
    """UVH-26 frame with heavy vehicles highlighted among two-wheelers."""
    cnt = vehicles[vehicles.category.isin(["truck", "bus"])].groupby("uid").size()
    uid = cnt.idxmax()
    img = read_rgb(uid)
    cats = ["two_wheeler", "three_wheeler", "car", "van_lcv", "bus", "truck"]
    colour = {
        c: tuple(int(SERIES[i].lstrip("#")[k : k + 2], 16) for k in (0, 2, 4)) for i, c in enumerate(cats)
    }
    for _, v in vehicles[vehicles.uid == uid].iterrows():
        c = colour.get(v.category, (150, 150, 150))
        cv2.rectangle(img, (int(v.x_min), int(v.y_min)), (int(v.x_max), int(v.y_max)), c, 3)
    share = vehicles.category.value_counts(normalize=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.9, 1]})
    panel(a, img, f"UVH-26 {uid.split('/', 1)[1]}: boxes by class", TEXT)
    order = [c for c in cats if c in share.index][::-1]
    b.barh(order, [share[c] * 100 for c in order], color=[SERIES[cats.index(c)] for c in order], height=0.6)
    for y, cat in enumerate(order):
        b.text(share[cat] * 100 + 0.5, y, f"{share[cat] * 100:.1f}%", va="center", fontsize=9)
    b.set_xlabel("share of vehicle boxes (%)")
    b.spines[["top", "right"]].set_visible(False)
    save(fig, "f6_class_imbalance.png", "Finding 6 - toll-critical trucks and buses are <4% of boxes each")


def f7_sources() -> None:
    """One median-height plate per source, pasted at the same pixel scale."""
    srcs = ["saisirishan_plates", "witvix_trucks", "datacluster_plates"]
    picks, crops = [], []
    for s in srcs:
        g = plates[plates.source == s]
        r = g.iloc[(g.box_h - g.box_h.median()).abs().argsort()].iloc[0]
        picks.append(r)
        crops.append(crop(r.uid, r.plate_idx, margin=0.1))
    gap, hmax = 40, max(c.shape[0] for c in crops)
    canvas = np.full((hmax, sum(c.shape[1] for c in crops) + gap * (len(crops) - 1), 3), 255, np.uint8)
    x, centres = 0, []
    for c in crops:
        canvas[hmax - c.shape[0] :, x : x + c.shape[1]] = c  # unmodified pixels, bottom-aligned
        centres.append(x)
        x += c.shape[1] + gap
    fig, ax = plt.subplots(figsize=(14, 3.6))
    ax.imshow(canvas)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_ylim(hmax + 60, 0)
    for x0, r in zip(centres, picks, strict=True):
        ax.text(
            x0,
            hmax + 25,
            f"{r.source}\nmedian plate: {r.box_h:.0f} px tall",
            fontsize=9,
            va="top",
            color=TEXT,
        )
    save(
        fig,
        "f7_sources_differ.png",
        "Finding 7 - the median plate is 37, 90 or 289 px tall depending on the source (same pixel scale)",
    )


if __name__ == "__main__":
    for fn in (f1_layout, f2_label_noise, f3_resolution, f4_leakage, f5_night, f6_classes, f7_sources):
        fn()
