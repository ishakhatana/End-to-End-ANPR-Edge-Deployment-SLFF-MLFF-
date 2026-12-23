"""Static EDA figures (matplotlib, PNG).

Visual conventions: one categorical palette in fixed order (colour follows
the entity - e.g. ``two_line`` is always the same hue), thin marks, recessive
grid, direct value labels only where they add information. Every figure
function takes DataFrames and returns the saved path, so figures are
individually testable and the report just lists them.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from anpr.eda.anomalies import PLATE_MIN_HEIGHT_PX, PLATE_SMALL_HEIGHT_PX  # noqa: E402

# Categorical slots (validated light-mode palette), assigned in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
LAYOUT_COLORS = {"single_line": SERIES[0], "two_line": SERIES[1], "unknown": "#9c9c9c"}
SOURCE_ORDER = ["uvh26", "witvix_trucks", "saisirishan_plates", "datacluster_plates"]
SOURCE_COLORS = dict(zip(SOURCE_ORDER, SERIES, strict=False))


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 110,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "legend.frameon": False,
        }
    )


_style()


def _save(fig: plt.Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def plot_split_overview(overview: pd.DataFrame, out: Path) -> Path:
    """Images per source, stacked by split."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    piv = overview.pivot_table(index="source", columns="split", values="images", aggfunc="sum").fillna(0)
    piv = piv.reindex([s for s in SOURCE_ORDER if s in piv.index])
    left = np.zeros(len(piv))
    for i, split in enumerate(["train", "val"]):
        if split not in piv:
            continue
        vals = piv[split].to_numpy()
        ax.barh(
            piv.index,
            vals,
            left=left,
            color=SERIES[i],
            height=0.55,
            label=split,
            edgecolor="white",
            linewidth=2,
        )
        for y, (lft, v) in enumerate(zip(left, vals, strict=True)):
            if v > 0:
                ax.text(lft + v / 2, y, f"{int(v)}", ha="center", va="center", color="white", fontsize=9)
        left += vals
    ax.set_xlabel("images")
    ax.set_title("Images per source and split")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    return _save(fig, out)


def plot_vehicle_classes(vehicles: pd.DataFrame, out: Path) -> Path:
    """Fine-grained source classes, grouped by canonical class (log scale)."""
    counts = vehicles.groupby(["category", "source_category"]).size().reset_index(name="n")
    counts = counts.sort_values(["n"], ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(counts) + 1.2))
    cats = sorted(counts["category"].unique(), key=lambda c: -counts[counts.category == c].n.sum())
    color = {c: SERIES[i % len(SERIES)] for i, c in enumerate(cats)}
    bars = ax.barh(
        counts["source_category"], counts["n"], color=[color[c] for c in counts["category"]], height=0.6
    )
    for b, n in zip(bars, counts["n"], strict=True):
        ax.text(
            b.get_width() * 1.05,
            b.get_y() + b.get_height() / 2,
            f"{n:,}",
            va="center",
            fontsize=8,
            color=TEXT_2,
        )
    ax.set_xscale("log")
    ax.set_xlabel("boxes (log scale)")
    ax.set_title("Vehicle boxes per class (UVH-26 subset), coloured by canonical class")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color[c]) for c in cats]
    ax.legend(handles, cats, loc="lower right", fontsize=8)
    return _save(fig, out)


def plot_vehicle_sizes(vehicles: pd.DataFrame, out: Path) -> Path:
    """Distribution of sqrt(box area) per canonical class (scale variation)."""
    order = vehicles.groupby("category")["sqrt_area"].median().sort_values().index.tolist()
    data = [vehicles.loc[vehicles.category == c, "sqrt_area"].to_numpy() for c in order]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bp = ax.boxplot(
        data, orientation="horizontal", showfliers=False, widths=0.5, patch_artist=True, tick_labels=order
    )
    for patch in bp["boxes"]:
        patch.set(facecolor="#cce3fd", edgecolor=SEQ_BLUE)
    for med in bp["medians"]:
        med.set(color=SEQ_BLUE, linewidth=2)
    ax.axvline(32, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(32, len(order) + 0.45, " COCO 'small' (32px)", fontsize=8, color=TEXT_2)
    ax.set_xscale("log")
    ax.set_xlabel("sqrt(box area) in px, 1080p frames (log)")
    ax.set_title("Vehicle scale per class (UVH-26, 1080p CCTV)")
    return _save(fig, out)


def plot_objects_per_image(images: pd.DataFrame, out: Path) -> Path:
    """Vehicles per image (crowding) for detection sources."""
    det = images[images["n_vehicles"] > 0]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(det["n_vehicles"], bins=40, color=SEQ_BLUE, edgecolor="white", linewidth=1)
    med = det["n_vehicles"].median()
    ax.axvline(med, color=TEXT, linewidth=1)
    ax.text(med, ax.get_ylim()[1] * 0.92, f" median {med:.0f}", fontsize=9)
    ax.set_xlabel("vehicle boxes per image")
    ax.set_ylabel("images")
    ax.set_title("Scene density (vehicles per frame)")
    return _save(fig, out)


def plot_layout_by_source(plates: pd.DataFrame, out: Path) -> Path:
    """Single vs two-line counts per source, annotated with layout provenance."""
    piv = plates.groupby(["source", "layout"]).size().unstack(fill_value=0)
    prov = plates.groupby("source")["layout_source"].agg(lambda s: s.mode().iat[0])
    fig, ax = plt.subplots(figsize=(7, 2.8))
    left = np.zeros(len(piv))
    for lay in ["single_line", "two_line", "unknown"]:
        if lay not in piv:
            continue
        vals = piv[lay].to_numpy()
        ax.barh(
            piv.index,
            vals,
            left=left,
            color=LAYOUT_COLORS[lay],
            height=0.55,
            label=lay,
            edgecolor="white",
            linewidth=2,
        )
        for y, (lft, v) in enumerate(zip(left, vals, strict=True)):
            if v > 0:
                ax.text(lft + v / 2, y, str(v), ha="center", va="center", color="white", fontsize=9)
        left += vals
    ax.set_yticks(range(len(piv)), [f"{s}\n(layout from {prov[s]})" for s in piv.index], fontsize=8)
    ax.set_xlabel("plates")
    ax.set_title("Plate layout per source")
    ax.legend(loc="lower right")
    return _save(fig, out)


def plot_aspect_ratio(plates: pd.DataFrame, threshold: float, out: Path) -> Path:
    """Plate aspect-ratio histogram split by layout, with the calibrated threshold."""
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bins = np.linspace(0.5, 7, 53)
    for lay in ["single_line", "two_line"]:
        sel = plates.loc[plates.layout == lay, "aspect_ratio"].clip(0.5, 7)
        if len(sel):
            ax.hist(
                sel,
                bins=list(bins),
                alpha=0.75,
                color=LAYOUT_COLORS[lay],
                label=f"{lay} (n={len(sel)})",
                edgecolor="white",
                linewidth=0.6,
            )
    ax.axvline(threshold, color=TEXT, linewidth=1.2, linestyle="--")
    ax.text(threshold, ax.get_ylim()[1] * 0.92, f" AR threshold {threshold:.2f}", fontsize=9)
    ax.set_xlabel("plate box width / height")
    ax.set_ylabel("plates")
    ax.set_title("Plate aspect ratio by layout (annotated + inferred + audited)")
    ax.legend()
    return _save(fig, out)


def plot_plate_height(plates: pd.DataFrame, out: Path) -> Path:
    """Plate pixel height (the OCR resolution bottleneck)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bins = np.logspace(np.log10(5), np.log10(max(plates.box_h.max(), 50)), 40)
    for lay in ["single_line", "two_line"]:
        sel = plates.loc[plates.layout == lay, "box_h"]
        if len(sel):
            ax.hist(
                sel,
                bins=list(bins),
                alpha=0.75,
                color=LAYOUT_COLORS[lay],
                label=lay,
                edgecolor="white",
                linewidth=0.6,
            )
    for x, lbl in ((PLATE_MIN_HEIGHT_PX, "unreadable"), (PLATE_SMALL_HEIGHT_PX, "marginal")):
        ax.axvline(x, color=TEXT_2, linestyle="--", linewidth=1)
        ax.text(
            x,
            ax.get_ylim()[1] * 0.98,
            f"{x}px {lbl}",
            fontsize=8,
            color=TEXT_2,
            ha="right",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    ax.set_xscale("log")
    ax.set_xlabel("plate box height (px, log)")
    ax.set_ylabel("plates")
    ax.set_title("Plate height in pixels")
    ax.legend()
    return _save(fig, out)


def plot_char_length(plates: pd.DataFrame, out: Path) -> Path:
    """Transcription length distribution by layout."""
    texted = plates[plates.has_text]
    lengths = range(int(texted.n_chars.min()), int(texted.n_chars.max()) + 1)
    fig, ax = plt.subplots(figsize=(7, 3))
    width = 0.4
    for i, lay in enumerate(["single_line", "two_line"]):
        counts = texted[texted.layout == lay].n_chars.value_counts()
        vals = [counts.get(n, 0) for n in lengths]
        ax.bar(
            np.array(list(lengths)) + (i - 0.5) * width,
            vals,
            width=width - 0.04,
            color=LAYOUT_COLORS[lay],
            label=lay,
        )
    ax.set_xticks(list(lengths))
    ax.set_xlabel("characters in normalised plate text")
    ax.set_ylabel("plates")
    ax.set_title("Character length per layout")
    ax.legend()
    return _save(fig, out)


def plot_char_frequency(freq: pd.Series, out: Path) -> Path:
    """Per-character frequency - reveals long-tail letters for OCR."""
    fig, ax = plt.subplots(figsize=(9, 3))
    colors = [SERIES[0] if c.isdigit() else SERIES[1] for c in freq.index]
    ax.bar(freq.index, freq.to_numpy(), color=colors, width=0.7)
    ax.set_ylabel("occurrences")
    ax.set_title("Character frequency (digits vs letters) - rare letters are an OCR long tail")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i]) for i in (0, 1)]
    ax.legend(handles, ["digit", "letter"])
    for c, v in freq.items():
        if v == 0:
            ax.text(c, 0, "0", ha="center", va="bottom", fontsize=8, color=SERIES[7])
    return _save(fig, out)


def plot_state_codes(plates: pd.DataFrame, out: Path, top: int = 20) -> Path:
    """Registration state distribution (geographic coverage)."""
    s = plates.loc[plates.state != "", "state"].value_counts().head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.26 * len(s) + 1))
    bars = ax.barh(s.index, s.to_numpy(), color=SEQ_BLUE, height=0.6)
    for b, n in zip(bars, s.to_numpy(), strict=True):
        ax.text(
            b.get_width() + 0.3, b.get_y() + b.get_height() / 2, str(n), va="center", fontsize=8, color=TEXT_2
        )
    ax.set_xlabel("plates")
    ax.set_title(f"Top {top} registration state codes")
    return _save(fig, out)


def plot_plate_positions(plates: pd.DataFrame, out: Path) -> Path:
    """Where plates sit in the frame (normalised centres) per source."""
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for src in [s for s in SOURCE_ORDER if s in set(plates.source)]:
        sel = plates[plates.source == src]
        ax.scatter(
            sel.cx_norm, sel.cy_norm, s=10, alpha=0.6, color=SOURCE_COLORS[src], label=src, edgecolors="none"
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_xlabel("x / width")
    ax.set_ylabel("y / height")
    ax.set_title("Plate centre positions")
    ax.legend(fontsize=8, loc="lower left")
    return _save(fig, out)


def plot_image_quality(images: pd.DataFrame, out: Path) -> Path:
    """Brightness vs sharpness per image, by source and lighting."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for src in [s for s in SOURCE_ORDER if s in set(images.source)]:
        sel = images[(images.source == src) & images.readable]
        night = sel.light == "night"
        ax.scatter(
            sel.loc[~night, "brightness"],
            sel.loc[~night, "sharpness"],
            s=12,
            alpha=0.6,
            color=SOURCE_COLORS[src],
            label=src,
            edgecolors="none",
        )
        if night.any():
            ax.scatter(
                sel.loc[night, "brightness"],
                sel.loc[night, "sharpness"],
                s=16,
                alpha=0.8,
                facecolors="none",
                edgecolors=SOURCE_COLORS[src],
                linewidths=1,
                label=f"{src} (night)",
            )
    ax.set_yscale("log")
    ax.set_xlabel("mean brightness (0-255)")
    ax.set_ylabel("Laplacian variance (log) - sharper ->")
    ax.set_title("Image brightness vs sharpness")
    ax.legend(fontsize=8)
    return _save(fig, out)


def plot_resolutions(images: pd.DataFrame, out: Path) -> Path:
    """Image resolution scatter per source."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for src in [s for s in SOURCE_ORDER if s in set(images.source)]:
        sel = images[images.source == src]
        ax.scatter(
            sel.width, sel.height, s=18, alpha=0.5, color=SOURCE_COLORS[src], label=src, edgecolors="none"
        )
    ax.set_xlabel("width (px)")
    ax.set_ylabel("height (px)")
    ax.set_title("Image resolutions")
    ax.legend(fontsize=8)
    return _save(fig, out)


def plot_plate_sharpness(plates: pd.DataFrame, out: Path) -> Path:
    """Plate-crop sharpness by lighting condition (night blur / glare)."""
    groups = [(lbl, g["crop_sharpness"].dropna()) for lbl, g in plates.groupby("light")]
    groups = [(lbl, v) for lbl, v in groups if len(v)]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    bp = ax.boxplot(
        [v for _, v in groups],
        orientation="horizontal",
        showfliers=False,
        widths=0.5,
        patch_artist=True,
        tick_labels=[f"{lbl} (n={len(v)})" for lbl, v in groups],
    )
    for patch in bp["boxes"]:
        patch.set(facecolor="#cce3fd", edgecolor=SEQ_BLUE)
    for med in bp["medians"]:
        med.set(color=SEQ_BLUE, linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("plate-crop Laplacian variance at 32px height (log)")
    ax.set_title("Plate sharpness by lighting")
    return _save(fig, out)


def plot_anomaly_counts(anomalies: pd.DataFrame, out: Path) -> Path:
    """Anomaly counts per kind, coloured by severity."""
    sev_color = {"error": SERIES[7], "warning": SERIES[3], "info": SERIES[0]}
    counts = anomalies.groupby(["kind", "severity"]).size().reset_index(name="n").sort_values("n")
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(counts) + 1.2))
    bars = ax.barh(counts["kind"], counts["n"], color=[sev_color[s] for s in counts["severity"]], height=0.6)
    for b, n in zip(bars, counts["n"], strict=True):
        ax.text(
            b.get_width() * 1.04,
            b.get_y() + b.get_height() / 2,
            str(n),
            va="center",
            fontsize=8,
            color=TEXT_2,
        )
    ax.set_xscale("log")
    ax.set_xlabel("count (log)")
    ax.set_title("Detected anomalies by kind")
    sev_present = [s for s in ("error", "warning", "info") if s in set(counts.severity)]
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=sev_color[s]) for s in sev_present], sev_present, loc="lower right"
    )
    return _save(fig, out)


def plot_plates_by_vehicle(plates: pd.DataFrame, out: Path) -> Path:
    """Plates per (audited) vehicle group, split by layout - where the 2-line plates come from."""
    order = ["car", "heavy", "two_wheeler", "unknown"]
    piv = plates.groupby(["vehicle_group", "layout"]).size().unstack(fill_value=0).reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    left = np.zeros(len(piv))
    for lay in ["single_line", "two_line"]:
        if lay not in piv:
            continue
        vals = piv[lay].to_numpy()
        ax.barh(
            piv.index,
            vals,
            left=left,
            color=LAYOUT_COLORS[lay],
            height=0.55,
            label=lay,
            edgecolor="white",
            linewidth=2,
        )
        left += vals
    for y, total in enumerate(left):
        ax.text(
            total + 8, y, f"{int(total)} ({total / left.sum():.1%})", va="center", fontsize=9, color=TEXT_2
        )
    ax.set_xlabel("plates")
    ax.set_title("Plates per vehicle group (detector-linked, audited) - two-wheelers are ~1%")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    return _save(fig, out)
