"""Figures for the Task 3 report (docs/assets/task3/).

Run after ``anpr.eval.e2e`` (both modes), ``anpr.eval.failures`` and
``anpr.eval.stress``::

    python scripts/make_task3_figures.py

* ``funnel.png`` - where labelled plates are lost, stage by stage, in the
  vehicle-gated and whole-frame modes.
* ``wins.png`` - full images with ground truth vs prediction, read exactly.
* ``failures.png`` - three examples per failure cluster, zoomed on the plate.
* ``char_confusions.png`` - the most frequent character errors.
* ``conditions.png`` - failure rate with and without each image condition.
* ``stress.png`` - OCR exact match under simulated MLFF conditions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from anpr.data.registry import load_all
from anpr.eval.e2e import PLATE_SOURCES
from anpr.models.pipeline import load_image

E2E = Path("reports/e2e")
FAIL = Path("reports/failures")
STRESS = Path("reports/stress/stress.csv")
OUT = Path("docs/assets/task3")
INK, MUTED, BLUE, ORANGE, GREEN, RED = "#1f2328", "#6e7781", "#2a6fdb", "#e8833a", "#1a7f37", "#cf222e"
GT_BGR, PRED_BGR = (60, 170, 60), (40, 40, 220)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _paths() -> dict[str, Path]:
    return {r.uid: r.path for r in load_all(Path("datasets"), sources=list(PLATE_SOURCES))}


def funnel() -> None:
    """Labelled -> vehicle found -> plate detected -> read exactly, per mode."""
    modes = {"vehicle-gated (MLFF design)": "gated", "whole-frame added (SLFF mode)": "whole"}
    steps = ["labelled plates", "vehicle found*", "plate detected\n(IoU >= 0.5)", "read exactly"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.38
    for k, (label, d) in enumerate(modes.items()):
        f = json.loads((E2E / d / "summary.json").read_text())["funnel"]
        vals = [f["labelled_plates"], f["vehicle_found"], f["plate_detected_iou50"], f["read_exactly"]]
        x = np.arange(4) + (k - 0.5) * width
        bars = ax.bar(x, vals, width * 0.92, color=[BLUE, ORANGE][k], label=label)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v}\n({100 * v / vals[0]:.0f}%)", ha="center",
                    fontsize=8.5, color=INK)  # fmt: skip
    ax.set_xticks(np.arange(4), steps)
    ax.set_ylabel("validation plates")
    ax.set_ylim(0, 640)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title(
        "Where plates are lost (461 labelled validation plates, full pipeline)", loc="left", color=INK
    )
    fig.text(
        0.01, 0.005, "* in whole-frame mode a plate does not need a vehicle box", fontsize=8, color=MUTED
    )
    fig.tight_layout()
    fig.savefig(OUT / "funnel.png", dpi=130)
    plt.close(fig)


def wins(paths: dict[str, Path], plates: pd.DataFrame) -> None:
    """Six full images read exactly, with GT and prediction drawn."""
    eda = pd.read_csv("reports/eda/tables/plates.csv")
    ok = plates[plates.exact].merge(
        eda[["uid", "plate_idx", "x_min", "y_min", "x_max", "y_max"]], on=["uid", "plate_idx"]
    )
    picks = [
        ok[(ok.source == "witvix_trucks") & (ok.layout == "two_line") & (ok.light == "night")].iloc[3],
        ok[(ok.source == "witvix_trucks") & (ok.layout == "two_line") & (ok.light == "day")].iloc[5],
        ok[(ok.source == "witvix_trucks") & (ok.layout == "single_line")].iloc[2],
        ok[ok.uid.str.contains("video_images")].iloc[4],
        ok[ok.uid.str.contains("google_images")].iloc[6],
        ok[(ok.box_h < 20)].iloc[2],
    ]
    titles = [
        "two-line, night",
        "two-line, day",
        "single-line truck",
        "video frame",
        "web photo",
        "small plate (<20 px)",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    for ax, p, title in zip(axes.ravel(), picks, titles, strict=True):
        img = load_image(paths[p.uid])
        h, w = img.shape[:2]
        # zoom to a window around the plate so it stays visible, keeping some context
        bw, bh = p.x_max - p.x_min, p.y_max - p.y_min
        side = max(bw * 4, bh * 7, 240)
        cx, cy = (p.x_min + p.x_max) / 2, (p.y_min + p.y_max) / 2
        x0, y0 = int(max(cx - side * 0.75, 0)), int(max(cy - side * 0.45, 0))
        x1, y1 = int(min(cx + side * 0.75, w)), int(min(cy + side * 0.45, h))
        vis = img.copy()
        t = max(2, int(side / 250))
        cv2.rectangle(vis, (int(p.x_min), int(p.y_min)), (int(p.x_max), int(p.y_max)), GT_BGR, t + 2)
        cv2.rectangle(
            vis, (int(p.x_min) + t, int(p.y_min) + t), (int(p.x_max) - t, int(p.y_max) - t), PRED_BGR, t
        )
        ax.imshow(cv2.cvtColor(vis[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        ax.axis("off")
        ax.set_title(
            f"{title}\nref {p.ref}   read {p.read}  (exact)", fontsize=9.5, color=GREEN, family="monospace"
        )
    fig.suptitle("Wins: plates read exactly end-to-end (green = labelled box, red = detected box)",
                 x=0.01, ha="left", color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "wins.png", dpi=100)
    plt.close(fig)


def failures(paths: dict[str, Path]) -> None:
    """Three zoomed examples per failure cluster."""
    f = pd.read_csv(FAIL / "failures.csv", keep_default_na=False)
    eda = pd.read_csv(
        "reports/eda/tables/plates.csv", usecols=["uid", "plate_idx", "x_min", "y_min", "x_max", "y_max"]
    )
    f = f.merge(eda, on=["uid", "plate_idx"])
    fr = pd.read_csv(E2E / "whole" / "false_reads.csv", keep_default_na=False)
    order = ["missed_plate", "label_noise", "two_line_mapping", "edge_truncation", "confusable_chars",
             "same_class_swap", "multi_error"]  # fmt: skip
    rows = [(c, f[f.cluster == c].head(3)) for c in order if (f.cluster == c).any()]
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 2.35 * len(rows)))
    for (cluster, sub), axrow in zip(rows, axes, strict=True):
        for ax in axrow:
            ax.axis("off")
        for ax, p in zip(axrow, sub.itertuples(), strict=False):
            img = load_image(paths[p.uid])
            h, w = img.shape[:2]
            bw, bh = p.x_max - p.x_min, p.y_max - p.y_min
            mx, my = max(bw * 0.6, 30), max(bh * 1.0, 20)
            x0, y0 = int(max(p.x_min - mx, 0)), int(max(p.y_min - my, 0))
            x1, y1 = int(min(p.x_max + mx, w)), int(min(p.y_max + my, h))
            vis = img.copy()
            cv2.rectangle(vis, (int(p.x_min), int(p.y_min)), (int(p.x_max), int(p.y_max)), GT_BGR, 2)
            boxes = [(q.x_min, q.y_min, q.x_max, q.y_max) for q in fr[fr.uid == p.uid].itertuples()]
            if p.pred_box:
                bx = [int(v) for v in p.pred_box.split(",")]
                boxes.append((bx[0], bx[1], bx[2], bx[3]))
            for bx0, by0, bx1, by1 in boxes:
                cv2.rectangle(vis, (int(bx0), int(by0)), (int(bx1), int(by1)), PRED_BGR, 2)
            crop = vis[y0:y1, x0:x1]
            ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            read = p.read if p.read else "(nothing)"
            ax.set_title(f"ref  {p.ref}\nread {read}", fontsize=9, family="monospace", color=RED, loc="left")
        axrow[0].text(-0.08, 0.5, cluster.replace("_", "\n"), transform=axrow[0].transAxes, ha="right",
                      va="center", fontsize=10, color=INK, fontweight="bold")  # fmt: skip
    fig.suptitle("Failures by cluster (green = labelled plate, red = detector boxes)",
                 x=0.01, ha="left", color=INK)  # fmt: skip
    fig.tight_layout(rect=(0.08, 0, 1, 0.98))
    fig.savefig(OUT / "failures.png", dpi=95)
    plt.close(fig)


def confusions() -> None:
    """Top character errors (reference -> read)."""
    c = pd.read_csv(FAIL / "char_confusions.csv", keep_default_na=False).head(15).iloc[::-1]
    labels = [f"{r.ref} -> {r.pred}" for r in c.itertuples()]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(labels, c["count"], color=[ORANGE if v else BLUE for v in c.confusable])
    ax.set_xlabel("occurrences in failed reads")
    ax.set_title("Most frequent character errors (orange = letter/digit look-alike)", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "char_confusions.png", dpi=120)
    plt.close(fig)


def conditions() -> None:
    """Failure rate with vs without each condition."""
    c = pd.read_csv(FAIL / "conditions.csv")
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.barh(y + 0.2, 100 * c.failure_rate_with, 0.38, color=ORANGE, label="with the condition")
    ax.barh(y - 0.2, 100 * c.failure_rate_without, 0.38, color=BLUE, label="without")
    for k, r in enumerate(c.itertuples()):
        label = f"{100 * r.failure_rate_with:.0f}%  (n={r.plates_with})"
        ax.text(100 * r.failure_rate_with + 1, k + 0.2, label, va="center", fontsize=8.5)
    ax.set_yticks(y, c.condition)
    ax.set_xlabel("plates not read exactly (%)")
    ax.set_xlim(0, 115)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Which image conditions actually raise the failure rate?", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "conditions.png", dpi=120)
    plt.close(fig)


def stress() -> None:
    """Exact match vs strength of each simulated condition."""
    s = pd.read_csv(STRESS)
    tests = [("resolution", "plate height (px)"), ("motion_blur", "blur, % of plate width (ms at 100 km/h)"),
             ("yaw", "view angle (degrees)"), ("occlusion", "plate width hidden (%)")]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, (t, xl) in zip(axes, tests, strict=True):
        d = s[s.test == t]
        ax.plot(d.level, 100 * d.exact, "-o", color=BLUE, label="all plates", ms=4)
        ax.plot(d.level, 100 * d.exact_two_line, "-o", color=ORANGE, label="two-line plates", ms=4)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_title(t.replace("_", " "), loc="left", color=INK)
        ax.grid(alpha=0.25)
        if t == "resolution":
            ax.invert_xaxis()
            ax.axvspan(10, 14, color=RED, alpha=0.08)
            ax.text(12, 85, "typical MLFF\ncar plate", ha="center", fontsize=8, color=RED)
        if t == "motion_blur":
            ticks = [f"{lv:g}\n({ms:g})" for lv, ms in zip(d.level, d.exposure_ms_at_100kmh, strict=True)]
            ax.set_xticks(d.level, ticks, fontsize=8)
    axes[0].set_ylabel("exact match (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("OCR under simulated MLFF conditions (228 clean validation plates, one condition at a time)",
                 x=0.01, ha="left", color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "stress.png", dpi=110)
    plt.close(fig)


def main() -> None:
    """Render every figure."""
    global OUT  # noqa: PLW0603  # pylint: disable=global-statement
    ap = argparse.ArgumentParser(description="Render the Task 3 figures.")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default: docs/assets/task3)")
    OUT = ap.parse_args().out
    OUT.mkdir(parents=True, exist_ok=True)
    plates = pd.read_csv(E2E / "whole" / "plates.csv", keep_default_na=False, dtype={"ref": str, "read": str})
    paths = _paths()
    funnel()
    wins(paths, plates)
    failures(paths)
    confusions()
    conditions()
    stress()
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
