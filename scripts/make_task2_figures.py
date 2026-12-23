"""Explanatory figures for the Task 2 report, rendered from the trained OCR.

* ``docs/assets/task2/fold_ctc_explained.png`` - what the Fold-CTC model
  actually emits: for one two-line and one single-line validation plate, the
  model input and the 2 x 36 grid of CTC steps, each cell showing the
  character emitted there (blank cells grey). It shows the folding at work:
  line 1 is emitted on the top row, line 2 on the bottom row, and a
  single-line plate uses one row only.
* ``docs/assets/task2/ocr_examples.png`` - 12 validation plates with
  reference vs prediction (correct in green, errors in red, wrong characters
  in bold red), 1-line and 2-line, chosen deterministically.

Usage::

    python scripts/make_task2_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from anpr.models.charset import BLANK, ids_to_text
from anpr.models.export import load_ocr
from anpr.models.ocr import FoldCTCRecognizer
from anpr.train.ocr_data import PlateCropDataset, read_index

CKPT = Path("checkpoints/ocr_fold_ctc_best.pt")
CACHE = Path("datasets/_cache/ocr_crops")
PRED = Path("reports/ocr_eval/baseline/predictions.csv")
OUT = Path("docs/assets/task2")
INK, GREY, GREEN, RED, BLUE = "#1f2328", "#e6e8eb", "#1a7f37", "#cf222e", "#0969da"


def _image(t: torch.Tensor) -> np.ndarray:
    return t.permute(1, 2, 0).numpy().clip(0, 1)


def _emissions(model: FoldCTCRecognizer, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        ids = model(x[None]).argmax(-1)[:, 0].numpy()
    return ids.reshape(model.cfg.rows, model.cfg.columns)


def fold_figure(model: FoldCTCRecognizer, ds: PlateCropDataset, df: pd.DataFrame) -> set[str]:
    """Input plate and its 2 x 36 emission grid, for a two-line and a one-line plate."""
    ok = df[(df.ed == 0) & (df.box_h >= 40)]
    picks = [ok[ok.layout == "two_line"].iloc[0], ok[ok.layout == "single_line"].iloc[0]]
    index = {r["crop"]: i for i, r in enumerate(ds.rows)}
    fig, axes = plt.subplots(2, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 3.2]})
    for row, pick in zip(axes, picks, strict=True):
        sample = ds[index[pick.crop]]
        grid = _emissions(model, sample.image)
        row[0].imshow(_image(sample.image))
        row[0].set_title(f"input 48x144 - {pick.layout.replace('_', '-')}", fontsize=10, color=INK)
        row[0].axis("off")
        ax = row[1]
        rows, cols = grid.shape
        for r in range(rows):
            for c in range(cols):
                k = int(grid[r, c])
                face = GREY if k == BLANK else ("#ddf4ff" if r == 0 else "#fff1e5")
                ax.add_patch(Rectangle((c, rows - 1 - r), 0.94, 0.9, color=face))
                if k != BLANK:
                    ax.text(c + 0.47, rows - 1 - r + 0.45, ids_to_text([k]), ha="center", va="center",
                            fontsize=11, fontweight="bold", color=BLUE if r == 0 else "#bc4c00")  # fmt: skip
        ax.set_xlim(0, cols)
        ax.set_ylim(0, rows)
        ax.set_yticks([1.45, 0.45], ["top row\n(steps 1-36)", "bottom row\n(steps 37-72)"], fontsize=9)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(
            f'CTC output, read top row then bottom row  ->  "{pick.text}"', fontsize=10, color=INK, loc="left"
        )
    fig.suptitle(
        "Fold-CTC: the plate is squeezed to 2 feature rows; each row is a sequence of 36 steps",
        fontsize=12,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fold_ctc_explained.png", dpi=130)
    plt.close(fig)
    return {p.crop for p in picks}


def _diff_marks(pred: str, ref: str) -> list[bool]:
    """Flag each predicted character that is not part of an aligned match with the reference."""
    from difflib import SequenceMatcher

    good = [False] * len(pred)
    for block in SequenceMatcher(None, pred, ref, autojunk=False).get_matching_blocks():
        for i in range(block.a, block.a + block.size):
            good[i] = True
    return [not g for g in good]


def _mono(ax: Axes, y: float, label: str, text: str, bad: list[bool]) -> None:
    """Write ``label`` then ``text`` one character per fixed-width cell."""
    ax.text(0.0, y, label, transform=ax.transAxes, fontsize=10, family="monospace", color=INK, va="top")
    for i, ch in enumerate(text):
        ax.text(
            0.13 + i * 0.062,
            y,
            ch,
            transform=ax.transAxes,
            fontsize=10,
            family="monospace",
            va="top",
            color=RED if bad[i] else INK,
            fontweight="bold" if bad[i] else "normal",
        )


def examples_figure(ds: PlateCropDataset, df: pd.DataFrame, skip: set[str]) -> None:
    """Twelve validation plates with reference vs prediction."""
    big = df[(df.box_h >= 24) & ~df.crop.isin(skip)]
    groups = [
        big[(big.ed == 0) & (big.layout == "single_line")].iloc[::40][:3],
        big[(big.ed == 0) & (big.layout == "two_line")].iloc[::15][:3],
        big[(big.ed > 0) & (big.layout == "single_line")].iloc[::12][:3],
        big[(big.ed > 0) & (big.layout == "two_line")].iloc[::6][:3],
    ]
    picks = pd.concat(groups)
    index = {r["crop"]: i for i, r in enumerate(ds.rows)}
    fig, axes = plt.subplots(4, 3, figsize=(12, 10.5))
    for ax, pick in zip(axes.ravel(), picks.itertuples(), strict=True):
        ax.imshow(_image(ds[index[pick.crop]].image))
        ax.axis("off")
        ok = pick.ed == 0
        colour = GREEN if ok else RED
        label = "correct" if ok else f"{pick.ed} char{'s' if pick.ed > 1 else ''} wrong"
        ax.set_title(f"{pick.layout.replace('_', '-')} | {label}", fontsize=9, color=colour)
        _mono(ax, -0.08, "ref", pick.text, [False] * len(pick.text))
        _mono(ax, -0.26, "pred", pick.repaired, _diff_marks(pick.repaired, pick.text))
    fig.suptitle(
        "OCR on validation plates (baseline model, after grammar repair): rows 1-2 correct, rows 3-4 errors",
        fontsize=12,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(h_pad=4.0)
    fig.savefig(OUT / "ocr_examples.png", dpi=110)
    plt.close(fig)


def main() -> None:
    """Render both figures."""
    model = load_ocr(CKPT)
    rows = read_index(CACHE / "index.csv", "val")
    ds = PlateCropDataset(CACHE, rows, model.cfg.height, model.cfg.width, augment=None)
    df = pd.read_csv(PRED, dtype={"text": str, "raw": str, "repaired": str}).fillna("")
    used = fold_figure(model, ds, df)
    examples_figure(ds, df, used)
    print(OUT / "fold_ctc_explained.png", OUT / "ocr_examples.png")


if __name__ == "__main__":
    main()
