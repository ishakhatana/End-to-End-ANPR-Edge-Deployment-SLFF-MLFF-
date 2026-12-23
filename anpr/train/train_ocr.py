"""Train the layout-agnostic CTC plate recogniser.

Usage::

    python -m anpr.train.train_ocr --config configs/ocr_fold_ctc.yaml
    python -m anpr.train.train_ocr --config configs/ocr_fold_ctc.yaml epochs=200 device=cuda

Outputs under ``runs/ocr/<name>/``: ``best.pt`` / ``last.pt`` checkpoints
(model + optimiser + config + epoch), ``metrics.csv`` (one row per epoch),
``meta.json`` (config, git commit, environment), ``curves.png`` and
``val_predictions.csv`` for the best epoch. Training has two phases: the
first ``synthetic.epochs`` epochs mix rendered plates (``anpr.train.synth``)
with the real crops, the rest fine-tune on real crops only. The model is selected on
validation **exact match** (the toll-relevant metric), ties broken by CER.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler, WeightedRandomSampler

from anpr.data.plate_text import repair
from anpr.data.registry import load_all
from anpr.eval.metrics import score, score_by
from anpr.models.ocr import FoldCTCRecognizer, OcrConfig, count_parameters
from anpr.train.augment import OcrAugment
from anpr.train.ocr_data import (
    PlateCropDataset,
    SynthPlateDataset,
    build_crop_cache,
    collate,
    layout_balanced_sampler,
    read_index,
)
from anpr.train.utils import (
    load_config,
    parse_overrides,
    resolve_device,
    run_metadata,
    seed_everything,
    write_json,
)

logger = logging.getLogger("anpr.train.ocr")


def _worker_init(_worker_id: int) -> None:
    """Give each DataLoader worker its own augmentation stream."""
    info = torch.utils.data.get_worker_info()
    if info is None:  # called outside a worker process
        return
    datasets = info.dataset.datasets if isinstance(info.dataset, ConcatDataset) else [info.dataset]
    for i, ds in enumerate(datasets):
        augment = getattr(ds, "augment", None)
        if augment is not None:
            augment.rng = np.random.default_rng([info.seed % (2**32), i])


def postprocess(text: str) -> str:
    """Grammar-guided repair of a raw OCR string (identity if valid or unfixable)."""
    fix = repair(text)
    return fix.text if fix else text


@torch.no_grad()
def evaluate(
    model: FoldCTCRecognizer, loader: DataLoader, device: torch.device, ctc: nn.CTCLoss
) -> dict[str, Any]:
    """Compute validation loss and OCR metrics (raw and after grammar repair) by layout/source."""
    model.eval()
    preds, refs, layouts, sources, losses = [], [], [], [], []
    for batch in loader:
        images = batch["images"].to(device)
        log_probs = model(images)
        t = torch.full((images.shape[0],), log_probs.shape[0], dtype=torch.long)
        losses.append(ctc(log_probs.cpu(), batch["targets"], t, batch["target_lengths"]).item())
        preds += model.predict(images)
        refs += batch["texts"]
        layouts += [m["layout"] for m in batch["meta"]]
        sources += [m["source"] for m in batch["meta"]]
    fixed = [postprocess(p) for p in preds]
    out: dict[str, Any] = {"val_loss": float(np.mean(losses))}
    out.update(score(preds, refs).as_dict("val_"))
    out.update(score(fixed, refs).as_dict("val_fixed_"))
    for lay, s in score_by(fixed, refs, layouts).items():
        out.update({f"val_fixed_{lay}_exact": s.exact_match, f"val_fixed_{lay}_cer": s.cer})
    for src, s in score_by(fixed, refs, sources).items():
        out[f"val_fixed_{src}_exact"] = s.exact_match
    out["_rows"] = list(zip(refs, preds, fixed, layouts, sources, strict=True))
    return out


def plot_curves(metrics_csv: Path, out: Path) -> None:
    """Loss and accuracy curves from ``metrics.csv``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(metrics_csv)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    a.plot(df.epoch, df.train_loss, label="train", color="#257de0", lw=2)
    a.plot(df.epoch, df.val_loss, label="val", color="#f47230", lw=2)
    a.set_title("CTC loss", loc="left")
    a.set_xlabel("epoch")
    a.legend(frameon=False)
    b.plot(df.epoch, df.val_exact, label="exact (raw)", color="#257de0", lw=2)
    b.plot(df.epoch, df.val_fixed_exact, label="exact (+grammar)", color="#00b894", lw=2)
    b.plot(df.epoch, 1 - df.val_fixed_cer, label="1 - CER (+grammar)", color="#f47230", lw=2)
    b.set_ylim(0, 1)
    b.set_title("Validation", loc="left")
    b.set_xlabel("epoch")
    b.legend(frameon=False)
    for ax in (a, b):
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=110, facecolor="white")
    plt.close(fig)


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run one training job described by ``cfg``; returns the best validation metrics."""
    seed_everything(cfg["seed"])
    device = resolve_device(cfg.get("device", "auto"))
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    run_dir = Path(cfg["run_dir"]) / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(cfg["cache_dir"])
    index = cache_dir / "index.csv"
    if not index.is_file() or cfg.get("rebuild_cache", False):
        build_crop_cache(load_all(Path(cfg["data_root"])), cache_dir)
    train_rows = read_index(index, "train")
    val_rows = read_index(index, "val")
    if cfg.get("max_train"):
        train_rows = train_rows[: cfg["max_train"]]

    mcfg = OcrConfig(**cfg.get("model", {}))
    aug = OcrAugment(**cfg.get("augment", {}), seed=cfg["seed"])
    real_ds = PlateCropDataset(cache_dir, train_rows, mcfg.height, mcfg.width, augment=aug)
    val_ds = PlateCropDataset(cache_dir, val_rows, mcfg.height, mcfg.width, augment=None)
    workers = cfg.get("workers", 2)
    synth_cfg = cfg.get("synthetic", {}) or {}
    synth_ds = (
        SynthPlateDataset(
            synth_cfg["per_epoch"],
            mcfg.height,
            mcfg.width,
            OcrAugment(**cfg.get("augment", {}), seed=cfg["seed"] + 1),
            seed=cfg["seed"],
            two_line_ratio=synth_cfg.get("two_line_ratio", 0.5),
            style_p=synth_cfg.get("style_p"),
        )
        if synth_cfg.get("per_epoch")
        else None
    )

    def make_loader(with_synth: bool) -> DataLoader:
        real_sampler = layout_balanced_sampler(train_rows, cfg.get("two_line_boost", 2.0), cfg["seed"])
        ds: Dataset
        sampler: Sampler
        if not with_synth or synth_ds is None:
            ds, sampler = real_ds, real_sampler
        else:
            ds = ConcatDataset([real_ds, synth_ds])
            w = list(real_sampler.weights.tolist()) + [1.0] * len(synth_ds)
            sampler = WeightedRandomSampler(
                w, num_samples=len(ds), replacement=True, generator=torch.Generator().manual_seed(cfg["seed"])
            )
        return DataLoader(
            ds,
            batch_size=cfg["batch_size"],
            sampler=sampler,
            num_workers=workers,
            collate_fn=collate,
            worker_init_fn=_worker_init if workers else None,
        )

    n_synth = len(synth_ds) if synth_ds is not None else 0
    synth_epochs = synth_cfg.get("epochs", 0) if synth_ds is not None else 0
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], num_workers=workers, collate_fn=collate)
    steps_per_epoch = [
        math.ceil((len(real_ds) + (n_synth if e < synth_epochs else 0)) / cfg["batch_size"])
        for e in range(cfg["epochs"])
    ]

    model = FoldCTCRecognizer(mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=sum(steps_per_epoch), pct_start=cfg.get("warmup_pct", 0.1)
    )
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    meta = run_metadata(cfg) | {
        "params": count_parameters(model),
        "train_samples_real": len(real_ds),
        "train_samples_synthetic_per_epoch": n_synth,
        "synthetic_epochs": synth_epochs,
        "val_samples": len(val_ds),
        "device": str(device),
    }
    write_json(run_dir / "meta.json", meta)
    logger.info("model params=%d real=%d val=%d device=%s", meta["params"], len(real_ds), len(val_ds), device)

    metrics_csv = run_dir / "metrics.csv"
    best: dict[str, Any] = {"val_exact_key": -1.0}
    patience, bad_epochs = cfg.get("patience", 0), 0
    fields: list[str] | None = None
    for epoch in range(1, cfg["epochs"] + 1):
        with_synth = epoch <= synth_epochs
        if with_synth and synth_ds is not None:
            synth_ds.set_epoch(epoch)
        train_loader = make_loader(with_synth)
        model.train()
        t0, losses = time.time(), []
        for batch in train_loader:
            images = batch["images"].to(device)
            log_probs = model(images)
            in_len = torch.full((images.shape[0],), log_probs.shape[0], dtype=torch.long)
            loss = ctc(log_probs.cpu(), batch["targets"], in_len, batch["target_lengths"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        ev = evaluate(model, val_loader, device, ctc)
        rows = ev.pop("_rows")
        row: dict[str, Any] = {
            "epoch": epoch,
            "phase": "synthetic+real" if with_synth else "real",
            "train_loss": float(np.mean(losses)),
            "lr": sched.get_last_lr()[0],
        }
        row |= {k: round(v, 5) if isinstance(v, float) else v for k, v in ev.items()}
        row["epoch_s"] = round(time.time() - t0, 1)
        with metrics_csv.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields or list(row))
            if fields is None:
                fields = list(row)
                writer.writeheader()
            writer.writerow({k: row.get(k) for k in fields})
        logger.info(
            "epoch %d loss %.3f val_loss %.3f exact %.3f (+grammar %.3f) cer %.3f  [%.0fs]",
            epoch, row["train_loss"], row["val_loss"], row["val_exact"], row["val_fixed_exact"],
            row["val_fixed_cer"], row["epoch_s"],
        )  # fmt: skip
        state = {"model": model.state_dict(), "model_cfg": mcfg.__dict__, "epoch": epoch, "config": cfg}
        torch.save(state | {"optimizer": opt.state_dict()}, run_dir / "last.pt")
        key = row["val_fixed_exact"] - 1e-3 * row["val_fixed_cer"]
        if key > best["val_exact_key"]:
            best = row | {"val_exact_key": key}
            torch.save(state, run_dir / "best.pt")
            with (run_dir / "val_predictions.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["reference", "raw", "repaired", "layout", "source"])
                w.writerows(rows)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if patience and bad_epochs >= patience:
                logger.info("early stop at epoch %d", epoch)
                break
    plot_curves(metrics_csv, run_dir / "curves.png")
    write_json(run_dir / "best_metrics.json", best)
    return best


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Train the plate OCR model.")
    ap.add_argument("--config", type=Path, default=Path("configs/ocr_fold_ctc.yaml"))
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    best = train(load_config(args.config, parse_overrides(args.overrides)))
    logger.info(
        "best epoch %s: exact %.3f (+grammar %.3f)", best["epoch"], best["val_exact"], best["val_fixed_exact"]
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
