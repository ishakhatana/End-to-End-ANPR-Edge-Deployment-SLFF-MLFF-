"""Plate-crop dataset for the OCR model.

Two stages:

1. :func:`build_crop_cache` (run once) cuts every transcribed plate out of its
   source image with a generous margin and stores it at a fixed height, with an
   index CSV. Decoding 1080p-3264p JPEGs every epoch would dominate training
   time on CPU; the cache makes an epoch ~10x faster and is fully reproducible.
2. :class:`PlateCropDataset` reads the cache, applies augmentation that mimics
   *detector* crops (box jitter within the stored margin) and camera effects,
   and returns ``(tensor[3, H, W], label_ids, text, meta)``.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from anpr.data.schema import ImageRecord
from anpr.models.charset import encode
from anpr.models.ocr import to_tensor  # re-exported: the model owns its input format
from anpr.train.augment import OcrAugment

logger = logging.getLogger(__name__)

CACHE_MARGIN = 0.15  # fraction of box w/h stored around each plate
CACHE_HEIGHT = 96  # stored crop height (2x the model input height)
MIN_PLATE_H = 8  # below this the crop carries no character information
TEXT_LEN = (4, 12)
INDEX_FIELDS = ["crop", "text", "layout", "source", "split", "light", "uid", "plate_idx", "box_h", "valid"]


def build_crop_cache(records: list[ImageRecord], cache_dir: Path) -> Path:
    """Write plate crops + ``index.csv`` under ``cache_dir``; returns the index path."""
    from anpr.data.plate_text import parse

    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "index.csv"
    rows = []
    for rec in records:
        todo = [
            (i, p)
            for i, p in enumerate(rec.plates)
            if p.text and TEXT_LEN[0] <= len(p.text) <= TEXT_LEN[1] and p.bbox.height >= MIN_PLATE_H
        ]
        if not todo:
            continue
        img = cv2.imread(str(rec.path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        for i, p in todo:
            b = p.bbox
            mx, my = b.width * CACHE_MARGIN, b.height * CACHE_MARGIN
            x0, y0 = max(int(b.x_min - mx), 0), max(int(b.y_min - my), 0)
            x1, y1 = min(int(b.x_max + mx), w), min(int(b.y_max + my), h)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            crop = img[y0:y1, x0:x1]
            scale = CACHE_HEIGHT / crop.shape[0]
            crop = cv2.resize(
                crop,
                (max(4, round(crop.shape[1] * scale)), CACHE_HEIGHT),
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
            )
            name = f"{rec.source}__{rec.image_id.replace('/', '__')}__{i}.png"
            cv2.imwrite(str(cache_dir / name), crop)
            rows.append(
                {
                    "crop": name,
                    "text": p.text,
                    "layout": p.layout.value,
                    "source": rec.source,
                    "split": rec.split,
                    "light": rec.attributes.get("light", "unknown"),
                    "uid": rec.uid,
                    "plate_idx": i,
                    "box_h": round(b.height, 1),
                    "valid": int(parse(p.text or "").is_valid),
                }
            )
    with index_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("cached %d plate crops in %s", len(rows), cache_dir)
    return index_path


def read_index(index_path: Path, split: str | None = None) -> list[dict[str, str]]:
    """Read cache index rows, optionally filtered by split."""
    with index_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if split is None or r["split"] == split]


@dataclass(frozen=True)
class Sample:
    """One dataset item (tensors are built in ``__getitem__``)."""

    image: torch.Tensor
    target: torch.Tensor
    text: str
    meta: dict[str, str]


class PlateCropDataset(Dataset):
    """Cached plate crops with optional augmentation."""

    def __init__(
        self,
        cache_dir: Path,
        rows: list[dict[str, str]],
        height: int,
        width: int,
        augment: OcrAugment | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.rows = rows
        self.height = height
        self.width = width
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def load(self, idx: int) -> np.ndarray:
        """Return the crop for ``idx`` tightened to the plate box (margin removed) or jittered."""
        img = cv2.imread(str(self.cache_dir / self.rows[idx]["crop"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.rows[idx]["crop"])
        if self.augment is not None:
            return self.augment(img, margin=CACHE_MARGIN)
        return center_crop_margin(img, CACHE_MARGIN, keep=0.05)

    def __getitem__(self, idx: int) -> Sample:
        row = self.rows[idx]
        return Sample(
            image=to_tensor(self.load(idx), self.height, self.width),
            target=torch.tensor(encode(row["text"]), dtype=torch.long),
            text=row["text"],
            meta=row,
        )


def center_crop_margin(img: np.ndarray, margin: float, keep: float) -> np.ndarray:
    """Remove the stored margin, keeping ``keep`` of the box size on each side."""
    h, w = img.shape[:2]
    bw, bh = w / (1 + 2 * margin), h / (1 + 2 * margin)
    dx, dy = (margin - keep) * bw, (margin - keep) * bh
    return img[int(dy) : int(h - dy), int(dx) : int(w - dx)]


class Batch(TypedDict):
    """A collated batch: stacked images plus concatenated CTC targets."""

    images: torch.Tensor  # [B, 3, H, W], RGB in [0, 1]
    targets: torch.Tensor  # all label ids, concatenated
    target_lengths: torch.Tensor  # [B]
    texts: list[str]
    meta: list[dict[str, str]]


def collate(batch: list[Sample]) -> Batch:
    """Stack images; concatenate CTC targets with their lengths."""
    return {
        "images": torch.stack([s.image for s in batch]),
        "targets": torch.cat([s.target for s in batch]),
        "target_lengths": torch.tensor([len(s.target) for s in batch], dtype=torch.long),
        "texts": [s.text for s in batch],
        "meta": [s.meta for s in batch],
    }


def layout_balanced_sampler(
    rows: list[dict[str, str]], two_line_boost: float, seed: int
) -> WeightedRandomSampler:
    """Oversample two-line plates (minority layout) by ``two_line_boost``."""
    weights = [two_line_boost if r["layout"] == "two_line" else 1.0 for r in rows]
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(rows), replacement=True, generator=gen)


class SynthPlateDataset(Dataset):
    """On-the-fly synthetic plates; :meth:`set_epoch` shifts indices so every epoch sees new plates."""

    def __init__(
        self,
        length: int,
        height: int,
        width: int,
        augment: OcrAugment,
        seed: int,
        two_line_ratio: float,
        style_p: tuple[float, ...] | None = None,
    ) -> None:
        from anpr.train.synth import SynthPlates

        self.length = length
        self.height = height
        self.width = width
        self.augment = augment
        self.generator = (
            SynthPlates(seed=seed, two_line_ratio=two_line_ratio, style_p=tuple(style_p))
            if style_p
            else SynthPlates(seed=seed, two_line_ratio=two_line_ratio)
        )
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Select a fresh block of synthetic indices for this epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Sample:
        img, text, layout = self.generator(self.epoch * self.length + idx)
        img = self.augment(img, margin=CACHE_MARGIN)
        meta = {"layout": layout, "source": "synthetic", "split": "train", "text": text}
        return Sample(
            to_tensor(img, self.height, self.width), torch.tensor(encode(text), dtype=torch.long), text, meta
        )
