"""Cheap per-image quality statistics used by the EDA.

All statistics are computed on a downscaled grayscale copy (long side 512 px)
so the full EDA over ~1-2k 1080p images runs in well under a minute on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

STAT_LONG_SIDE = 512


@dataclass(frozen=True)
class ImageStats:
    """Global quality statistics for one image."""

    readable: bool
    decoded_width: int = 0
    decoded_height: int = 0
    brightness: float = float("nan")  # mean gray level, 0-255
    contrast: float = float("nan")  # gray-level std
    sharpness: float = float("nan")  # variance of the Laplacian (higher = sharper)
    dhash: int = 0  # 64-bit difference hash for near-duplicate detection


def dhash(gray: np.ndarray, hash_size: int = 8) -> int:
    """64-bit difference hash: robust to rescaling and mild recompression."""
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return int(sum(1 << i for i, v in enumerate(diff.flatten()) if v))


def hamming(a: int, b: int) -> int:
    """Count the differing bits between two hashes."""
    return (a ^ b).bit_count()


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian - a standard blur/defocus proxy."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_image_stats(path: Path) -> ImageStats:
    """Decode ``path`` and compute :class:`ImageStats` (``readable=False`` on failure)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return ImageStats(readable=False)
    h, w = img.shape[:2]
    scale = STAT_LONG_SIDE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return ImageStats(
        readable=True,
        decoded_width=w,
        decoded_height=h,
        brightness=float(img.mean()),
        contrast=float(img.std()),
        sharpness=sharpness(img),
        dhash=dhash(img),
    )


def crop_sharpness(image_bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Laplacian variance inside a plate crop, height-normalised to 32 px.

    Normalising the height makes values comparable between tiny and large
    plates (raw Laplacian variance grows with resolution).
    """
    x0, y0, x1, y1 = box
    crop = image_bgr[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)]
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return float("nan")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    scale = 32.0 / gray.shape[0]
    gray = cv2.resize(gray, (max(2, round(gray.shape[1] * scale)), 32), interpolation=cv2.INTER_AREA)
    return sharpness(gray)
