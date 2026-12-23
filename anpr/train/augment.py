"""OCR augmentations targeted at the failure modes found in the EDA.

Each transform maps to a measured property of the data or of deployment:

* box jitter (mostly outward, within the margin) -> imperfect plate-detector boxes
* small rotation + perspective                -> MLFF side-lane yaw / camera tilt
* down-then-up sampling                       -> plates only 12-20 px tall in MLFF
* motion blur + Gaussian blur                 -> 100 km/h traffic, defocus
* brightness / contrast / gamma, IR-like gray -> night photos (43% of trucks)
* JPEG-like noise                             -> compressed camera streams

No horizontal flips: they produce mirror-image characters.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class OcrAugment:
    """Randomised plate-crop augmentation (numpy/OpenCV, BGR uint8 in and out)."""

    jitter_out: float = 0.10  # max box growth per edge (loose detector boxes), fraction of plate size
    jitter_in: float = 0.03  # max box shrink per edge - kept small so characters are not cut off
    max_rotate_deg: float = 5.0
    perspective: float = 0.06
    p_lowres: float = 0.35
    p_blur: float = 0.3
    p_photometric: float = 0.8
    p_gray: float = 0.15
    p_noise: float = 0.3
    seed: int | None = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def __call__(self, img: np.ndarray, margin: float) -> np.ndarray:
        """Augment a cached crop that has ``margin`` of context around the plate."""
        img = self._jitter_crop(img, margin)
        img = self._geometric(img)
        if self.rng.random() < self.p_lowres:
            img = self._lowres(img)
        if self.rng.random() < self.p_blur:
            img = self._blur(img)
        if self.rng.random() < self.p_photometric:
            img = self._photometric(img)
        if self.rng.random() < self.p_gray:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if self.rng.random() < self.p_noise:
            noise = self.rng.normal(0, self.rng.uniform(3, 12), img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img

    def _jitter_crop(self, img: np.ndarray, margin: float) -> np.ndarray:
        h, w = img.shape[:2]
        bw, bh = w / (1 + 2 * margin), h / (1 + 2 * margin)
        lo, hi = -self.jitter_out, self.jitter_in
        x0 = margin * bw + self.rng.uniform(lo, hi) * bw
        x1 = w - margin * bw - self.rng.uniform(lo, hi) * bw
        y0 = margin * bh + self.rng.uniform(lo, hi) * bh
        y1 = h - margin * bh - self.rng.uniform(lo, hi) * bh
        x0, y0 = int(np.clip(x0, 0, w - 2)), int(np.clip(y0, 0, h - 2))
        x1, y1 = int(np.clip(x1, x0 + 2, w)), int(np.clip(y1, y0 + 2, h))
        return img[y0:y1, x0:x1]

    def _geometric(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        angle = self.rng.uniform(-self.max_rotate_deg, self.max_rotate_deg)
        p = self.perspective
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        dst = src + self.rng.uniform(-p, p, (4, 2)).astype(np.float32) * np.array([w, h], dtype=np.float32)
        m = cv2.getPerspectiveTransform(src, dst)
        rot = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), [0, 0, 1]])
        return cv2.warpPerspective(img, rot @ m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    def _lowres(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        target_h = int(self.rng.uniform(10, 24))
        if target_h >= h:
            return img
        s = target_h / h
        small = cv2.resize(img, (max(4, int(w * s)), target_h), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def _blur(self, img: np.ndarray) -> np.ndarray:
        if self.rng.random() < 0.5:
            k = int(self.rng.choice([3, 5, 7]))
            kernel = np.zeros((k, k), np.float32)
            kernel[k // 2, :] = 1.0 / k  # horizontal motion blur
            return cv2.filter2D(img, -1, kernel)
        return cv2.GaussianBlur(img, (0, 0), self.rng.uniform(0.5, 1.5))

    def _photometric(self, img: np.ndarray) -> np.ndarray:
        alpha = self.rng.uniform(0.6, 1.4)  # contrast
        beta = self.rng.uniform(-40, 40)  # brightness
        out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        gamma = self.rng.uniform(0.7, 1.5)
        lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255).astype(np.uint8)
        return cv2.LUT(out, lut)
