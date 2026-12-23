"""Cascaded ANPR inference: vehicles -> plates (on full-res vehicle crops) -> OCR -> grammar.

This is the reference (PyTorch / Ultralytics) implementation of the deployed
pipeline; on the Orin NX the same three stages run as TensorRT engines inside
DeepStream (see docs/task2_model_and_edge.md). Keeping the logic here lets the
evaluation in Task 3 score exactly what would be deployed.

Stage contracts:

1. **Vehicle detector** on the frame resized to ``vehicle_imgsz`` (long side).
2. For each vehicle, a crop is taken from the **original full-resolution
   frame** (EDA: MLFF plates are ~12-20 px tall at 1080p - downscaling first
   would destroy them), padded by ``vehicle_pad``.
3. **Plate detector** on each vehicle crop. If the frame has no vehicle
   detections, the plate detector also runs on the whole frame. With
   ``whole_frame=True`` (the default, chosen in the Task 3 evaluation) it
   *always* runs on the whole frame as well, so a plate is not lost when the
   vehicle detector finds some other vehicle but not this one: +20 points of
   end-to-end exact match on near-field images, and +2 points of recall on
   highway video. Candidates from all crops are merged by NMS, because
   overlapping vehicle boxes (a car in front of a truck) would otherwise read
   the same plate twice.
4. **OCR** on each plate crop; per-plate confidence = mean of the per-step max
   probability over emitted (non-blank) steps.
5. **Grammar repair** of 0/O, 8/B, ... confusions; both raw and repaired text
   are returned so the evaluation can measure each step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from anpr.data.plate_text import parse, repair
from anpr.data.schema import BBox
from anpr.models.charset import BLANK, collapse, ids_to_text
from anpr.models.export import load_ocr
from anpr.models.ocr import FoldCTCRecognizer, to_tensor

if TYPE_CHECKING:  # typing only; ultralytics is imported lazily at runtime
    from ultralytics import YOLO


@dataclass
class PlateRead:
    """One recognised plate."""

    bbox: BBox  # in full-frame pixels
    det_conf: float
    raw_text: str
    text: str  # after grammar repair
    ocr_conf: float
    valid: bool


@dataclass
class VehicleRead:
    """One vehicle and the plates found on it (usually 0 or 1)."""

    bbox: BBox | None  # None for plates found by the whole-frame fallback
    category: str
    det_conf: float
    plates: list[PlateRead] = field(default_factory=list)


def ocr_with_confidence(model: FoldCTCRecognizer, crops: list[np.ndarray]) -> list[tuple[str, float]]:
    """Greedy CTC decode with a per-plate confidence score."""
    if not crops:
        return []
    cfg = model.cfg
    batch = torch.stack([to_tensor(c, cfg.height, cfg.width) for c in crops])
    with torch.no_grad():
        probs = model(batch).exp()  # [T, B, K]
    best_p, best_id = probs.max(dim=-1)
    out = []
    for b in range(batch.shape[0]):
        path = best_id[:, b].tolist()
        emitted = [best_p[t, b].item() for t, k in enumerate(path) if k != BLANK]
        out.append((ids_to_text(collapse(path, BLANK)), float(np.mean(emitted)) if emitted else 0.0))
    return out


class AnprPipeline:
    """Three-stage cascade with configurable sizes and thresholds."""

    def __init__(
        self,
        vehicle_weights: Path,
        plate_weights: Path,
        ocr_checkpoint: Path,
        vehicle_imgsz: int = 640,
        plate_imgsz: int = 512,
        vehicle_conf: float = 0.25,
        plate_conf: float = 0.25,
        vehicle_pad: float = 0.05,
        plate_margin: float = 0.05,
        device: str = "cpu",
        whole_frame: bool = True,
        nms_iou: float = 0.5,
        nms_containment: float | None = None,
    ) -> None:
        from ultralytics import YOLO

        self.vehicle_model = YOLO(str(vehicle_weights))
        self.plate_model = YOLO(str(plate_weights))
        self.ocr = load_ocr(ocr_checkpoint)
        self.vehicle_imgsz, self.plate_imgsz = vehicle_imgsz, plate_imgsz
        self.vehicle_conf, self.plate_conf = vehicle_conf, plate_conf
        self.vehicle_pad, self.plate_margin = vehicle_pad, plate_margin
        self.device = device
        self.whole_frame, self.nms_iou, self.nms_containment = whole_frame, nms_iou, nms_containment

    def _detect(
        self, model: YOLO, image: np.ndarray, imgsz: int, conf: float
    ) -> list[tuple[BBox, int, float]]:
        res = model.predict(image, imgsz=imgsz, conf=conf, device=self.device, verbose=False)[0]
        out = []
        for xyxy, c, s in zip(
            res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist(), strict=True
        ):
            out.append((BBox(*xyxy), int(c), float(s)))
        return out

    def _plates_in(self, frame: np.ndarray, region: BBox | None) -> list[tuple[BBox, float]]:
        h, w = frame.shape[:2]
        if region is None:
            x0, y0, crop = 0, 0, frame
        else:
            px, py = region.width * self.vehicle_pad, region.height * self.vehicle_pad
            x0, y0 = int(max(region.x_min - px, 0)), int(max(region.y_min - py, 0))
            x1, y1 = int(min(region.x_max + px, w)), int(min(region.y_max + py, h))
            crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return []
        found = self._detect(self.plate_model, crop, self.plate_imgsz, self.plate_conf)
        return [(BBox(b.x_min + x0, b.y_min + y0, b.x_max + x0, b.y_max + y0), s) for b, _, s in found]

    def _read(self, frame: np.ndarray, plates: list[tuple[BBox, float]]) -> list[PlateRead]:
        h, w = frame.shape[:2]
        crops = []
        for b, _ in plates:
            mx, my = b.width * self.plate_margin, b.height * self.plate_margin
            crops.append(
                frame[
                    int(max(b.y_min - my, 0)) : int(min(b.y_max + my, h)),
                    int(max(b.x_min - mx, 0)) : int(min(b.x_max + mx, w)),
                ]
            )
        reads = []
        for (b, s), (raw, conf) in zip(plates, ocr_with_confidence(self.ocr, crops), strict=True):
            fix = repair(raw)
            text = fix.text if fix else raw
            reads.append(PlateRead(b, s, raw, text, conf, parse(text).is_valid))
        return reads

    def __call__(self, frame: np.ndarray) -> list[VehicleRead]:
        """Run the cascade on one BGR frame."""
        vehicles = self._detect(self.vehicle_model, frame, self.vehicle_imgsz, self.vehicle_conf)
        names = self.vehicle_model.names
        cands: list[tuple[BBox, float]] = []
        for b, _, _ in vehicles:
            cands += self._plates_in(frame, b)
        if self.whole_frame or not vehicles:
            cands += self._plates_in(frame, None)
        h, w = frame.shape[:2]
        cands = [(c, s) for b, s in cands if (c := clip_box(b, w, h)).width >= 2 and c.height >= 2]
        kept = nms(cands, self.nms_iou, self.nms_containment)
        # Each plate goes to the smallest vehicle that contains its centre, else to the "no vehicle" bucket.
        owner = [owning_vehicle(p, [v[0] for v in vehicles]) for p, _ in kept]
        out = [VehicleRead(b, names[c], s) for b, c, s in vehicles]
        orphan = VehicleRead(None, "unknown", 0.0)
        reads = self._read(frame, kept)
        for read, k in zip(reads, owner, strict=True):
            (out[k] if k is not None else orphan).plates.append(read)
        if orphan.plates or not vehicles:
            out.append(orphan)
        return out


def clip_box(box: BBox, width: int, height: int) -> BBox:
    """Clip a box to the image."""
    return BBox(
        min(max(box.x_min, 0.0), width),
        min(max(box.y_min, 0.0), height),
        min(max(box.x_max, 0.0), width),
        min(max(box.y_max, 0.0), height),
    )


def containment(a: BBox, b: BBox) -> float:
    """Share of the smaller box's area that lies inside the other box."""
    ix = max(0.0, min(a.x_max, b.x_max) - max(a.x_min, b.x_min))
    iy = max(0.0, min(a.y_max, b.y_max) - max(a.y_min, b.y_min))
    return ix * iy / max(min(a.area, b.area), 1e-9)


def nms(
    cands: list[tuple[BBox, float]], iou: float, contain: float | None = None
) -> list[tuple[BBox, float]]:
    """Greedy non-maximum suppression over ``(box, score)`` pairs, highest score first.

    With ``contain`` set, a box is also suppressed when that share of the
    smaller of the two boxes lies inside an already kept box - this removes
    the partial boxes (one line of a two-line plate, half a plate) that
    plain IoU-NMS keeps because their IoU with the full box is low.
    """
    kept: list[tuple[BBox, float]] = []
    for box, s in sorted(cands, key=lambda c: -c[1]):
        if all(box.iou(k) < iou and (contain is None or containment(box, k) < contain) for k, _ in kept):
            kept.append((box, s))
    return kept


def owning_vehicle(plate: BBox, vehicles: list[BBox]) -> int | None:
    """Index of the smallest vehicle box containing the plate centre (``None`` if none)."""
    cx, cy = plate.center
    inside = [i for i, v in enumerate(vehicles) if v.contains_point(cx, cy)]
    return min(inside, key=lambda i: vehicles[i].area) if inside else None


def load_image(path: Path) -> np.ndarray:
    """Read a BGR image or raise."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img
