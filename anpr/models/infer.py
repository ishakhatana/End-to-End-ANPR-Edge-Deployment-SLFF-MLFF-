"""Run the deployed ANPR cascade on images and write annotated results.

For every input image this writes ``<out>/<name>.jpg`` (vehicle boxes in
blue with their class, plate boxes in green when the read passes the Indian
plate format and in orange when it does not, each labelled with the text)
and appends one JSON line to ``<out>/results.jsonl``.

Usage::

    python -m anpr.models.infer path/to/image.jpg path/to/folder --out reports/infer
    docker compose run --rm infer          # reads ./input, writes ./reports/infer
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from anpr.models.pipeline import AnprPipeline, VehicleRead, load_image

logger = logging.getLogger("anpr.infer")

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_CKPTS = {
    "vehicle": Path("checkpoints/vehicle_yolo11n_640_best.pt"),
    "plate": Path("checkpoints/plate_yolo11n_512_v2_best.pt"),
    "ocr": Path("checkpoints/ocr_fold_ctc_best.pt"),
}
VEHICLE_BGR, VALID_BGR, INVALID_BGR = (220, 120, 40), (60, 170, 60), (40, 140, 240)


def collect_images(inputs: list[Path]) -> list[Path]:
    """Expand files and folders (recursively) into a sorted list of image paths."""
    out: list[Path] = []
    for p in inputs:
        if p.is_dir():
            out += [f for f in p.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES]
        elif p.suffix.lower() in IMAGE_SUFFIXES:
            out.append(p)
    return sorted(set(out))


def to_records(reads: list[VehicleRead]) -> list[dict]:
    """JSON-serialisable view of the pipeline output (one entry per vehicle)."""
    return [
        {
            "vehicle_box": (
                [round(v) for v in (r.bbox.x_min, r.bbox.y_min, r.bbox.x_max, r.bbox.y_max)]
                if r.bbox
                else None
            ),
            "vehicle_class": r.category,
            "vehicle_conf": round(r.det_conf, 3),
            "plates": [
                {
                    "box": [round(v) for v in (p.bbox.x_min, p.bbox.y_min, p.bbox.x_max, p.bbox.y_max)],
                    "text": p.text,
                    "raw_text": p.raw_text,
                    "valid_format": p.valid,
                    "det_conf": round(p.det_conf, 3),
                    "ocr_conf": round(p.ocr_conf, 3),
                }
                for p in r.plates
            ],
        }
        for r in reads
    ]


def _label(
    img: np.ndarray,
    text: str,
    pos: tuple[int, int],
    colour: tuple[int, int, int],
    scale: float,
    placed: list[tuple[int, int, int, int]],
) -> None:
    """Draw a filled text label at ``pos``, moved down until it overlaps no earlier label."""
    x, y = pos
    thick = max(1, int(scale * 2))
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    y = max(y, h + 4)

    def clash(top: int) -> bool:
        return any(x < x1 and x + w + 4 > x0 and top < y1 and top + h + 4 > y0 for x0, y0, x1, y1 in placed)

    while clash(y - h - 4) and y < img.shape[0]:
        y += h + 6
    placed.append((x, y - h - 4, x + w + 4, y))
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y), colour, -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, (x + 2, y - 3), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def draw(frame: np.ndarray, reads: list[VehicleRead]) -> np.ndarray:
    """Return a copy of ``frame`` with vehicles and plates drawn and labelled."""
    out = frame.copy()
    scale = max(0.5, frame.shape[1] / 1600)
    thick = max(2, int(frame.shape[1] / 600))
    placed: list[tuple[int, int, int, int]] = []
    for r in reads:
        if r.bbox is not None:
            b = r.bbox
            cv2.rectangle(out, (int(b.x_min), int(b.y_min)), (int(b.x_max), int(b.y_max)), VEHICLE_BGR, thick)
            name = f"{r.category} {r.det_conf:.2f}"
            _label(out, name, (int(b.x_min), int(b.y_min)), VEHICLE_BGR, scale * 0.8, placed)
        for p in r.plates:
            c = VALID_BGR if p.valid else INVALID_BGR
            pb = p.bbox
            cv2.rectangle(out, (int(pb.x_min), int(pb.y_min)), (int(pb.x_max), int(pb.y_max)), c, thick)
            _label(out, p.text or "?", (int(pb.x_min), int(pb.y_max) + int(30 * scale)), c, scale, placed)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="image files and/or folders")
    parser.add_argument("--out", type=Path, default=Path("reports/infer"))
    parser.add_argument("--vehicle", type=Path, default=DEFAULT_CKPTS["vehicle"])
    parser.add_argument("--plate", type=Path, default=DEFAULT_CKPTS["plate"])
    parser.add_argument("--ocr", type=Path, default=DEFAULT_CKPTS["ocr"])
    parser.add_argument(
        "--whole-frame",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also search for plates on the whole frame (default); --no-whole-frame: vehicle crops only",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    images = collect_images(args.inputs)
    if not images:
        logger.error("no images found in %s", [str(p) for p in args.inputs])
        return 1
    pipe = AnprPipeline(args.vehicle, args.plate, args.ocr, whole_frame=args.whole_frame)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for path in images:
            frame = load_image(path)
            reads = pipe(frame)
            cv2.imwrite(str(args.out / f"{path.stem}.jpg"), draw(frame, reads))
            fh.write(json.dumps({"image": str(path), "vehicles": to_records(reads)}) + "\n")
            plates = [p.text for r in reads for p in r.plates if p.valid]
            logger.info(
                "%s: %d vehicles, plates %s", path.name, sum(r.bbox is not None for r in reads), plates
            )
    logger.info("wrote %d annotated images and results.jsonl to %s", len(images), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
