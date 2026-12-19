"""Parser for the Kaggle *Indian vehicle license plate dataset* (Sai Sirisha N. et al.).

Three sub-collections, each a folder of images + Pascal VOC XML::

    State-wise_OLX/<STATE>/<STATE><n>.jpg   used-car listing photos, all states
    google_images/*.jpg                     web images (mixed vehicles)
    video_images/video<k>_<frame>.jpg       frames sampled from road videos

Quirk: the plate transcription is stored as the VOC object *name*
(``<name>RJ14CM3730</name>``) rather than as a class label + attribute.

Leakage hazard: consecutive frames of one video are near-identical, so every
frame gets a ``group`` attribute (``video3`` for ``video3_1130.jpg``) and the
splitter keeps a whole group on one side.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from anpr.data.layout import DEFAULT_AR_THRESHOLD
from anpr.data.parsers.common import find_image, image_size, make_plate
from anpr.data.parsers.voc import parse_voc
from anpr.data.schema import ImageRecord

logger = logging.getLogger(__name__)

SOURCE = "saisirishan_plates"
SUBSETS = ("State-wise_OLX", "google_images", "video_images")
_VIDEO_RE = re.compile(r"^(video\d+)_\d+", re.IGNORECASE)
_GENERIC_NAMES = {"number_plate", "license_plate", "licence_plate", "plate", "numberplate"}


def _group_for(subset: str, stem: str) -> str:
    """Return the leakage group of an image (one video = one group)."""
    if subset == "video_images":
        m = _VIDEO_RE.match(stem)
        if m:
            return m.group(1).lower()
    return stem


def parse(root: Path, ar_threshold: float = DEFAULT_AR_THRESHOLD) -> list[ImageRecord]:
    """Parse every XML under the three sub-collections."""
    records: list[ImageRecord] = []
    found_any = False
    for subset in SUBSETS:
        for xml_path in sorted((root / subset).rglob("*.xml")):
            found_any = True
            try:
                ann = parse_voc(xml_path)
            except (ValueError, OSError) as exc:
                logger.warning("skipping %s: %s", xml_path, exc)
                continue
            directory = xml_path.parent
            path = find_image(directory, Path(ann.filename).name) or find_image(directory, xml_path.stem)
            missing = path is None
            path = path or directory / Path(ann.filename).name
            width, height = ann.width, ann.height
            if (width <= 0 or height <= 0) and not missing:
                width, height = image_size(path)
            plates = []
            for obj in ann.objects:
                text = None if obj.name.strip().lower() in _GENERIC_NAMES else obj.name
                plates.append(make_plate(obj.bbox, text, ar_threshold=ar_threshold))
            rel = xml_path.relative_to(root).with_suffix("")
            records.append(
                ImageRecord(
                    source=SOURCE,
                    image_id=rel.as_posix(),
                    path=path,
                    width=width,
                    height=height,
                    plates=plates,
                    attributes={
                        "subset": subset,
                        "group": f"{subset}/{_group_for(subset, xml_path.stem)}",
                        "xml_filename_matches": str(Path(ann.filename).stem == xml_path.stem),
                    },
                )
            )
    if not found_any:
        raise FileNotFoundError(f"no VOC files under {root}/{{{','.join(SUBSETS)}}}")
    return records
