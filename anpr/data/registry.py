"""Dataset registry: where each source lives and how to parse it.

Adding a new source = one parser module + one entry here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from anpr.data.audit import DEFAULT_AUDIT_FILE, apply_layout_audit, load_layout_audit
from anpr.data.dedup import merge_duplicate_groups
from anpr.data.parsers import datacluster, saisirishan, uvh26, witvix
from anpr.data.schema import ImageRecord
from anpr.data.splits import assign_splits

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSpec:
    """Static description of one data source."""

    key: str
    title: str
    role: str  # which pipeline stage(s) it supervises
    license: str
    url: str
    parser: Callable[[Path], list[ImageRecord]]


DATASETS: dict[str, DatasetSpec] = {
    uvh26.SOURCE: DatasetSpec(
        key=uvh26.SOURCE,
        title="UVH-26 (IISc AIM, Bengaluru Safe-City CCTV) - subset",
        role="vehicle detection",
        license="CC BY 4.0",
        url="https://huggingface.co/datasets/iisc-aim/UVH-26",
        parser=uvh26.parse,
    ),
    witvix.SOURCE: DatasetSpec(
        key=witvix.SOURCE,
        title="Witvix Indian Truck License Plates (LPD+LPR) sample",
        role="plate detection + OCR (two-line heavy, day/night)",
        license="CC BY-NC 4.0",
        url="https://www.kaggle.com/datasets/witvixsystem/indian-truck-license-plates-sample",
        parser=witvix.parse,
    ),
    saisirishan.SOURCE: DatasetSpec(
        key=saisirishan.SOURCE,
        title="Indian vehicle license plate dataset (Sai Sirisha N. et al., Kaggle)",
        role="plate detection + OCR (all states, mostly cars, video frames)",
        license="CC BY-NC-ND 4.0",
        url="https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset",
        parser=saisirishan.parse,
    ),
    datacluster.SOURCE: DatasetSpec(
        key=datacluster.SOURCE,
        title="DataCluster Labs Indian Number Plates sample",
        role="plate detection + OCR (2W/3W/car/truck/tractor)",
        license="CC BY-NC-ND 4.0 (evaluation / non-commercial research)",
        url="https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset",
        parser=datacluster.parse,
    ),
}


def load_all(
    data_root: Path,
    sources: list[str] | None = None,
    val_fraction: float = 0.2,
    dedup_groups: bool = True,
    audit_file: Path | None = DEFAULT_AUDIT_FILE,
) -> list[ImageRecord]:
    """Parse every available source under ``data_root/<key>`` and assign splits.

    Missing sources are skipped with a warning so that a partial download still
    produces an EDA report. With ``dedup_groups`` (default) near-duplicate
    images are merged into one leakage group before splitting, so the same
    photo (re-uploaded under another name, or consecutive video frames) can
    never sit in both train and val.
    """
    records: list[ImageRecord] = []
    for key in sources or list(DATASETS):
        spec = DATASETS[key]
        src_root = data_root / key
        if not src_root.exists():
            logger.warning("source %s not found at %s - skipped", key, src_root)
            continue
        try:
            parsed = spec.parser(src_root)
        except FileNotFoundError as exc:
            logger.warning("source %s incomplete: %s", key, exc)
            continue
        logger.info("parsed %d images from %s", len(parsed), key)
        records.extend(parsed)
    if audit_file is not None:
        n = apply_layout_audit(records, load_layout_audit(audit_file))
        logger.info("layout audit applied to %d plates", n)
    if dedup_groups:
        merge_duplicate_groups(records, cache=data_root / ".dhash_cache.json")
    return assign_splits(records, val_fraction=val_fraction)
