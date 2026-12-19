"""Deterministic, stratified train/val splitting.

Sources without an official split are split here. Design choices:

* **Deterministic**: ranking by a SHA-1 of the record uid (not ``random``)
  makes the split identical on every machine and stable when new images are
  added - existing images never change sides.
* **Stratified**: within each stratum (by default the dominant plate layout of
  the image) the lowest-hash ``val_fraction`` goes to val, so rare two-line or
  single-line plates are represented in both splits.
* **Group-aware**: records sharing ``attributes["group"]`` (e.g. frames of one
  video) always land on the same side, so near-identical frames cannot leak
  from train into val. The stratum of a group is taken from its first member.
* **Official splits win**: records whose ``split`` is already set (UVH-26) are
  left untouched.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable

from anpr.data.schema import ImageRecord, PlateLayout


def stable_hash(key: str) -> int:
    """Platform-independent 64-bit hash of a string."""
    return int.from_bytes(hashlib.sha1(key.encode("utf-8")).digest()[:8], "big")


def dominant_layout(record: ImageRecord) -> str:
    """Most common plate layout in an image (``none`` if no plates)."""
    if not record.plates:
        return "none"
    counts = Counter(p.layout.value for p in record.plates)
    # Prefer two-line on ties: it is the rarer, harder class.
    best = max(counts.items(), key=lambda kv: (kv[1], kv[0] == PlateLayout.TWO_LINE.value))
    return best[0]


def assign_splits(
    records: Iterable[ImageRecord],
    val_fraction: float = 0.2,
    stratum: Callable[[ImageRecord], str] = dominant_layout,
) -> list[ImageRecord]:
    """Assign ``train``/``val`` to records that have no split yet (in place)."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    records = list(records)
    # 1) collect leakage groups (default: every image is its own group)
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        if rec.split in ("", "unassigned"):
            groups[group_key(rec)].append(rec)
    # 2) stratify groups, rank by hash, send the lowest-ranked fraction to val
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key, members in groups.items():
        strata[(members[0].source, stratum(members[0]))].append(key)
    for keys in strata.values():
        keys.sort(key=stable_hash)
        n_images = sum(len(groups[k]) for k in keys)
        target = round(n_images * val_fraction)
        if n_images >= 2:
            target = max(1, target)
        taken = 0
        for key in keys:
            side = "val" if taken < target else "train"
            for rec in groups[key]:
                rec.split = side
            if side == "val":
                taken += len(groups[key])
    return records


def group_key(record: ImageRecord) -> str:
    """Leakage group of a record (``source/group`` attribute, else its uid)."""
    group = record.attributes.get("group")
    return f"{record.source}/{group}" if group else record.uid
