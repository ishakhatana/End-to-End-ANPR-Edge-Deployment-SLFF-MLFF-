"""Near-duplicate clustering used to make train/val splits leakage-free.

Web-scraped plate datasets often contain the same photo under several file
names, and video-derived sets contain near-identical consecutive frames. If
two copies land on different sides of the split, validation accuracy is
inflated. We hash every image (64-bit dHash), link pairs within
``max_bits`` Hamming distance, and give each connected component a shared
``group`` attribute that :func:`anpr.data.splits.assign_splits` respects.

Hashes are cached in ``<data_root>/.dhash_cache.json`` keyed by path, size
and mtime, so repeated runs do not decode images again.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from anpr.data.schema import ImageRecord

logger = logging.getLogger(__name__)

DEFAULT_MAX_BITS = 4


def image_dhash(path: Path, hash_size: int = 8) -> int | None:
    """Compute the 64-bit difference hash of an image file (``None`` if unreadable)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, v in enumerate(bits) if v))


def _cache_key(path: Path) -> str:
    st = path.stat()
    return f"{path}|{st.st_size}|{int(st.st_mtime)}"


def compute_hashes(records: list[ImageRecord], cache: Path | None = None) -> list[int | None]:
    """DHash for every record, using/refreshing an optional JSON cache."""
    store: dict[str, int] = {}
    if cache and cache.is_file():
        try:
            store = json.loads(cache.read_text())
        except (OSError, ValueError):
            store = {}
    keys = [_cache_key(r.path) if r.path and r.path.is_file() else "" for r in records]
    todo = [i for i, k in enumerate(keys) if k and k not in store]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, h in zip(todo, pool.map(lambda i: image_dhash(records[i].path), todo), strict=True):
            if h is not None:
                store[keys[i]] = h
    if cache and todo:
        cache.write_text(json.dumps(store))
    return [store.get(k) if k else None for k in keys]


def cluster_duplicates(hashes: list[int | None], max_bits: int = DEFAULT_MAX_BITS) -> list[int]:
    """Union-find over hash pairs within ``max_bits``; returns a cluster id per item."""
    parent = list(range(len(hashes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    valid = [i for i, h in enumerate(hashes) if h is not None]
    arr = np.array([hashes[i] for i in valid], dtype=np.uint64)
    for a in range(len(arr) - 1):
        x = np.bitwise_xor(arr[a + 1 :], arr[a])
        dist = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        for b in np.nonzero(dist <= max_bits)[0]:
            ra, rb = find(valid[a]), find(valid[a + 1 + int(b)])
            if ra != rb:
                parent[rb] = ra
    return [find(i) for i in range(len(hashes))]


def merge_duplicate_groups(
    records: list[ImageRecord],
    cache: Path | None = None,
    max_bits: int = DEFAULT_MAX_BITS,
    link_same_plate: bool = True,
) -> int:
    """Assign a shared ``group`` to records that must not straddle the split.

    Three relations are merged into connected components (within a source):
    pre-existing groups (e.g. one video), near-duplicate pixels (dHash), and -
    with ``link_same_plate`` - the same registration number, because two
    different photos of one vehicle still let a model memorise that plate.
    Returns the number of records whose group changed.
    """
    hashes = compute_hashes(records, cache)
    clusters = cluster_duplicates(hashes, max_bits)
    # Union duplicate clusters with pre-existing groups.
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for rec, cl in zip(records, clusters, strict=True):
        base = f"{rec.source}/{rec.attributes.get('group', rec.image_id)}"
        links = [f"{rec.source}/dup{cl}"]
        if link_same_plate:
            links += [f"{rec.source}/plate:{p.text}" for p in rec.plates if p.text]
        for link in links:
            a, b = find(base), find(link)
            if a != b:
                parent[b] = a
    changed = 0
    for rec in records:
        root = find(f"{rec.source}/{rec.attributes.get('group', rec.image_id)}")
        new = root.split("/", 1)[1]
        if rec.attributes.get("group", rec.image_id) != new:
            changed += 1
        rec.attributes["group"] = new
    logger.info("dedup: %d records moved into shared near-duplicate groups", changed)
    return changed
