"""Canonical vehicle taxonomy shared by all sources.

Source datasets use different class vocabularies (UVH-26 has 14 fine-grained
Indian classes; other sets use COCO-like names). For tolling we care about
classes that (a) map to toll categories and (b) predict plate layout:
two-wheelers, three-wheelers and heavy vehicles mostly carry two-line plates,
cars mostly single-line. Fine-grained car body types (hatchback/sedan/SUV/MUV)
are merged because they share plate geometry and toll class.
"""

from __future__ import annotations

CANONICAL_VEHICLE_CLASSES: tuple[str, ...] = (
    "two_wheeler",
    "three_wheeler",
    "car",
    "van_lcv",
    "bus",
    "truck",
    "bicycle",
    "other",
)

# Lower-cased source label -> canonical class.
_SOURCE_TO_CANONICAL: dict[str, str] = {
    # UVH-26
    "cycle": "bicycle",
    "2-wheeler": "two_wheeler",
    "two-wheeler": "two_wheeler",
    "3-wheeler": "three_wheeler",
    "three-wheeler": "three_wheeler",
    "others": "other",
    "lcv": "van_lcv",
    "van": "van_lcv",
    "tempo-traveller": "van_lcv",
    "hatchback": "car",
    "sedan": "car",
    "suv": "car",
    "muv": "car",
    "mini-bus": "bus",
    "bus": "bus",
    "truck": "truck",
    "other": "other",
    # Generic / COCO-like / DataCluster-style names
    "bicycle": "bicycle",
    "motorcycle": "two_wheeler",
    "motorbike": "two_wheeler",
    "bike": "two_wheeler",
    "scooter": "two_wheeler",
    "two_wheeler": "two_wheeler",
    "auto": "three_wheeler",
    "autorickshaw": "three_wheeler",
    "auto_rickshaw": "three_wheeler",
    "three_wheeler": "three_wheeler",
    "car": "car",
    "jeep": "car",
    "taxi": "car",
    "tractor": "truck",
    "lorry": "truck",
    "tanker": "truck",
    "pickup": "van_lcv",
    "minibus": "bus",
}


def to_canonical(source_label: str) -> str:
    """Map a source class name to the canonical taxonomy (``other`` if unknown)."""
    key = source_label.strip().lower().replace("_", "-")
    if key in _SOURCE_TO_CANONICAL:
        return _SOURCE_TO_CANONICAL[key]
    key = key.replace("-", "_")
    return _SOURCE_TO_CANONICAL.get(key, "other")
