"""Pascal VOC XML parsing (with CVAT-style ``<attributes>`` support)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from anpr.data.schema import BBox


@dataclass
class VocObject:
    """One ``<object>`` element of a VOC file."""

    name: str
    bbox: BBox
    attributes: dict[str, str] = field(default_factory=dict)


@dataclass
class VocAnnotation:
    """A parsed VOC annotation file."""

    filename: str
    width: int
    height: int
    objects: list[VocObject]


def _text(elem: ET.Element | None, default: str = "") -> str:
    return elem.text.strip() if elem is not None and elem.text else default


def _object_attributes(obj: ET.Element) -> dict[str, str]:
    """Collect attributes from both common VOC extensions.

    * CVAT: ``<attributes><attribute><name>k</name><value>v</value></attribute>``
    * Flat: any extra child tag of ``<object>``, e.g. ``<number_plate_text>``.
    """
    attrs: dict[str, str] = {}
    for attr in obj.iter("attribute"):
        key = _text(attr.find("name"))
        if key:
            attrs[key] = _text(attr.find("value"))
    standard = {"name", "pose", "truncated", "difficult", "occluded", "bndbox", "attributes"}
    for child in obj:
        if child.tag not in standard and len(child) == 0:
            attrs.setdefault(child.tag, _text(child))
    return attrs


def parse_voc(xml_path: Path) -> VocAnnotation:
    """Parse a single Pascal VOC XML file.

    Raises:
        ValueError: if the file has no ``<size>`` block (cannot validate boxes).

    """
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"{xml_path}: missing <size>")
    width = int(float(_text(size.find("width"), "0")))
    height = int(float(_text(size.find("height"), "0")))
    objects: list[VocObject] = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        box = BBox(
            float(_text(bnd.find("xmin"), "nan")),
            float(_text(bnd.find("ymin"), "nan")),
            float(_text(bnd.find("xmax"), "nan")),
            float(_text(bnd.find("ymax"), "nan")),
        )
        objects.append(VocObject(_text(obj.find("name")), box, _object_attributes(obj)))
    return VocAnnotation(
        filename=_text(root.find("filename"), xml_path.with_suffix(".jpg").name),
        width=width,
        height=height,
        objects=objects,
    )
