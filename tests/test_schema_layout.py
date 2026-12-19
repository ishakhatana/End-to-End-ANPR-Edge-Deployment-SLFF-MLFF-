"""Tests for boxes, layout resolution, taxonomy and splitting."""

import math

import pytest

from anpr.data.layout import layout_from_aspect_ratio, layout_from_label, resolve_layout
from anpr.data.schema import BBox, ImageRecord, LayoutSource, PlateAnnotation, PlateLayout
from anpr.data.splits import assign_splits, stable_hash
from anpr.data.taxonomy import to_canonical


def test_bbox_geometry():
    b = BBox(10, 20, 110, 70)
    assert (b.width, b.height, b.area) == (100, 50, 5000)
    assert b.aspect_ratio == 2.0
    assert b.center == (60, 45)
    assert b.is_inside(200, 100)
    assert not b.is_inside(100, 100)


def test_bbox_conversions_roundtrip():
    assert BBox.from_xywh(1, 2, 3, 4) == BBox(1, 2, 4, 6)
    y = BBox.from_yolo(0.5, 0.5, 0.2, 0.1, 1000, 500)
    assert y == pytest.approx(BBox(400, 225, 600, 275)) or (y.x_min, y.y_max) == (400, 275)


def test_bbox_iou_and_degenerate():
    a = BBox(0, 0, 10, 10)
    assert a.iou(a) == 1.0
    assert a.iou(BBox(20, 20, 30, 30)) == 0.0
    assert a.iou(BBox(5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert BBox(0, 0, 0.5, 10).is_degenerate()
    assert math.isnan(BBox(0, 0, 10, 0).aspect_ratio)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("two_line", PlateLayout.TWO_LINE),
        ("Single-Line", PlateLayout.SINGLE_LINE),
        ("double", PlateLayout.TWO_LINE),
        ("", PlateLayout.UNKNOWN),
        (None, PlateLayout.UNKNOWN),
        ("weird", PlateLayout.UNKNOWN),
    ],
)
def test_layout_from_label(label, expected):
    assert layout_from_label(label) is expected


def test_layout_resolution_priority():
    wide = BBox(0, 0, 400, 100)  # AR 4 -> single by geometry
    assert resolve_layout(wide, "two_line") == (PlateLayout.TWO_LINE, LayoutSource.ANNOTATION)
    assert resolve_layout(wide, None, ("KA01", "AB1234")) == (PlateLayout.TWO_LINE, LayoutSource.TEXT)
    assert resolve_layout(wide) == (PlateLayout.SINGLE_LINE, LayoutSource.ASPECT_RATIO)
    assert layout_from_aspect_ratio(BBox(0, 0, 150, 100)) is PlateLayout.TWO_LINE
    assert resolve_layout(BBox(0, 0, 10, 0)) == (PlateLayout.UNKNOWN, LayoutSource.NONE)


@pytest.mark.parametrize(
    ("src", "canon"),
    [
        ("2-Wheeler", "two_wheeler"),
        ("SUV", "car"),
        ("Tempo-traveller", "van_lcv"),
        ("auto_rickshaw", "three_wheeler"),
        ("spaceship", "other"),
    ],
)
def test_taxonomy(src, canon):
    assert to_canonical(src) == canon


def _rec(i: int, layout: PlateLayout, split: str = "unassigned") -> ImageRecord:
    plate = PlateAnnotation(BBox(0, 0, 10, 5), "KA01AB1234", layout=layout)
    return ImageRecord("src", f"img{i}", path=None, width=10, height=10, split=split, plates=[plate])  # type: ignore[arg-type]


def test_split_is_deterministic_stratified_and_respects_official():
    recs = [_rec(i, PlateLayout.TWO_LINE if i % 4 else PlateLayout.SINGLE_LINE) for i in range(100)]
    recs.append(_rec(999, PlateLayout.TWO_LINE, split="train"))
    first = {r.uid: r.split for r in assign_splits(recs, 0.2)}
    again = {
        r.uid: r.split
        for r in assign_splits([_rec(i, r.plates[0].layout) for i, r in enumerate(recs[:100])], 0.2)
    }
    assert all(first[k] == v for k, v in again.items())
    assert first["src/img999"] == "train"
    singles = [r for r in recs[:100] if r.plates[0].layout is PlateLayout.SINGLE_LINE]
    assert sum(r.split == "val" for r in singles) == round(len(singles) * 0.2)
    assert stable_hash("a") == stable_hash("a") != stable_hash("b")


def test_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        assign_splits([], 1.5)
