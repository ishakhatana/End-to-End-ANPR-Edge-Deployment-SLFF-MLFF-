"""Tests for the inference CLI helpers (image discovery, JSON records, drawing)."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from anpr.data.schema import BBox  # noqa: E402
from anpr.models.infer import collect_images, draw, to_records  # noqa: E402
from anpr.models.pipeline import PlateRead, VehicleRead  # noqa: E402


def _reads() -> list[VehicleRead]:
    plate = PlateRead(BBox(20, 30, 60, 42), 0.9, "KA01AB1234", "KA01AB1234", 0.8, True)
    bad = PlateRead(BBox(70, 5, 90, 12), 0.4, "XX", "XX", 0.3, False)
    return [VehicleRead(BBox(10, 10, 80, 60), "car", 0.7, [plate]), VehicleRead(None, "unknown", 0.0, [bad])]


def test_collect_images_expands_folders_and_filters(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    for name in ("a.jpg", "sub/b.PNG", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    found = collect_images([tmp_path, tmp_path / "a.jpg"])
    assert [p.name for p in found] == ["a.jpg", "b.PNG"]


def test_records_are_json_serialisable_and_complete() -> None:
    recs = to_records(_reads())
    json.dumps(recs)
    assert recs[0]["vehicle_class"] == "car" and recs[0]["plates"][0]["text"] == "KA01AB1234"
    assert recs[1]["vehicle_box"] is None and recs[1]["plates"][0]["valid_format"] is False


def test_draw_returns_an_annotated_copy() -> None:
    frame = np.zeros((100, 120, 3), np.uint8)
    out = draw(frame, _reads())
    assert out.shape == frame.shape and out.any() and not frame.any()
