"""Tests for the detector-only extra sources, plate evaluation, plate->vehicle linking and plate styles."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from anpr.data.parsers.yolo_plates import parse_deepakat, parse_kedarsai, read_yolo_boxes
from anpr.data.schema import BBox
from anpr.eda.plate_vehicle import assign, vehicle_group
from anpr.eval.plate_eval import match_recall, slice_name


def _img(path: Path, w: int = 200, h: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h)).save(path)


def test_read_yolo_boxes_to_pixels_and_skips_bad_lines(tmp_path: Path) -> None:
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\nbroken line\n")
    (box,) = read_yolo_boxes(label, 200, 100)
    assert box == pytest.approx(BBox(80, 30, 120, 70))


def test_kedarsai_skips_unlabelled_images(tmp_path: Path) -> None:
    _img(tmp_path / "images" / "a.jpg")
    _img(tmp_path / "images" / "b.jpg")  # no label -> skipped
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    recs = parse_kedarsai(tmp_path)
    assert [r.image_id for r in recs] == ["a"]
    assert recs[0].plates[0].text is None  # detection only


def test_deepakat_split_is_fixed_by_video(tmp_path: Path) -> None:
    (tmp_path / "classes.txt").write_text("number_plate\n")
    for vid in ("vid-1", "vid-2", "vid-3"):
        _img(tmp_path / vid / "frame-1.jpg")
        (tmp_path / vid / "frame-1.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    recs = {r.image_id: r for r in parse_deepakat(tmp_path)}
    assert recs["vid-3/frame-1"].split == "val"
    assert recs["vid-1/frame-1"].split == recs["vid-2/frame-1"].split == "train"
    assert recs["vid-2/frame-1"].attributes["group"] == "vid-2"


def test_match_recall_is_one_to_one() -> None:
    gt = [BBox(0, 0, 10, 10), BBox(1, 1, 11, 11)]
    hits, fp = match_recall(gt, [BBox(0, 0, 10, 10)], 0.5)
    assert hits == [True, False] and fp == 0
    hits, fp = match_recall(gt[:1], [BBox(50, 50, 60, 60)], 0.5)
    assert hits == [False] and fp == 1


def test_slice_name() -> None:
    assert slice_name("kedarsai_plates__x.jpg") == "kedarsai_plates"
    assert slice_name("deepakat002_highway__vid-3__f__v0.jpg") == "deepakat002_highway"
    assert slice_name("witvix_trucks__img.jpg") == "core"


def test_assign_picks_containing_vehicle() -> None:
    plate = BBox(40, 40, 50, 45)
    big = (BBox(0, 0, 100, 100), "truck", 0.9)
    small = (BBox(30, 30, 60, 60), "car", 0.9)
    far = (BBox(200, 200, 300, 300), "bus", 0.99)
    assert assign(plate, [big, small, far])[0] == "car"  # same confidence -> smallest box
    assert assign(plate, [far])[0] == "unknown"


def test_vehicle_group() -> None:
    assert vehicle_group("witvix_trucks", "car") == "heavy"  # source prior wins
    assert vehicle_group("saisirishan_plates", "bus") == "heavy"
    assert vehicle_group("saisirishan_plates", "two_wheeler") == "two_wheeler"
    assert vehicle_group("saisirishan_plates", "unknown") == "unknown"


@pytest.mark.parametrize("style", [0, 1, 2, 3])
def test_every_synthetic_style_renders_a_valid_plate(style: int) -> None:
    from anpr.data.plate_text import parse
    from anpr.train.synth import SynthPlates

    p = [0.0, 0.0, 0.0, 0.0]
    p[style] = 1.0
    gen = SynthPlates(seed=1, style_p=tuple(p))
    for i in range(5):
        img, text, layout = gen(i)
        assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
        assert parse(text).is_valid
        assert layout in ("single_line", "two_line")
