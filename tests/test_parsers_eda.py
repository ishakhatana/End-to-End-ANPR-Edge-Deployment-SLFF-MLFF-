"""Parser and EDA pipeline tests on synthetic native-format fixtures."""

import json

import pandas as pd

from anpr.data.dedup import cluster_duplicates
from anpr.data.download import select_subset
from anpr.data.parsers import datacluster, saisirishan, uvh26, witvix
from anpr.data.registry import load_all
from anpr.data.schema import LayoutSource, PlateLayout
from anpr.eda.anomalies import box_iou, find_anomalies, near_duplicates
from anpr.eda.image_stats import dhash, hamming
from anpr.eda.run import run
from anpr.eda.stats import calibrate_layout_threshold, character_frequencies
from anpr.eda.tables import build_tables


def test_witvix_parser(data_root):
    recs = {r.image_id: r for r in witvix.parse(data_root / "witvix_trucks")}
    assert set(recs) == {"img_0001", "img_0002", "img_0003", "img_0004"}
    r1 = recs["img_0001"]
    assert (r1.width, r1.height) == (640, 480)
    assert [p.layout for p in r1.plates] == [PlateLayout.TWO_LINE, PlateLayout.SINGLE_LINE]
    assert all(p.layout_source is LayoutSource.ANNOTATION for p in r1.plates)
    assert recs["img_0002"].attributes["light"] == "night"


def test_datacluster_parser_reads_both_attribute_styles(data_root):
    recs = {r.image_id: r for r in datacluster.parse(data_root / "datacluster_plates")}
    assert recs["image_0001"].plates[0].text == "DL3CAF0001"  # CVAT <attributes>
    p2 = recs["image_0002"].plates[0]
    assert p2.text == "TN09BX4321" and p2.lines == ("TN09", "BX4321")
    assert p2.layout is PlateLayout.TWO_LINE and p2.layout_source is LayoutSource.TEXT


def test_uvh26_parser_skips_missing_images_and_maps_classes(data_root):
    recs = uvh26.parse(data_root / "uvh26")
    assert len(recs) == 3  # image 99 is not on disk
    assert {r.split for r in recs} == {"val"}
    cats = {v.category for r in recs for v in r.vehicles}
    assert cats <= {"two_wheeler", "three_wheeler", "car", "truck", "bus"}


def test_load_all_skips_missing_sources(tmp_path, data_root):
    assert load_all(tmp_path / "nothing") == []
    recs = load_all(data_root)
    assert {r.source for r in recs} == {"witvix_trucks", "datacluster_plates", "uvh26", "saisirishan_plates"}
    assert all(r.split in {"train", "val"} for r in recs)


def test_anomaly_detection_flags_planted_problems(data_root):
    t = build_tables(load_all(data_root))
    anomalies, dups = find_anomalies(t)
    kinds = set(anomalies.kind)
    assert {"plate_too_small", "unknown_state_code", "box_outside_image", "invalid_format"} <= kinds
    assert "class_conflict_box" in kinds
    assert len(dups) >= 1  # image_0004 is a byte copy of image_0001


def test_dhash_and_near_duplicates():
    import numpy as np

    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    assert hamming(dhash(img), dhash(img)) == 0
    df = pd.DataFrame(
        {
            "uid": ["a", "b", "c"],
            "split": ["train", "val", "train"],
            "source": ["s"] * 3,
            "readable": [True] * 3,
            "dhash": [0, 1, 2**64 - 1],
        }
    )
    d = near_duplicates(df, max_bits=1)
    assert len(d) == 1 and bool(d.iloc[0].cross_split)


def test_box_iou():
    import numpy as np

    assert box_iou(np.array([0, 0, 2, 2]), np.array([1, 0, 3, 2])) == 1 / 3


def test_layout_calibration_finds_separating_threshold():
    plates = pd.DataFrame(
        {
            "layout_source": ["annotation"] * 6,
            "layout": ["two_line"] * 3 + ["single_line"] * 3,
            "aspect_ratio": [1.4, 1.6, 1.9, 3.5, 4.0, 4.4],
        }
    )
    cal = calibrate_layout_threshold(plates)
    assert cal is not None and cal.balanced_accuracy == 1.0
    assert 1.9 < cal.threshold <= 3.5


def test_character_frequencies():
    f = character_frequencies(pd.Series(["AA1", None, "B"]))
    assert f["A"] == 2 and f["1"] == 1 and f["Z"] == 0


def test_select_subset_is_stable():
    names = [f"{i}.png" for i in range(50)]
    assert select_subset(names, 5) == select_subset(list(reversed(names)), 5)


def test_full_eda_run_writes_outputs(data_root, tmp_path):
    out = tmp_path / "eda"
    summary = run(data_root, out)
    assert (out / "index.html").stat().st_size > 10_000
    assert (out / "eda_report.md").exists()
    assert (
        json.loads((out / "summary.json").read_text())["headline"]["images"] == summary["headline"]["images"]
    )
    for name in ("images", "plates", "vehicles", "anomalies"):
        assert (out / "tables" / f"{name}.csv").exists()
    assert len(list((out / "figures").glob("*.png"))) >= 10


def test_saisirishan_parser_reads_text_from_object_name_and_groups_videos(data_root):
    recs = {r.image_id: r for r in saisirishan.parse(data_root / "saisirishan_plates")}
    assert recs["State-wise_OLX/KA/KA1"].plates[0].text == "KA05MN1234"
    assert (
        recs["video_images/video3_10"].attributes["group"]
        == recs["video_images/video3_11"].attributes["group"]
    )


def test_cluster_duplicates_is_transitive():
    assert cluster_duplicates([0b0, 0b1, 0b11, 2**64 - 1, None], max_bits=1)[:3] == [0, 0, 0]


def test_duplicates_and_video_frames_never_straddle_splits(data_root):
    recs = {r.image_id: r for r in load_all(data_root) if r.source == "saisirishan_plates"}
    assert recs["State-wise_OLX/KA/KA1"].split == recs["State-wise_OLX/KA/KA2"].split
    assert recs["video_images/video3_10"].split == recs["video_images/video3_11"].split
    dc = {r.image_id: r for r in load_all(data_root) if r.source == "datacluster_plates"}
    assert dc["image_0001"].split == dc["image_0004"].split  # byte-identical copies
