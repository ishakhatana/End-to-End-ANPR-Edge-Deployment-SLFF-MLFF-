"""Tests for the Task 3 evaluation: matching, edit scripts, failure rules, NMS and stress transforms."""

import numpy as np
import pytest

from anpr.data.schema import BBox
from anpr.eval.e2e import greedy_match
from anpr.eval.failures import (
    assign_cluster,
    is_confusable_only,
    is_edge_truncation,
    is_repeated_char_collapse,
    is_same_class_swap,
    two_line_error,
    two_line_split,
)
from anpr.eval.metrics import edit_distance, edit_ops
from anpr.eval.stress import downscale, motion_blur, occlude, yaw
from anpr.models.pipeline import clip_box, containment, nms, owning_vehicle

# ---------------------------------------------------------------- edit script


@pytest.mark.parametrize(
    ("pred", "ref"),
    [
        ("RJ11GB1604", "RJ11GB1604"),
        ("T311GB1604", "RJ11GB1604"),
        ("RJ11GB160", "RJ11GB1604"),
        ("", "AB"),
        ("X", ""),
    ],
)
def test_edit_ops_cost_equals_edit_distance(pred: str, ref: str) -> None:
    ops = edit_ops(pred, ref)
    assert sum(op != "match" for op, _, _ in ops) == edit_distance(pred, ref)
    assert "".join(r for _, r, _ in ops) == ref
    assert "".join(p for _, _, p in ops) == pred


def test_edit_ops_reports_same_length_errors_as_substitutions() -> None:
    errors = [o for o in edit_ops("T311GB1604", "RJ11GB1604") if o[0] != "match"]
    assert errors == [("sub", "R", "T"), ("sub", "J", "3")]


# ---------------------------------------------------------------- matching


def test_greedy_match_one_to_one_highest_iou_first() -> None:
    gts = [BBox(0, 0, 10, 10), BBox(100, 100, 110, 110)]
    preds = [BBox(1, 1, 11, 11), BBox(0, 0, 10, 10)]
    match, best = greedy_match(gts, preds)
    assert match == [1, None]  # the exact box wins; the second GT has no partner
    assert best[0] == pytest.approx(1.0) and best[1] == 0.0


# ---------------------------------------------------------------- failure rules


def test_two_line_split_standard_and_bh() -> None:
    assert two_line_split("KA01AB1234") == ("KA01", "AB1234")
    assert two_line_split("22BH1234AA") == ("22BH", "1234AA")
    assert two_line_split("TERRANO") is None


@pytest.mark.parametrize(
    ("pred", "expected"),
    [
        ("KA01AB1234", None),
        ("AB1234KA01", "line_swap"),
        ("KA01", "line_dropped"),
        ("AB1234", "line_dropped"),
        ("XYZ1AB1234", "line_garbled"),
        ("KA01AB1235", None),  # a single wrong character is not a line-level error
    ],
)
def test_two_line_error(pred: str, expected: str | None) -> None:
    assert two_line_error(pred, "KA01AB1234") == expected


def test_error_shape_rules() -> None:
    assert is_edge_truncation("TN21BZ076", "TN21BZ0768")
    assert is_edge_truncation("2DS9365", "MH02DS9365")
    assert not is_edge_truncation("TN21Z0768", "TN21BZ0768")  # a middle character is missing
    assert is_repeated_char_collapse("PB1BG7347", "PB11BG7347")
    assert not is_repeated_char_collapse("PB1BG7347", "PB12BG7347")
    assert is_confusable_only("AS06O4437", "AS06Q4437")
    assert not is_confusable_only("HR38AJ5179", "HR38AJ5174")
    assert is_same_class_swap("HR38AJ5179", "HR38AJ5174")
    # Q -> O is letter-for-letter *and* a look-alike: both rules hold, the rule order picks "confusable".
    assert is_same_class_swap("AS06O4437", "AS06Q4437")


def _row(**kw):
    base = {
        "read": "KA01AB1234",
        "ref": "KA01AB1234",
        "best_iou": 0.9,
        "detected": True,
        "ref_valid": True,
        "valid": True,
        "layout": "single_line",
        "box_h": 40.0,
        "sharpness": 3000.0,
        "light": "day",
        "glare": 0.0,
    }
    base.update(kw)
    return type("Row", (), base)()


@pytest.mark.parametrize(
    ("kw", "cluster"),
    [
        ({"best_iou": 0.0, "detected": False, "read": ""}, "missed_plate"),
        ({"best_iou": 0.4, "detected": False, "read": ""}, "loose_box"),
        ({"ref": "KA01AB12X4", "ref_valid": False}, "label_noise"),
        ({"layout": "two_line", "read": "AB1234KA01"}, "two_line_mapping"),
        ({"read": "KA01AB123"}, "edge_truncation"),
        ({"read": "KAO1AB1234"}, "confusable_chars"),
        ({"read": "KA01AB1284"}, "same_class_swap"),
        ({"read": "XX0"}, "multi_error"),
    ],
)
def test_assign_cluster_rule_order(kw: dict, cluster: str) -> None:
    assert assign_cluster(_row(**kw), blur_threshold=1000.0) == cluster


# ---------------------------------------------------------------- pipeline helpers


def test_nms_and_containment() -> None:
    full = (BBox(0, 0, 100, 40), 0.9)
    dup = (BBox(2, 1, 101, 41), 0.8)
    top_line = (BBox(5, 0, 95, 18), 0.7)  # one line of a two-line plate: low IoU, fully inside
    assert len(nms([full, dup, top_line], 0.5)) == 2
    assert nms([full, dup, top_line], 0.5, contain=0.7) == [full]
    assert containment(top_line[0], full[0]) == pytest.approx(1.0)


def test_owning_vehicle_prefers_smallest_and_clip() -> None:
    plate = BBox(40, 40, 50, 45)
    assert owning_vehicle(plate, [BBox(0, 0, 100, 100), BBox(30, 30, 60, 60)]) == 1
    assert owning_vehicle(plate, [BBox(200, 200, 300, 300)]) is None
    assert clip_box(BBox(-5, -5, 120, 50), 100, 40) == BBox(0, 0, 100, 40)


# ---------------------------------------------------------------- stress transforms


@pytest.mark.parametrize(
    ("fn", "level"),
    [(downscale, 12), (motion_blur, 11), (yaw, 45), (occlude, 20), (motion_blur, 0), (yaw, 0)],
)
def test_stress_transforms_keep_shape_and_type(fn, level) -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (66, 220, 3), dtype=np.uint8)
    out = fn(img, level)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_stress_levels_degrade_monotonically() -> None:
    img = np.zeros((66, 220, 3), np.uint8)
    img[:, 110] = 255  # one thin vertical stroke: a longer blur spreads it thinner
    peaks = [int(motion_blur(img, p).max()) for p in (0, 6, 22)]
    assert peaks[0] > peaks[1] > peaks[2]
    assert (occlude(img, 20)[:, :44] == 30).all()
