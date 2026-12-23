"""Tests for the Task 3 evaluation that need no deep-learning stack: edit scripts and failure rules."""

import pytest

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
