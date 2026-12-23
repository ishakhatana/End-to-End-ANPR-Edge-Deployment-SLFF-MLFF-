"""Tests for Indian registration-number normalisation and validation."""

import pytest

from anpr.data.plate_text import (
    PlateFormat,
    char_class_pattern,
    confusable_group,
    normalize,
    parse,
    split_lines,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ka 01 ab 1234", "KA01AB1234"),
        ("DL-3C-AF-0001", "DL3CAF0001"),
        ("MH.12.DE.1433", "MH12DE1433"),
        ("IND KA01AB1234", "KA01AB1234"),  # HSRP "IND" strip removed
        ("", ""),
        (None, ""),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    ("text", "fmt", "valid"),
    [
        ("KA01AB1234", PlateFormat.STANDARD, True),
        ("DL3CAF0001", PlateFormat.STANDARD, True),
        ("MH12A1234", PlateFormat.STANDARD, True),
        ("UP161234", PlateFormat.STANDARD, True),  # no series letters
        ("22BH1234AA", PlateFormat.BH_SERIES, True),
        ("XX99ZZ0000", PlateFormat.STANDARD, False),  # unknown state
        ("KA01AB12345", PlateFormat.INVALID, False),  # 5-digit number
        ("1234", PlateFormat.INVALID, False),
    ],
)
def test_parse(text, fmt, valid):
    res = parse(text)
    assert res.format is fmt
    assert res.is_valid is valid


def test_split_lines_detects_separator():
    assert split_lines("TN09\nBX4321") == ("TN09", "BX4321")
    assert split_lines("KA01|AB1234") == ("KA01", "AB1234")
    assert split_lines("KA01AB1234") == ("KA01AB1234",)
    assert split_lines(None) == ()


def test_char_class_pattern():
    assert char_class_pattern("KA01AB1234") == "LLDDLLDDDD"


def test_confusable_groups():
    assert confusable_group("0") == frozenset("0ODQ")
    assert confusable_group("8") == frozenset("8B")
    assert confusable_group("K") is None


@pytest.mark.parametrize(
    ("noisy", "fixed", "swaps"),
    [
        ("AS018P2415", "AS01BP2415", 1),  # 8 -> B in the series
        ("DL10C05520", "DL10CO5520", 1),  # 0 -> O in the series
        ("KAO1AB1234", "KA01AB1234", 1),  # O -> 0 in the RTO code
        ("MH12DE14S3", "MH12DE1453", 1),  # S -> 5 in the number
    ],
)
def test_repair_fixes_confusable_characters(noisy, fixed, swaps):
    from anpr.data.plate_text import repair

    r = repair(noisy)
    assert r is not None and r.text == fixed and r.swaps == swaps


def test_repair_leaves_valid_and_unfixable_strings_alone():
    from anpr.data.plate_text import repair

    assert repair("KA01AB1234") is None  # already valid
    assert repair("0L3CAB1234") is None  # 'OL' is not a state
    assert repair("") is None
