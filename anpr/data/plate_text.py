"""Indian registration-number text rules.

Used in three places: (1) EDA, to measure how much of the ground truth is
format-valid; (2) OCR post-processing, to repair confusable characters using
the positional grammar; (3) metrics, to normalise strings before comparison.

Formats handled (Motor Vehicles Act / MoRTH notifications):

* Standard: ``SS RR [XXX] NNNN`` - 2-letter state/UT code, 1-2 digit RTO code,
  0-3 letter series, 1-4 digit number (normally zero-padded to 4).
  e.g. ``KA01AB1234``, ``DL3CAF0001``, ``MH12A1234``.
* Bharat (BH) series: ``YY BH NNNN XX`` - year, ``BH``, 4 digits, 1-2 letters.
  e.g. ``22BH1234AA``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

# State / UT codes, including legacy codes that are still on the road.
STATE_CODES: dict[str, str] = {
    "AN": "Andaman & Nicobar",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BR": "Bihar",
    "CG": "Chhattisgarh",
    "CH": "Chandigarh",
    "CT": "Chhattisgarh (old)",
    "DD": "Dadra & Nagar Haveli and Daman & Diu",
    "DL": "Delhi",
    "DN": "Dadra & Nagar Haveli (old)",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HP": "Himachal Pradesh",
    "HR": "Haryana",
    "JH": "Jharkhand",
    "JK": "Jammu & Kashmir",
    "KA": "Karnataka",
    "KL": "Kerala",
    "LA": "Ladakh",
    "LD": "Lakshadweep",
    "MH": "Maharashtra",
    "ML": "Meghalaya",
    "MN": "Manipur",
    "MP": "Madhya Pradesh",
    "MZ": "Mizoram",
    "NL": "Nagaland",
    "OD": "Odisha",
    "OR": "Odisha (old)",
    "PB": "Punjab",
    "PY": "Puducherry",
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TG": "Telangana",
    "TN": "Tamil Nadu",
    "TR": "Tripura",
    "TS": "Telangana (old)",
    "UA": "Uttarakhand (old)",
    "UK": "Uttarakhand",
    "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

STANDARD_RE = re.compile(r"^(?P<state>[A-Z]{2})(?P<rto>\d{1,2})(?P<series>[A-Z]{0,3})(?P<num>\d{1,4})$")
BH_RE = re.compile(r"^(?P<year>\d{2})BH(?P<num>\d{4})(?P<series>[A-Z]{1,2})$")

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Pairs that OCR (and human annotators) commonly confuse on Indian plates.
CONFUSABLE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset("0ODQ"),
    frozenset("8B"),
    frozenset("1I"),
    frozenset("5S"),
    frozenset("2Z"),
    frozenset("6G"),
    frozenset("7T"),
    frozenset("4A"),
)

_LINE_SEPARATORS = re.compile(r"[\n|/\\]+")
_NON_ALNUM = re.compile(r"[^A-Z0-9]")


class PlateFormat(str, Enum):
    """Which registration grammar a string satisfies."""

    STANDARD = "standard"
    BH_SERIES = "bh_series"
    INVALID = "invalid"


@dataclass(frozen=True)
class PlateParse:
    """Result of validating a normalised plate string."""

    text: str
    format: PlateFormat
    state: str | None = None
    state_known: bool = False

    @property
    def is_valid(self) -> bool:
        """True if the string matches a known grammar and state code."""
        if self.format is PlateFormat.BH_SERIES:
            return True
        return self.format is PlateFormat.STANDARD and self.state_known


def split_lines(raw: str | None) -> tuple[str, ...]:
    """Split a raw transcription on explicit line separators.

    Returns normalised per-line strings; a single element means no separator
    was present (which does *not* prove the plate is single-line).
    """
    if not raw:
        return ()
    parts = [normalize(p) for p in _LINE_SEPARATORS.split(raw.upper())]
    return tuple(p for p in parts if p)


def normalize(raw: str | None) -> str:
    """Upper-case and keep only ``A-Z0-9`` (drops spaces, hyphens, dots, IND)."""
    if raw is None:
        return ""
    text = _NON_ALNUM.sub("", raw.upper())
    # Some annotators transcribe the "IND" hologram strip on HSRP plates.
    if text.startswith("IND") and len(text) > 8 and text[3:5] in STATE_CODES:
        text = text[3:]
    return text


def parse(text: str) -> PlateParse:
    """Validate a *normalised* plate string against the Indian grammars."""
    m = BH_RE.match(text)
    if m:
        return PlateParse(text=text, format=PlateFormat.BH_SERIES)
    m = STANDARD_RE.match(text)
    if m:
        state = m.group("state")
        return PlateParse(
            text=text,
            format=PlateFormat.STANDARD,
            state=state,
            state_known=state in STATE_CODES,
        )
    return PlateParse(text=text, format=PlateFormat.INVALID)


def char_class_pattern(text: str) -> str:
    """Map a string to its letter/digit skeleton, e.g. ``KA01AB1234 -> LLDDLLDDDD``."""
    return "".join("D" if c.isdigit() else "L" if c.isalpha() else "?" for c in text)


def confusable_group(char: str) -> frozenset[str] | None:
    """Return the confusion group a character belongs to, if any."""
    for group in CONFUSABLE_GROUPS:
        if char in group:
            return group
    return None


# Class-swapping maps used to repair a string against the positional grammar.
DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
LETTER_TO_DIGIT = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}
MAX_STANDARD_LEN = 2 + 2 + 3 + 4


@dataclass(frozen=True)
class Repair:
    """A grammar-consistent rewrite of a plate string."""

    text: str
    swaps: int  # number of confusable-character substitutions applied
    positions: tuple[int, ...]


def _skeletons(n: int) -> list[tuple[str, int]]:
    """Letter/digit skeletons of length ``n`` for the standard and BH formats.

    Returned with a preference rank (lower = more common layout) used to break
    ties between equally cheap repairs.
    """
    out: list[tuple[str, int]] = []
    for rto in (2, 1):
        for series in (2, 1, 3, 0):
            num = n - 2 - rto - series
            if 1 <= num <= 4:
                rank = (0 if num == 4 else 2) + (0 if rto == 2 else 1)
                out.append(("L" * 2 + "D" * rto + "L" * series + "D" * num, rank))
    if n in (9, 10):  # YY BH NNNN X[X]
        out.append(("DDLLDDDD" + "L" * (n - 8), 1))
    return out


def repair(text: str, max_swaps: int = 2) -> Repair | None:
    """Fix confusable characters (0/O/D/Q, 8/B, 1/I, 5/S, 2/Z, 6/G) using the grammar.

    For every plausible letter/digit skeleton of the string's length, swap each
    character whose class disagrees with the skeleton through the confusion
    maps, and keep the cheapest result that parses as a valid plate. Returns
    ``None`` if the string is already valid, or no repair within
    ``max_swaps`` exists. This is the same logic the OCR post-processor uses;
    in the EDA it measures how much label noise is confusable-character noise.
    """
    if not text or parse(text).is_valid or len(text) > MAX_STANDARD_LEN:
        return None
    best: tuple[int, int, Repair] | None = None
    for skeleton, rank in _skeletons(len(text)):
        chars, swaps = list(text), []
        ok = True
        for i, (c, want) in enumerate(zip(text, skeleton, strict=True)):
            if want == "D" and not c.isdigit():
                if c not in LETTER_TO_DIGIT:
                    ok = False
                    break
                chars[i] = LETTER_TO_DIGIT[c]
                swaps.append(i)
            elif want == "L" and not c.isalpha():
                if c not in DIGIT_TO_LETTER:
                    ok = False
                    break
                chars[i] = DIGIT_TO_LETTER[c]
                swaps.append(i)
        if not ok or len(swaps) == 0 or len(swaps) > max_swaps:
            continue
        cand = "".join(chars)
        if not parse(cand).is_valid:
            continue
        key = (len(swaps), rank)
        if best is None or key < best[:2]:
            best = (len(swaps), rank, Repair(cand, len(swaps), tuple(swaps)))
    return best[2] if best else None
