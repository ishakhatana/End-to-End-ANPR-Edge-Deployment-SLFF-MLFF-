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
