"""Character set and CTC encoding / decoding for Indian plates."""

from __future__ import annotations

from collections.abc import Sequence

from anpr.data.plate_text import ALPHABET

BLANK = 0  # CTC blank is class 0; characters are 1..36
NUM_CLASSES = len(ALPHABET) + 1
_CHAR_TO_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}


def encode(text: str) -> list[int]:
    """Map a normalised plate string to class ids (unknown characters are dropped)."""
    return [_CHAR_TO_ID[c] for c in text if c in _CHAR_TO_ID]


def ids_to_text(ids: Sequence[int]) -> str:
    """Map class ids (no blanks) back to a string."""
    return "".join(ALPHABET[i - 1] for i in ids if 0 < i <= len(ALPHABET))


def collapse(path: Sequence[int], blank: int = BLANK) -> list[int]:
    """Best-path CTC collapse: merge repeats, then drop blanks."""
    out: list[int] = []
    prev = None
    for t in path:
        if t not in (prev, blank):
            out.append(t)
        prev = t
    return out


def decode_greedy(paths: Sequence[Sequence[int]], blank: int = BLANK) -> list[str]:
    """Decode a batch of argmax paths (``[B][T]``) into strings."""
    return [ids_to_text(collapse(p, blank)) for p in paths]
