"""String metrics for plate OCR.

* **Exact match** - the only metric a toll system ultimately cares about: a
  plate read is either billable or it is not.
* **CER** (character error rate) = edit distance / reference length, summed
  over the set. It is smooth and tells *how* wrong reads are, which exact match
  hides.
* **Edit-distance buckets** (0, 1, 2, 3+) - the off-by-1 share is what
  grammar repair and multi-frame voting can still rescue; 3+ is usually a
  wrong crop or a layout failure.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (unit-cost insert / delete / substitute)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@dataclass(frozen=True)
class OcrScores:
    """Aggregate OCR metrics over a set of (prediction, reference) pairs."""

    n: int
    exact_match: float
    cer: float
    edit_buckets: dict[str, float]  # share of samples with distance 0 / 1 / 2 / 3+

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        """Flatten for logging."""
        out = {f"{prefix}n": float(self.n), f"{prefix}exact": self.exact_match, f"{prefix}cer": self.cer}
        out.update({f"{prefix}ed_{k}": v for k, v in self.edit_buckets.items()})
        return out


def score(predictions: Sequence[str], references: Sequence[str]) -> OcrScores:
    """Compute exact match, CER and edit-distance buckets."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references differ in length")
    n = len(references)
    if n == 0:
        return OcrScores(0, float("nan"), float("nan"), {})
    dists = [edit_distance(p, r) for p, r in zip(predictions, references, strict=True)]
    ref_chars = sum(len(r) for r in references)
    buckets = Counter(min(d, 3) for d in dists)
    return OcrScores(
        n=n,
        exact_match=buckets[0] / n,
        cer=sum(dists) / max(ref_chars, 1),
        edit_buckets={("3+" if k == 3 else str(k)): buckets[k] / n for k in range(4)},
    )


def score_by(
    predictions: Sequence[str], references: Sequence[str], groups: Iterable[str]
) -> dict[str, OcrScores]:
    """Scores per group label (e.g. layout, source, day/night)."""
    buckets: dict[str, tuple[list[str], list[str]]] = {}
    for p, r, g in zip(predictions, references, groups, strict=True):
        preds, refs = buckets.setdefault(g, ([], []))
        preds.append(p)
        refs.append(r)
    return {g: score(p, r) for g, (p, r) in sorted(buckets.items())}


def edit_ops(pred: str, ref: str) -> list[tuple[str, str, str]]:
    """Minimal edit script turning ``ref`` into ``pred``.

    Returns ``(op, ref_char, pred_char)`` triples with ``op`` in
    ``match`` / ``sub`` / ``del`` (a reference character the prediction
    lost) / ``ins`` (an extra predicted character). Ties prefer substitutions,
    so a same-length misread is reported as character swaps.
    """
    n, m = len(ref), len(pred)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != pred[j - 1]))
    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != pred[j - 1]):
            ops.append(("match" if ref[i - 1] == pred[j - 1] else "sub", ref[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", pred[j - 1]))
            j -= 1
    return ops[::-1]
