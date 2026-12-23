"""Tests for Task 3 code that imports the model stack: matching, NMS helpers, stress transforms."""

import numpy as np
import pytest

pytest.importorskip("torch")

from anpr.data.schema import BBox  # noqa: E402
from anpr.eval.e2e import greedy_match  # noqa: E402
from anpr.eval.stress import downscale, motion_blur, occlude, yaw  # noqa: E402
from anpr.models.pipeline import clip_box, containment, nms, owning_vehicle  # noqa: E402

# ---------------------------------------------------------------- matching


def test_greedy_match_one_to_one_highest_iou_first() -> None:
    gts = [BBox(0, 0, 10, 10), BBox(100, 100, 110, 110)]
    preds = [BBox(1, 1, 11, 11), BBox(0, 0, 10, 10)]
    match, best = greedy_match(gts, preds)
    assert match == [1, None]  # the exact box wins; the second GT has no partner
    assert best[0] == pytest.approx(1.0) and best[1] == 0.0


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
