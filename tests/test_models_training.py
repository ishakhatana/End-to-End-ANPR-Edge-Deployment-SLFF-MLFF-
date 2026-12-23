"""Tests for the OCR model, CTC codec, metrics, augmentation, data loaders and exports."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anpr.data.registry import load_all  # noqa: E402
from anpr.eval.metrics import edit_distance, score, score_by  # noqa: E402
from anpr.models.charset import BLANK, NUM_CLASSES, collapse, decode_greedy, encode, ids_to_text  # noqa: E402
from anpr.models.ocr import FoldCTCRecognizer, OcrConfig  # noqa: E402
from anpr.train.augment import OcrAugment  # noqa: E402
from anpr.train.ocr_data import PlateCropDataset, build_crop_cache, collate, read_index  # noqa: E402
from anpr.train.yolo_export import export_yolo, yolo_line  # noqa: E402

# ---------------------------------------------------------------- metrics


@pytest.mark.parametrize(
    ("a", "b", "d"),
    [
        ("KA01AB1234", "KA01AB1234", 0),
        ("KA01AB1234", "KA01A81234", 1),
        ("", "ABC", 3),
        ("ABC", "", 3),
        ("AB", "BA", 2),
    ],
)
def test_edit_distance(a, b, d):
    assert edit_distance(a, b) == d


def test_score_buckets_and_cer():
    s = score(["KA01AB1234", "KA01A81234", "XX"], ["KA01AB1234", "KA01AB1234", "MH12DE1433"])
    assert s.exact_match == pytest.approx(1 / 3)
    assert s.edit_buckets["0"] == pytest.approx(1 / 3) and s.edit_buckets["1"] == pytest.approx(1 / 3)
    assert s.edit_buckets["3+"] == pytest.approx(1 / 3)
    assert s.cer == pytest.approx((0 + 1 + 10) / 30)
    by = score_by(["A", "B"], ["A", "C"], ["two_line", "single_line"])
    assert by["two_line"].exact_match == 1.0 and by["single_line"].exact_match == 0.0
    with pytest.raises(ValueError):
        score(["A"], [])


# ---------------------------------------------------------------- CTC codec


def test_charset_roundtrip_and_collapse():
    ids = encode("KA01AB1234")
    assert len(ids) == 10 and BLANK not in ids and max(ids) < NUM_CLASSES
    assert ids_to_text(ids) == "KA01AB1234"
    a, one = encode("A")[0], encode("1")[0]
    # repeats merge unless separated by a blank: "A A _ A 1 1" -> "AA1"
    assert collapse([a, a, BLANK, a, one, one]) == [a, a, one]
    assert decode_greedy([[BLANK, a, a, BLANK, one]]) == ["A1"]


# ---------------------------------------------------------------- model


@pytest.mark.parametrize(("h", "w", "b"), [(48, 144, 1), (48, 144, 5), (64, 192, 2)])
def test_ocr_output_shape_is_row_unfolded(h, w, b):
    cfg = OcrConfig(height=h, width=w)
    model = FoldCTCRecognizer(cfg).eval()
    out = model(torch.rand(b, 3, h, w))
    assert out.shape == (cfg.seq_len, b, NUM_CLASSES) == (2 * (w // 4), b, NUM_CLASSES)
    assert torch.allclose(out.exp().sum(-1), torch.ones(cfg.seq_len, b), atol=1e-4)  # log-probs
    assert len(model.predict(torch.rand(b, 3, h, w))) == b


def test_ocr_can_overfit_tiny_batch():
    """Sanity check of the loss / target plumbing: the model must memorise 4 plates."""
    torch.manual_seed(0)
    model = FoldCTCRecognizer(OcrConfig(channels=(16, 32, 64, 64), dropout=0.0))
    texts = ["KA01AB1234", "MH12DE1433", "TN09BX4321", "22BH1234AA"]
    x = torch.rand(4, 3, 48, 144)
    targets = torch.cat([torch.tensor(encode(t)) for t in texts])
    lengths = torch.tensor([len(t) for t in texts])
    ctc = torch.nn.CTCLoss(zero_infinity=True)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(250):
        model.train()
        lp = model(x)
        loss = ctc(lp, targets, torch.full((4,), lp.shape[0]), lengths)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert model.predict(x) == texts


# ---------------------------------------------------------------- data


def test_augment_is_seeded_and_returns_valid_crops():
    img = np.random.default_rng(0).integers(0, 255, (96, 300, 3), dtype=np.uint8)
    a, b = OcrAugment(seed=1)(img, margin=0.15), OcrAugment(seed=1)(img, margin=0.15)
    assert a.dtype == np.uint8 and a.ndim == 3 and min(a.shape[:2]) >= 2
    assert np.array_equal(a, b)


def test_crop_cache_dataset_and_collate(data_root, tmp_path):
    index = build_crop_cache(load_all(data_root), tmp_path / "cache")
    rows = read_index(index)
    assert rows and all(r["text"] for r in rows)
    assert {r["layout"] for r in rows} <= {"single_line", "two_line"}
    ds = PlateCropDataset(tmp_path / "cache", rows, 48, 144, augment=OcrAugment(seed=0))
    batch = collate([ds[i] for i in range(min(3, len(ds)))])
    assert batch["images"].shape[1:] == (3, 48, 144)
    assert batch["targets"].numel() == int(batch["target_lengths"].sum())


def test_yolo_line_clips_and_normalises():
    from anpr.data.schema import BBox

    line = yolo_line(0, BBox(-10, 10, 50, 30), 100, 100)
    assert line is not None
    cls, cx, cy, w, h = line.split()
    assert cls == "0" and float(cx) == pytest.approx(0.25) and float(w) == pytest.approx(0.5)
    assert yolo_line(0, BBox(99.5, 0, 120, 10), 100, 100) is None


def test_yolo_export_writes_consistent_dataset(data_root, tmp_path):
    recs = load_all(data_root)
    stats = export_yolo(recs, tmp_path / "plates", "plates")
    assert stats.images["train"] + stats.images["val"] > 0
    for lbl in (tmp_path / "plates" / "labels").rglob("*.txt"):
        for row in filter(None, lbl.read_text().splitlines()):
            vals = [float(v) for v in row.split()[1:]]
            assert all(0.0 <= v <= 1.0 for v in vals)
    assert (tmp_path / "plates" / "data.yaml").is_file()
    v = export_yolo(recs, tmp_path / "veh", "vehicles", max_images={"train": 1, "val": 1})
    assert v.images["train"] <= 1


def test_ocr_onnx_export_matches_pytorch(tmp_path):
    pytest.importorskip("onnxruntime")
    from anpr.models.export import export_ocr

    stats = export_ocr(FoldCTCRecognizer().eval(), Path(tmp_path) / "ocr.onnx")
    assert stats["argmax_agreement"] >= 0.999 and stats["max_abs_diff"] < 1e-3


# ---------------------------------------------------------------- synthetic plates & pipeline


def test_synthetic_plates_are_valid_deterministic_and_balanced():
    from anpr.data.plate_text import parse
    from anpr.train.synth import SynthPlates

    gen = SynthPlates(seed=3, two_line_ratio=0.5)
    samples = [gen(i) for i in range(60)]
    assert all(parse(text).is_valid for _, text, _ in samples)
    assert 10 < sum(layout == "two_line" for *_, layout in samples) < 50
    img_a, text_a, _ = gen(7)
    img_b, text_b, _ = gen(7)
    assert text_a == text_b and np.array_equal(img_a, img_b)
    assert img_a.shape[0] == 96 and img_a.dtype == np.uint8


def test_pipeline_runs_end_to_end(tmp_path):
    weights = Path("weights/yolo11n.pt")
    if not weights.is_file():
        pytest.skip("base YOLO weights not downloaded")
    from anpr.models.pipeline import AnprPipeline

    ckpt = tmp_path / "ocr.pt"
    model = FoldCTCRecognizer(OcrConfig(pretrained=False))
    torch.save({"model": model.state_dict(), "model_cfg": model.cfg.__dict__}, ckpt)
    pipe = AnprPipeline(weights, weights, ckpt, vehicle_imgsz=320, plate_imgsz=256)
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    reads = pipe(frame)
    assert isinstance(reads, list) and reads  # whole-frame fallback guarantees one entry
    for v in reads:
        for p in v.plates:
            assert isinstance(p.text, str) and 0.0 <= p.ocr_conf <= 1.0
