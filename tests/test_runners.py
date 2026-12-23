"""Smoke and logic tests for the runners: training utilities, OCR trainer, evaluation CLIs, downloader.

These run on the synthetic fixtures (no network, no real data) and keep the
models tiny, so the whole file takes well under a minute on a laptop CPU.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from anpr.data import download  # noqa: E402
from anpr.data.parsers.common import make_plate  # noqa: E402
from anpr.data.schema import BBox, ImageRecord  # noqa: E402
from anpr.eval import e2e, failures, ocr_eval  # noqa: E402
from anpr.models.pipeline import PlateRead, VehicleRead  # noqa: E402
from anpr.train import utils  # noqa: E402
from anpr.train.train_ocr import train  # noqa: E402

# ---------------------------------------------------------------- training utilities


def test_overrides_are_yaml_typed_and_dotted_keys_nest(tmp_path: Path) -> None:
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("epochs: 1\nsynthetic:\n  per_epoch: 10\n")
    over = utils.parse_overrides(["epochs=5", "lr=1e-3", "device=cpu", "synthetic.per_epoch=0", "flag=true"])
    assert over == {"epochs": 5, "lr": 1e-3, "device": "cpu", "synthetic.per_epoch": 0, "flag": True}
    cfg = utils.load_config(cfg_path, over)
    assert cfg["epochs"] == 5 and cfg["synthetic"]["per_epoch"] == 0


def test_run_metadata_and_json_and_seed(tmp_path: Path) -> None:
    meta = utils.run_metadata({"a": 1})
    assert {"config", "git_commit", "python", "torch"} <= set(meta)
    utils.write_json(tmp_path / "x" / "m.json", meta | {"path": tmp_path})
    assert json.loads((tmp_path / "x" / "m.json").read_text())["config"] == {"a": 1}
    utils.seed_everything(3)
    a = torch.rand(3)
    utils.seed_everything(3)
    assert torch.equal(a, torch.rand(3))
    assert utils.resolve_device("cpu").type == "cpu"


# ---------------------------------------------------------------- OCR trainer + OCR evaluation


def test_ocr_training_smoke_and_ocr_eval(data_root: Path, tmp_path: Path) -> None:
    over = {
        "data_root": str(data_root),
        "cache_dir": str(tmp_path / "cache"),
        "run_dir": str(tmp_path / "runs"),
        "name": "smoke",
        "epochs": 2,
        "batch_size": 4,
        "workers": 0,
        "device": "cpu",
        "synthetic.per_epoch": 8,
        "synthetic.epochs": 1,
        "model.pretrained": False,  # no weight download in tests
    }
    best = train(utils.load_config(Path("configs/ocr_fold_ctc.yaml"), over))
    run = tmp_path / "runs" / "smoke"
    assert {"meta.json", "metrics.csv", "best.pt", "last.pt"} <= {p.name for p in run.iterdir()}
    assert best["epoch"] in (1, 2) and 0.0 <= best["val_fixed_exact"] <= 1.0
    metrics = pd.read_csv(run / "metrics.csv")
    assert list(metrics.phase) == ["synthetic+real", "real"]

    df = ocr_eval.predict(run / "best.pt", tmp_path / "cache")
    assert len(df) > 0 and {"raw", "repaired", "ed", "layout"} <= set(df.columns)
    table = ocr_eval.slice_table(df, "layout")
    assert table.n.sum() == len(df)


# ---------------------------------------------------------------- end-to-end evaluation logic


def _record(tmp_path: Path) -> ImageRecord:
    img = tmp_path / "f.jpg"
    cv2.imwrite(str(img), np.zeros((100, 200, 3), np.uint8))
    plates = [
        make_plate(BBox(10, 10, 60, 30), "KA01AB1234"),
        make_plate(BBox(120, 60, 170, 80), "MH12DE1433"),
    ]
    return ImageRecord("witvix_trucks", "f", img, 200, 100, split="val", plates=plates)


def _read(box: BBox, text: str) -> PlateRead:
    return PlateRead(box, 0.9, text, text, 0.8, True)


def test_evaluate_image_matches_and_counts_false_reads(tmp_path: Path) -> None:
    rec = _record(tmp_path)
    out = [
        VehicleRead(BBox(0, 0, 100, 50), "car", 0.9, [_read(BBox(11, 10, 60, 31), "KA01AB1234")]),
        VehicleRead(None, "unknown", 0.0, [_read(BBox(150, 0, 190, 10), "XX")]),  # matches nothing
    ]
    rows, false_reads = e2e.evaluate_image(rec, out)
    assert [r["exact"] for r in rows] == [True, False]
    assert rows[0]["vehicle_found"] and rows[0]["detected"] and rows[0]["vehicle_class"] == "car"
    assert not rows[1]["detected"] and rows[1]["ed"] == len("MH12DE1433")  # a miss is an empty read
    assert len(false_reads) == 1 and false_reads[0]["read"] == "XX"


def test_run_summarise_and_slices_with_a_stub_pipeline(tmp_path: Path) -> None:
    rec = _record(tmp_path)

    def stub(frame: np.ndarray) -> list[VehicleRead]:
        assert frame.shape == (100, 200, 3)
        return [VehicleRead(None, "unknown", 0.0, [_read(BBox(10, 10, 60, 30), "KA01AB1234")])]

    df, fr, secs = e2e.run([rec], stub)  # type: ignore[arg-type]
    summary = e2e.summarise(df, fr)
    assert summary["funnel"] == {
        "labelled_plates": 2,
        "vehicle_found": 2,
        "plate_detected_iou50": 1,
        "read_exactly": 1,
    }
    assert summary["detection"]["precision_iou50"] == 1.0 and secs >= 0
    assert e2e.slice_table(df, "layout").n.sum() == 2


# ---------------------------------------------------------------- failure clustering CLI


def test_failures_cli_on_synthetic_inputs(tmp_path: Path) -> None:
    e2e_dir, cache = tmp_path / "e2e", tmp_path / "cache"
    e2e_dir.mkdir()
    cache.mkdir()
    rows = [
        # uid, ref, read, layout, best_iou, detected, box_h, light
        ("u/1", "KA01AB1234", "KA01AB1234", "single_line", 0.9, True, 40, "day"),
        ("u/2", "KA01AB1234", "", "single_line", 0.0, False, 40, "day"),
        ("u/3", "KA01AB1234", "KA01AB1284", "single_line", 0.9, True, 12, "night"),
        ("u/4", "KA01AB1234", "KAO1AB1234", "two_line", 0.9, True, 50, "day"),
    ]
    pd.DataFrame(
        [
            {
                "uid": u, "plate_idx": 0, "source": "witvix_trucks", "light": light, "layout": lay,
                "box_h": h, "has_text": True, "ref": ref, "detected": det, "best_iou": iou,
                "read": read, "valid": True, "ed": 0 if read == ref else 1, "exact": read == ref,
            }
            for u, ref, read, lay, iou, det, h, light in rows
        ]
    ).to_csv(e2e_dir / "plates.csv", index=False)  # fmt: skip
    eda = pd.DataFrame(
        {"uid": [r[0] for r in rows], "plate_idx": 0, "crop_sharpness": [3000, 3000, 100, 3000],
         "valid_format": True, "vehicle_group": "car"}  # fmt: skip
    )
    eda.to_csv(tmp_path / "eda.csv", index=False)
    pd.DataFrame({"uid": [r[0] for r in rows], "plate_idx": 0, "repaired": [r[1] for r in rows]}).to_csv(
        tmp_path / "oracle.csv", index=False
    )
    for k in range(len(rows)):
        cv2.imwrite(str(cache / f"c{k}.png"), np.full((20, 60, 3), 255 if k == 2 else 90, np.uint8))
    pd.DataFrame(
        {"uid": [r[0] for r in rows], "plate_idx": 0, "crop": [f"c{k}.png" for k in range(4)]}
    ).to_csv(cache / "index.csv", index=False)
    out = tmp_path / "out"
    args = {
        "--e2e": e2e_dir,
        "--eda-plates": tmp_path / "eda.csv",
        "--ocr-oracle": tmp_path / "oracle.csv",
        "--cache-index": cache / "index.csv",
        "--out": out,
    }
    failures.main([x for k, v in args.items() for x in (k, str(v))])
    f = pd.read_csv(out / "failures.csv")
    assert dict(zip(f.uid, f.cluster, strict=True)) == {
        "u/2": "missed_plate",
        "u/3": "same_class_swap",
        "u/4": "confusable_chars",
    }
    assert dict(zip(f.uid, f.stage, strict=True))["u/3"] == "crop_from_detector"  # the oracle read it right
    summary = json.loads((out / "summary.json").read_text())
    assert summary["failures"] == 3 and summary["plates"] == 4
    flags = f.set_index("uid")
    assert flags.loc["u/3", "small"] and flags.loc["u/3", "night_glare"]


# ---------------------------------------------------------------- downloader (no network)


def test_select_subset_is_deterministic_and_nested() -> None:
    names = [f"img_{i}.jpg" for i in range(50)]
    small, large = download.select_subset(names, 5), download.select_subset(list(reversed(names)), 10)
    assert small == large[:5] and len(set(large)) == 10


def test_download_cli_reports_failures_and_skips_done_sources(tmp_path: Path, monkeypatch) -> None:
    calls: list[str] = []

    def fake_kaggle(slug: str, dest: Path, force: bool = False) -> None:
        calls.append(slug)
        if "witvix" in slug:
            raise ConnectionError("offline")

    monkeypatch.setattr(download, "download_kaggle", fake_kaggle)
    code = download.main(["--data-root", str(tmp_path), "--sources", "witvix_trucks", "kedarsai_plates"])
    assert code == 0  # one source failed, the other succeeded: partial success is not a fatal error
    assert calls == [download.WITVIX_SLUG, download.KEDARSAI_SLUG]
    assert download.main(["--data-root", str(tmp_path), "--sources", "witvix_trucks"]) == 1


# ---------------------------------------------------------------- detector trainer (tiny)


def test_detector_training_smoke(data_root: Path, tmp_path: Path) -> None:
    weights = Path("weights/yolo11n.pt")
    if not weights.is_file():
        pytest.skip("base YOLO weights not downloaded")
    from anpr.train.train_detector import train as train_detector

    over = {
        "data_root": str(data_root),
        "yolo_dir": str(tmp_path / "yolo"),
        "run_dir": str(tmp_path / "runs"),
        "weights": str(weights),
        "epochs": 1,
        "imgsz": 64,
        "batch": 2,
        "workers": 0,
        "max_images": {"train": 4, "val": 2},
    }
    summary = train_detector(utils.load_config(Path("configs/plate_det_yolo11n.yaml"), over))
    assert 0.0 <= summary["mAP50"] <= 1.0
    run = tmp_path / "runs" / "plate_yolo11n_512"
    assert (run / "weights" / "best.pt").is_file() and (run / "val_metrics.json").is_file()
    assert json.loads((tmp_path / "yolo" / "export_stats.json").read_text())["core"]["images"]["train"] <= 4


def test_billing_table_counts_false_reads_as_wrong() -> None:
    df = pd.DataFrame(
        {
            "has_text": [True, True, True, True],
            "detected": [True, True, True, False],
            "valid": [True, True, False, False],
            "exact": [True, False, False, False],
            "ocr_conf": [0.99, 0.80, 0.99, 0.0],
        }
    )
    t = e2e.billing_table(df, n_false_valid=1).set_index("min_ocr_conf")
    assert t.loc[0.0, "billed_reads"] == 2 and t.loc[0.0, "correct"] == 1
    assert t.loc[0.0, "text_precision"] == pytest.approx(1 / 3, abs=1e-3)  # the false read counts
    assert t.loc[0.95, "billed_reads"] == 1 and t.loc[0.95, "plates_billed_correctly"] == 0.25
