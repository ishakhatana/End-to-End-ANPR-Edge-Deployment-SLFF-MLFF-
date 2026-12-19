"""Collect Task 2 artefacts into the repository (checkpoints, metrics, curves, latency).

Run after ``scripts/train_all.sh``::

    python scripts/collect_task2_results.py

Copies the small, shareable outputs of each run into ``checkpoints/`` and
``docs/assets/task2/`` and writes ``docs/assets/task2/summary.json`` with
parameters, FLOPs, validation metrics and CPU ONNX latencies.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a script from any cwd

ROOT = Path(__file__).resolve().parents[1]
OCR_RUN = ROOT / "runs/ocr/fold_ctc_48x144"
PLATE_RUN = ROOT / "runs/detect/plate_yolo11n_512"
VEH_RUN = ROOT / "runs/detect/vehicle_yolo11n_640"
CKPT = ROOT / "checkpoints"
ASSETS = ROOT / "docs/assets/task2"


def ort_latency_ms(onnx_path: Path, shape: tuple[int, ...], runs: int = 30) -> float:
    """Median ONNX Runtime CPU latency for one input of ``shape``."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.rand(*shape).astype(np.float32)
    for _ in range(3):
        sess.run(None, {name: x})
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def yolo_stats(weights: Path, imgsz: int) -> dict[str, float]:
    """Parameters and GFLOPs of a trained YOLO model at ``imgsz``."""
    from ultralytics import YOLO

    _, params, _, gflops = YOLO(str(weights)).info(imgsz=imgsz, verbose=True)
    return {"params": int(params), "gflops": round(float(gflops), 2)}


def ocr_stats() -> dict[str, float]:
    """Parameters and GFLOPs of the trained OCR."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from anpr.models.export import load_ocr
    from anpr.models.ocr import count_parameters

    model = load_ocr(OCR_RUN / "best.pt")
    with FlopCounterMode(display=False) as fc:
        model(torch.rand(1, 3, model.cfg.height, model.cfg.width))
    return {"params": count_parameters(model), "gflops": round(fc.get_total_flops() / 1e9, 3)}


def main() -> None:
    """Copy artefacts and write the summary."""
    CKPT.mkdir(exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy(OCR_RUN / "best.pt", CKPT / "ocr_fold_ctc_best.pt")
    shutil.copy(PLATE_RUN / "weights/best.pt", CKPT / "plate_yolo11n_512_best.pt")
    shutil.copy(VEH_RUN / "weights/best.pt", CKPT / "vehicle_yolo11n_640_best.pt")
    for src, dst in [
        (OCR_RUN / "curves.png", "ocr_curves.png"),
        (OCR_RUN / "metrics.csv", "ocr_metrics.csv"),
        (OCR_RUN / "meta.json", "ocr_meta.json"),
        (PLATE_RUN / "results.csv", "plate_results.csv"),
        (PLATE_RUN / "results.svg", "plate_results.svg"),
        (PLATE_RUN / "meta.json", "plate_meta.json"),
        (VEH_RUN / "results.csv", "vehicle_results.csv"),
        (VEH_RUN / "results.svg", "vehicle_results.svg"),
        (VEH_RUN / "meta.json", "vehicle_meta.json"),
    ]:
        if src.is_file():
            shutil.copy(src, ASSETS / dst)
    for run, tag in [(PLATE_RUN, "plate"), (VEH_RUN, "vehicle")]:
        for name in ("confusion_matrix_normalized.svg", "BoxPR_curve.svg"):
            if (run / name).is_file():
                shutil.copy(run / name, ASSETS / f"{tag}_{name}")

    exports = ROOT / "exports"
    summary = {
        "ocr": {
            **ocr_stats(),
            "val": json.loads((OCR_RUN / "best_metrics.json").read_text()),
            "ort_cpu_ms": {
                "batch1": ort_latency_ms(exports / "ocr_fold_ctc.onnx", (1, 3, 48, 144)),
                "batch16": ort_latency_ms(exports / "ocr_fold_ctc.onnx", (16, 3, 48, 144)),
            },
        },
        "plate": {
            **yolo_stats(PLATE_RUN / "weights/best.pt", 512),
            "val": json.loads((PLATE_RUN / "val_metrics.json").read_text()),
            "ort_cpu_ms_batch1": ort_latency_ms(exports / "plate_yolo11n_512.onnx", (1, 3, 512, 512)),
        },
        "vehicle": {
            **yolo_stats(VEH_RUN / "weights/best.pt", 640),
            "val": json.loads((VEH_RUN / "val_metrics.json").read_text()),
            "ort_cpu_ms_batch1": ort_latency_ms(exports / "vehicle_yolo11n_640.onnx", (1, 3, 640, 640)),
        },
    }
    for tag, run in (("plate", PLATE_RUN), ("vehicle", VEH_RUN)):
        df = pd.read_csv(run / "results.csv")
        df.columns = [c.strip() for c in df.columns]
        summary[tag]["epochs"] = int(df["epoch"].max())
    (ASSETS / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
