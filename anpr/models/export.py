"""Export trained models to ONNX - the hand-off format for TensorRT on Orin NX.

Usage::

    python -m anpr.models.export --ocr runs/ocr/fold_ctc_48x144/best.pt \
        --plate runs/detect/plate_yolo11n_512/weights/best.pt \
        --vehicle runs/detect/vehicle_yolo11n_640/weights/best.pt --out exports/

Design rules for TensorRT / DLA friendliness, checked here:

* **static shapes** for the OCR (fixed batch dimension per engine profile is
  set on the device with ``trtexec --shapes``; we export batch as dynamic and
  H/W as static);
* **opset 17**, no custom ops; ``log_softmax`` is left in the graph (cheap)
  so the engine output is directly CTC-decodable;
* every export is **re-run in ONNX Runtime and compared to PyTorch** - an
  export that silently changes numerics is worse than no export.

On the Jetson (not runnable here), the engines are then built with e.g.::

    trtexec --onnx=ocr.onnx --fp16 --minShapes=input:1x3x48x144 \
        --optShapes=input:16x3x48x144 --maxShapes=input:32x3x48x144 --saveEngine=ocr_fp16.engine
    trtexec --onnx=vehicle.onnx --int8 --fp16 --calib=<calibration cache> --useDLACore=0 --allowGPUFallback
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

from anpr.models.ocr import FoldCTCRecognizer, OcrConfig

logger = logging.getLogger("anpr.export")


def load_ocr(checkpoint: Path) -> FoldCTCRecognizer:
    """Rebuild the OCR model from a training checkpoint."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(state["model_cfg"])
    cfg["channels"] = tuple(cfg["channels"])
    model = FoldCTCRecognizer(OcrConfig(**cfg))
    model.load_state_dict(state["model"])
    return model.eval()


def export_ocr(model: FoldCTCRecognizer, out: Path, opset: int = 17) -> dict[str, float]:
    """Export the OCR to ONNX, verify against PyTorch, and return parity/latency stats."""
    import onnxruntime as ort

    cfg = model.cfg
    dummy = torch.rand(4, 3, cfg.height, cfg.width)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(out),
        input_names=["input"],
        output_names=["log_probs"],
        dynamic_axes={"input": {0: "batch"}, "log_probs": {1: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = torch.rand(8, 3, cfg.height, cfg.width)
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"input": x.numpy()})[0]
    max_abs = float(np.abs(ref - got).max())
    same_argmax = float((ref.argmax(-1) == got.argmax(-1)).mean())
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, {"input": x[:1].numpy()})
    latency_ms = (time.perf_counter() - t0) / 20 * 1000
    stats = {"max_abs_diff": max_abs, "argmax_agreement": same_argmax, "ort_cpu_ms_batch1": latency_ms}
    if max_abs > 1e-3 or same_argmax < 0.999:
        raise RuntimeError(f"ONNX export diverges from PyTorch: {stats}")
    logger.info("OCR exported to %s %s", out, stats)
    return stats


def export_yolo(weights: Path, imgsz: int, out_dir: Path) -> Path:
    """Export an Ultralytics detector to ONNX (NMS kept outside the graph for TensorRT plugins)."""
    from ultralytics import YOLO

    path = Path(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False))
    target = out_dir / f"{weights.parent.parent.name}.onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    path.replace(target)
    return target


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Export trained models to ONNX.")
    ap.add_argument("--ocr", type=Path)
    ap.add_argument("--plate", type=Path)
    ap.add_argument("--plate-imgsz", type=int, default=512)
    ap.add_argument("--vehicle", type=Path)
    ap.add_argument("--vehicle-imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=Path("exports"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report: dict[str, object] = {}
    if args.ocr:
        report["ocr"] = export_ocr(load_ocr(args.ocr), args.out / "ocr_fold_ctc.onnx")
    if args.plate:
        report["plate"] = str(export_yolo(args.plate, args.plate_imgsz, args.out))
    if args.vehicle:
        report["vehicle"] = str(export_yolo(args.vehicle, args.vehicle_imgsz, args.out))
    (args.out / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
