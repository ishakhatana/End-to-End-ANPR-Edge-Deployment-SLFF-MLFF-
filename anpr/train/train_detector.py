"""Fine-tune a YOLO detector (vehicles or plates) from a YAML config.

Usage::

    python -m anpr.train.train_detector --config configs/plate_det_yolo11n.yaml
    python -m anpr.train.train_detector --config configs/vehicle_det_yolo11n.yaml epochs=100 device=0

The Ultralytics trainer is used as a library: the repository owns the data
export (same splits and leakage groups as the EDA), the config, the seed and
the run bookkeeping. Outputs under ``runs/detect/<name>/``: Ultralytics'
``weights/best.pt``, ``results.csv`` and plots, plus our ``meta.json`` and
``val_metrics.json`` (mAP50, mAP50-95, precision, recall, per-class AP).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from anpr.data.registry import load_all, load_with_extras
from anpr.train.utils import load_config, parse_overrides, run_metadata, seed_everything, write_json
from anpr.train.yolo_export import export_vehicle_crops, export_yolo

logger = logging.getLogger("anpr.train.detector")

# Keys passed straight through to ``YOLO.train``.
TRAIN_KEYS = (
    "epochs", "imgsz", "batch", "device", "workers", "patience", "optimizer", "lr0", "lrf",
    "cos_lr", "close_mosaic", "mosaic", "mixup", "degrees", "translate", "scale", "fliplr",
    "hsv_h", "hsv_s", "hsv_v", "seed", "deterministic", "amp", "cache", "rect", "single_cls",
)  # fmt: skip


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    """Export data, train, validate and write metrics; returns the validation summary."""
    from ultralytics import YOLO

    seed_everything(cfg["seed"])
    data_dir = Path(cfg["yolo_dir"])
    if not (data_dir / "data.yaml").is_file() or cfg.get("rebuild_data", False):
        data_root = Path(cfg["data_root"])
        extras = cfg.get("extra_sources") or {}
        records = load_with_extras(data_root, list(extras)) if extras else load_all(data_root)
        core = [r for r in records if r.source not in extras]
        stats = export_yolo(core, data_dir, cfg["task"], cfg.get("max_images"))
        export_info: dict[str, Any] = {"core": stats.__dict__}
        # Detector-only extras: "frames" -> vehicle crops (as deployed), "images" -> as-is.
        for key, spec in extras.items():
            recs = [r for r in records if r.source == key]
            if spec.get("mode") == "vehicle_crops":
                export_info[key] = export_vehicle_crops(
                    recs, data_dir, Path(cfg["vehicle_weights"]), max_per_split=spec.get("max_images")
                )
            else:
                export_info[key] = export_yolo(recs, data_dir, cfg["task"], spec.get("max_images")).__dict__
        write_json(data_dir / "export_stats.json", export_info)

    project = Path(cfg["run_dir"]).resolve()
    model = YOLO(cfg["weights"])
    train_args = {k: cfg[k] for k in TRAIN_KEYS if k in cfg}
    model.train(
        data=str(data_dir / "data.yaml"),
        project=str(project),
        name=cfg["name"],
        exist_ok=True,
        plots=True,
        verbose=False,
        **train_args,
    )
    run_dir = project / cfg["name"]
    best = YOLO(str(run_dir / "weights" / "best.pt"))
    val = best.val(
        data=str(data_dir / "data.yaml"),
        imgsz=cfg["imgsz"],
        batch=cfg.get("batch", 16),
        device=cfg.get("device", "cpu"),
        split="val",
        plots=False,
        verbose=False,
        project=str(project),
        name=f"{cfg['name']}_val",
        exist_ok=True,
    )
    names = best.names
    summary = {
        "mAP50": float(val.box.map50),
        "mAP50_95": float(val.box.map),
        "precision": float(val.box.mp),
        "recall": float(val.box.mr),
        "per_class_AP50": {
            names[int(c)]: float(ap) for c, ap in zip(val.box.ap_class_index, val.box.ap50, strict=True)
        },
        "per_class_AP50_95": {
            names[int(c)]: float(ap) for c, ap in zip(val.box.ap_class_index, val.box.ap, strict=True)
        },
        "speed_ms_per_image_cpu": val.speed,
    }
    write_json(run_dir / "val_metrics.json", summary)
    write_json(run_dir / "meta.json", run_metadata(cfg))
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Fine-tune a YOLO detector.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = train(load_config(args.config, parse_overrides(args.overrides)))
    logger.info("validation: %s", {k: v for k, v in summary.items() if not isinstance(v, dict)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
