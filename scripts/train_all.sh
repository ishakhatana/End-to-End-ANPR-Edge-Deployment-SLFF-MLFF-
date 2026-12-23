#!/usr/bin/env bash
# Reproduce every Task 2 training run (CPU-scoped configs; pass overrides for GPU runs).
#   bash scripts/train_all.sh                 # CPU, ~1.5 h on 2 cores
#   EXTRA="device=0" bash scripts/train_all.sh
set -euo pipefail
mkdir -p weights
[ -f weights/yolo11n.pt ] || python -c "import urllib.request as u; u.urlretrieve(\
'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt', 'weights/yolo11n.pt')"
python -m anpr.train.train_ocr --config configs/ocr_fold_ctc.yaml ${OCR_EXTRA:-}
python -m anpr.train.train_detector --config configs/plate_det_yolo11n.yaml ${EXTRA:-}
python -m anpr.train.train_detector --config configs/vehicle_det_yolo11n.yaml ${EXTRA:-}
# Plate detector v2 (the default): fine-tunes v1 with the two CC0 detector-only sources.
python -m anpr.data.download --data-root datasets --sources kedarsai_plates deepakat002_highway
python -m anpr.train.train_detector --config configs/plate_det_yolo11n_v2.yaml ${EXTRA:-}
python -m anpr.models.export --ocr runs/ocr/fold_ctc_48x144/best.pt \
  --plate runs/detect/plate_yolo11n_512_v2/weights/best.pt --plate-imgsz 512 \
  --vehicle runs/detect/vehicle_yolo11n_640/weights/best.pt --vehicle-imgsz 640 --out exports
