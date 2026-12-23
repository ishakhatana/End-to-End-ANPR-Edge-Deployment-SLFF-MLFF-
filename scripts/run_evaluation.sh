#!/usr/bin/env bash
# Task 3, end to end, from a clean checkout: download the plate sources, build the EDA tables,
# evaluate the OCR, run the full pipeline (both modes), cluster the failures, run the MLFF stress
# tests and render the figures. Uses the committed checkpoints; ~10-15 min on a laptop CPU.
#   bash scripts/run_evaluation.sh            (or: docker compose run --rm evaluate)
# Results: reports/{eda,ocr_eval,e2e,failures,stress,task3_figures}
set -euo pipefail
DATA_ROOT="${DATA_ROOT:-datasets}"
export PYTHONPATH="${PYTHONPATH:-.}"

python -m anpr.data.download --data-root "$DATA_ROOT" --sources witvix_trucks saisirishan_plates datacluster_plates
python -m anpr.eda.run --data-root "$DATA_ROOT" --out reports/eda
python -m anpr.eval.ocr_eval --checkpoint checkpoints/ocr_fold_ctc_best.pt --data-root "$DATA_ROOT" \
    --cache-dir "$DATA_ROOT/_cache/ocr_crops" --out reports/ocr_eval/baseline
python -m anpr.eval.e2e --data-root "$DATA_ROOT" --no-whole-frame --out reports/e2e/gated
python -m anpr.eval.e2e --data-root "$DATA_ROOT" --out reports/e2e/whole
python -m anpr.eval.failures --e2e reports/e2e/whole --cache-index "$DATA_ROOT/_cache/ocr_crops/index.csv" \
    --out reports/failures
python -m anpr.eval.stress --cache-dir "$DATA_ROOT/_cache/ocr_crops" --out reports/stress
python scripts/make_task3_figures.py --out reports/task3_figures
echo "Done. Summary: reports/e2e/whole/summary.json; figures: reports/task3_figures/"
