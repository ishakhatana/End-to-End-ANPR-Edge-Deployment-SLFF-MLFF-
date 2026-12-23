#!/usr/bin/env bash
# Container entrypoint.
#   eda   (default) download any missing datasets, then run the EDA
#   test            run the unit tests (no network or data needed)
#   lint            ruff + black --check
#   evaluate        (model image) Task 3 end to end: download, EDA tables, OCR eval, pipeline, clusters
#   infer           (model image) annotate every image in /app/input into /app/reports/infer
#   train           (model image) all three CPU-scoped trainings (hours)
#   *               run the given command
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/app/datasets}"
OUT="${EDA_OUT:-/app/reports/eda}"
UVH_TRAIN="${UVH_TRAIN_IMAGES:-600}"
UVH_VAL="${UVH_VAL_IMAGES:-300}"

case "${1:-eda}" in
  eda)
    python -m anpr.data.download --data-root "$DATA_ROOT" --uvh-train-images "$UVH_TRAIN" --uvh-val-images "$UVH_VAL" || \
      echo "WARNING: some downloads failed; running EDA on what is available"
    python -m anpr.eda.run --data-root "$DATA_ROOT" --out "$OUT"
    echo "Open $OUT/index.html (mounted at ./reports/eda/index.html on the host)."
    ;;
  test) shift; exec python -m pytest "$@" ;;
  evaluate) exec bash scripts/run_evaluation.sh ;;
  infer)
    shift
    if [ "$#" -eq 0 ]; then set -- /app/input; fi
    exec python -m anpr.models.infer "$@" --out /app/reports/infer
    ;;
  train) exec bash scripts/train_all.sh ;;
  lint) ruff check . && black --check . ;;
  *) exec "$@" ;;
esac
