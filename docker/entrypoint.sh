#!/usr/bin/env bash
# Container entrypoint.
#   eda   (default) download any missing datasets, then run the EDA
#   test            run the unit tests (no network or data needed)
#   lint            ruff + black --check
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
  lint) ruff check . && black --check . ;;
  *) exec "$@" ;;
esac
