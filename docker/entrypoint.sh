#!/usr/bin/env bash
# Container entrypoint.
#   eda   (default) download any missing datasets, then run the EDA
#   test            run the unit tests (no network or data needed)
#   lint            ruff + black --check
#   *               run the given command
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/app/datasets}"
OUT="${EDA_OUT:-/app/reports/eda}"
UVH_IMAGES="${UVH_IMAGES:-600}"

case "${1:-eda}" in
  eda)
    python -m anpr.data.download --data-root "$DATA_ROOT" --uvh-images "$UVH_IMAGES" || \
      echo "WARNING: some downloads failed; running EDA on what is available"
    python -m anpr.eda.run --data-root "$DATA_ROOT" --out "$OUT"
    echo "Open $OUT/index.html (mounted at ./reports/eda/index.html on the host)."
    ;;
  test) shift; exec python -m pytest "$@" ;;
  lint) ruff check . && black --check . ;;
  *) exec "$@" ;;
esac
