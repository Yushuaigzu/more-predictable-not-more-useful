#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${PYTHON:-python3}"
"$PY" -B sources.py
"$PY" -B endpoints.py
"$PY" -B wording.py
"$PY" -B refit.py
"$PY" -B analyze.py
"$PY" -B workbook.py
"$PY" -B verify.py
