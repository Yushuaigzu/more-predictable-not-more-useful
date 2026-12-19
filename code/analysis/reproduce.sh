#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -x "$HOME/.local/share/machine-idiolects/r-env/bin/Rscript" ]]; then
    export PATH="$HOME/.local/share/machine-idiolects/r-env/bin:$PATH"
fi
if [[ -x "$HOME/.venvs/machine-idiolects/bin/python" ]]; then
    export PATH="$HOME/.venvs/machine-idiolects/bin:$PATH"
fi
PY="${PYTHON:-python3}"
"$PY" -B sources.py
"$PY" -B endpoints.py
"$PY" -B wording.py
"$PY" -B refit.py
"$PY" -B analyze.py
"$PY" -B workbook.py
"$PY" -B verify.py
