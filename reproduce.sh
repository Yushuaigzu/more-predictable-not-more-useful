#!/usr/bin/env bash
# Verify this release: checksums and the A1-A3 analysis cross-checks.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1

PY="${PYTHON:-python3}"

echo "== 1/2  MANIFEST.sha256 =="
"$PY" verify_manifest.py

echo "== 2/2  Analysis cross-checks =="
if ! "$PY" -c "import numpy, scipy" 2>/dev/null; then
  echo "ERROR: $PY lacks numpy/scipy; set PYTHON=/path/to/python" >&2
  exit 1
fi
"$PY" code/analysis/verify.py

echo "All checks passed."
