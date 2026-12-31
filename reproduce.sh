#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python3}" -B "$(dirname "$0")/reproduce.py" "$@"
