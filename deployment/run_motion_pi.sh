#!/bin/sh
# Installed as ~/nimo/motion; Ctrl+C stops the service and restores vendor motor writers.
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$base/current"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$base/current/brain:$base/current"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
report="$base/runs/motion_$(date -u +%Y%m%dT%H%M%SZ)_$$"
exec "$base/.venv/bin/python" -u -m navigation.hardware_service \
  --enable-motors --report-dir "$report" "$@"
