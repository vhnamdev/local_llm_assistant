#!/bin/sh
# Installed as /home/pi/nimo/audio. Models remain resident for the SSH session.
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$base/current"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$base/deps/sherpa_onnx:$base/current/brain:$base/current"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export YOLO_CONFIG_DIR="$base/ultralytics" MPLCONFIGDIR="$base/matplotlib"
exec "$base/.venv/bin/python" -u -m ear.ssh_audio --threads 1 \
  --asr-backend zipformer --asr-model "$base/models/zipformer_online_int8" "$@"
