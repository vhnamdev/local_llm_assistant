#!/bin/sh
# Install this file as /home/pi/nimo/eye, beside the existing run launcher.
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "$base/run" -m eye --weights "$base/current/eye/models/yolo26n_int8.onnx" "$@"
