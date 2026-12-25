#!/bin/sh
# Installed beside adapter.pt in the prepared Pi stage; ~/nimo/voice-mission points here.
set -eu
base=$(dirname "$(readlink -f "$0")")
cd "$base"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$base/brain:$base:$HOME/nimo/deps/sherpa_onnx"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
start_service() {
    pid=$(cat "$HOME/nimo/motion-service.pid" 2>/dev/null || true)
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
        # Sockets/PID files older than this boot belong to dead processes (left by a power-off).
        boot=$(uptime -s)
        for f in "$HOME/nimo/motion.sock" "$HOME/docker/tmp/nimo_motor_bridge.sock" \
                 "$HOME/docker/tmp/nimo_motor_bridge.pid" "$HOME/docker/tmp/nimo_motor_driver.pid"; do
            [ -e "$f" ] && [ -n "$(find "$f" ! -newermt "$boot")" ] && rm -f "$f" || true
        done
        if [ -S "$HOME/nimo/motion.sock" ]; then
            echo "Stale $HOME/nimo/motion.sock without a running service; check and remove it" >&2
            exit 1
        fi
        work=$(mktemp -d "$base/motion-service-XXXXXX")
        setsid "$HOME/nimo/.venv/bin/python" -u -m navigation.hardware_service --enable-motors \
            --report-dir "$work/controller" --lidar-yaw-deg 0 --odom-yaw-deg 180 --unknown-ray-m 1.5 > "$work/motion.log" 2>&1 < /dev/null &
        echo $! > "$HOME/nimo/motion-service.pid"
        echo "$work" > "$HOME/nimo/motion-service.dir"
    fi
}
wav=${1:?Expected a WAV file}
shift
if [ "$wav" = --listen ]; then
    # Hands-free: USB mic + speaker on the Pi, "hey nimo, <command>" (deployment/wake_listen_pi.py).
    start_service
    export NIMO_MOTION_LOG="$(cat "$HOME/nimo/motion-service.dir")/motion.log"
    exec "$HOME/nimo/.venv/bin/python" -W ignore -m deployment.wake_listen_pi "$@"
fi
if [ "$wav" = --area ]; then
    # Map-based skills: explore, surroundings, open_space, patrol, home, remember NAME, go_place NAME, search COLOR, check.
    start_service
    export NIMO_MOTION_LOG="$(cat "$HOME/nimo/motion-service.dir")/motion.log"
    exec "$HOME/nimo/.venv/bin/python" -W ignore -m deployment.area_skills_pi "$@"
fi
if [ "$wav" = --start-service ]; then
    start_service
    tries=0
    until [ -S "$HOME/nimo/motion.sock" ]; do
        if ! kill -0 "$(cat "$HOME/nimo/motion-service.pid")" 2>/dev/null || [ "$tries" -ge 120 ]; then
            cat "$(cat "$HOME/nimo/motion-service.dir")/motion.log" >&2
            exit 1
        fi
        tries=$((tries+1))
        sleep 0.25
    done
    echo "Motion service ready"
    exit 0
fi
if [ "$wav" = --stop-service ]; then
    # Stops the resident motion service; it restores the vendor motor writers on exit.
    pid=$(cat "$HOME/nimo/motion-service.pid" 2>/dev/null || true)
    [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null && echo "Stopping motion service $pid" || echo "No motion service running"
    exit 0
fi
if [ "$#" -eq 0 ]; then
    exec "$HOME/nimo/.venv/bin/python" -W ignore -m deployment.voice_drive_pi --wav "$wav"
fi
if [ "$#" -ne 1 ] || [ "$1" != --drive ]; then
    echo "Usage: voice-mission WAV [--drive] | voice-mission --listen [--dry-run] [--mic DEV] [--speaker DEV] | voice-mission --area SKILL [ARG] | voice-mission --start-service | voice-mission --stop-service" >&2
    exit 2
fi

# The motion service stays resident between commands (startup takes ~11 s); the first command
# transcribes while it starts. The service creates its socket only once sensors and policies are ready.
start_service
export NIMO_MOTION_LOG="$(cat "$HOME/nimo/motion-service.dir")/motion.log"
exec "$HOME/nimo/.venv/bin/python" -W ignore -m deployment.voice_drive_pi --wav "$wav" --drive
