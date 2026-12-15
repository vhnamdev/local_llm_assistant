#!/bin/sh
# Real Pi camera through Eye. Read-only: never touches the camera driver or motors.
#   ~/nimo/eye_view live [seconds]  serve annotated frames on 127.0.0.1:8090 (view through an SSH tunnel)
#   ~/nimo/eye_view clip [seconds]  record an annotated MP4 and print its path
set -eu
mode=${1:-live}; seconds=${2:-120}
case $mode in live|clip) ;; *) echo "usage: eye_view live|clip [seconds]" >&2; exit 2;; esac
case $seconds in ''|*[!0-9]*) echo "seconds must be an integer" >&2; exit 2;; esac
[ "$seconds" -ge 5 ] && [ "$seconds" -le 300 ] || { echo "seconds must be 5..300" >&2; exit 2; }
exec 9>/tmp/nimo-eye-camera.lock
if ! flock -n 9; then
  if [ "$mode" = live ]; then
    python3 -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8090/",timeout=2).close()' || { echo "Camera owner is starting or has no view; retry after session readiness." >&2; exit 1; }
    echo "Reusing active camera/detector. Open http://localhost:8090 through your SSH tunnel."
    exit 0
  fi
  echo "Camera already owned. Use eye_view live; clip recording requires ending the current session." >&2
  exit 1
fi
out=/home/pi/nimo/runs/eye_${mode}_$(date +%Y%m%d_%H%M%S)
sock=/home/pi/docker/tmp/nimo_eye_live.sock
[ -e "$sock" ] && { echo "Eye socket already exists: $sock (another Eye session?)" >&2; exit 1; }
mkdir -p /home/pi/nimo/runs
cp /home/pi/nimo/current/eye/ros_camera.py /home/pi/docker/tmp/nimo_eye_ros_camera.py
docker exec -d -u ubuntu MentorPi bash -c 'source /opt/ros/humble/setup.bash && exec python3 -u /home/ubuntu/shared/nimo_eye_ros_camera.py --socket /home/ubuntu/shared/nimo_eye_live.sock > /home/ubuntu/shared/nimo_eye_bridge.log 2>&1'
i=0; while [ ! -S "$sock" ]; do i=$((i+1)); [ $i -gt 60 ] && { echo "camera bridge did not start; see ~/docker/tmp/nimo_eye_bridge.log" >&2; exit 1; }; sleep .5; done
if [ "$mode" = live ]; then
  echo "Starting Eye (~10s warm-up); open http://localhost:8090 on the laptop. Ctrl+C to stop." >&2
  exec nice -n 5 /home/pi/nimo/eye --source "ros:$sock" --duration "$seconds" --headless --report "$out.json" --serve-mjpeg 8090
fi
nice -n 5 /home/pi/nimo/eye --source "ros:$sock" --duration "$seconds" --headless --report "$out.json" --save-video "$out.mp4" >&2
echo "$out.mp4"
