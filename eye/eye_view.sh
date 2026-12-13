#!/bin/sh
# Real Pi camera through Eye. Read-only: never touches the camera driver or motors.
#   ~/nimo/eye_view live [seconds]  serve annotated frames on 127.0.0.1:8090 (view through an SSH tunnel)
#   ~/nimo/eye_view clip [seconds]  record an annotated MP4 and print its path
set -eu
mode=${1:-live}; seconds=${2:-120}
case $mode in live|clip) ;; *) echo "usage: eye_view live|clip [seconds]" >&2; exit 2;; esac
case $seconds in ''|*[!0-9]*) echo "seconds must be an integer" >&2; exit 2;; esac
[ "$seconds" -ge 5 ] && [ "$seconds" -le 300 ] || { echo "seconds must be 5..300" >&2; exit 2; }
out=/home/pi/nimo/runs/eye_${mode}_$(date +%Y%m%d_%H%M%S)
sock=/home/pi/docker/tmp/nimo_eye_live.sock
[ -e "$sock" ] && { echo "Eye socket already exists: $sock (another Eye session?)" >&2; exit 1; }
mkdir -p /home/pi/nimo/runs
cp /home/pi/nimo/current/eye/ros_camera.py /home/pi/docker/tmp/nimo_eye_ros_camera.py
docker exec -d -u ubuntu MentorPi bash -c 'source /opt/ros/humble/setup.bash && exec python3 -u /home/ubuntu/shared/nimo_eye_ros_camera.py --socket /home/ubuntu/shared/nimo_eye_live.sock > /home/ubuntu/shared/nimo_eye_bridge.log 2>&1'
i=0; while [ ! -S "$sock" ]; do i=$((i+1)); [ $i -gt 60 ] && { echo "camera bridge did not start; see ~/docker/tmp/nimo_eye_bridge.log" >&2; exit 1; }; sleep .5; done
if [ "$mode" = live ]; then
  echo "Starting Eye (~10s warm-up); open http://localhost:8090 on the laptop. Ctrl+C to stop." >&2
  exec /home/pi/nimo/eye --source "ros:$sock" --duration "$seconds" --headless --report "$out.json" --serve-mjpeg 8090
fi
/home/pi/nimo/eye --source "ros:$sock" --duration "$seconds" --headless --report "$out.json" --save-video "$out.mp4" >&2
echo "$out.mp4"
