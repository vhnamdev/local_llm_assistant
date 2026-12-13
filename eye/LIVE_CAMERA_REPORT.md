# Eye on the real Pi camera — 2026-12-07

Successfully read the physical camera's RGB stream and ran the deployed mixed
INT8 Eye on the Pi for30.04s. The camera is exposed by the existing
`ascamera` driver inside Docker container `MentorPi`, not `/dev/video0`.
RGB topic: `/ascamera/camera_publisher/rgb0/image`,640×480 BGR8,
frame `ascamera_color_0`. No driver parameters, motor commands or startup
services were changed.

Added `eye/ros_camera.py`: a best-effort depth1 ROS subscription keeps one latest
image; the host requests new images over a local Unix socket in the existing
shared directory. No JPEG compression or network image service is involved.
The host validates dimensions, encoding, stride, packet bounds and sequence;
original ROS timestamps and callback monotonic receipt times are recorded.
Only the small bridge needs ROS, inside the container. Eye itself runs in the
existing host venv. `eye.demo` now accepts `ros:/socket/path` and bounded
`--duration`; ordinary camera/video sources remain available.

## Results

| Measurement |Observed result |
| --- | --- |
| Camera-only bridge sample, no AI or video encoding |88 frames/10.10s; callback rate8.56Hz |
| RGB callback rate during Eye test |7.28Hz |
| Display/recording loop |220 frames/30.04s =7.32FPS |
| Model throughput |125 runtime forwards =4.16Hz, plus2 startup warmups |
| Delivered low640 inference |179.5ms mean,295.1ms P95;85 observed results |
| Delivered high960 inference |417.7ms mean,656.6ms P95;26 observed results |
| Bridge receipt→record age |23.6ms P95 |
| Frames with any visible box |22/220; maximum4 boxes |

Inference timings are the real Eye worker times, not the earlier COCO128 canvas
benchmark. The4:3 camera changes model input shapes and the full camera/ROS/
tracking/recording workload differs. Only newly received results drained by the
display loop contribute to the timing breakdown; worker counts also include
results overwritten in bounded slots or finishing at shutdown.

The input already arrives slowly through the existing ROS/bridge path without
AI. The exact camera/driver/ROS scheduling bottleneck is not localized. Do not
equate this with an independently measured sensor hardware frame rate.

Bounding boxes are intermittent. Approximate result age at display logging:
low mean328ms/P95562ms, high mean584ms/P95906ms.87% of delivered low results
and100% of high results exceed250ms, the unchanged large-box display TTL. This
causes expiry; optical-flow validation and detections also affect visibility.
Small high-pass tracks retain their original1.2s TTL. No display TTL or motor/
sensor freshness limit was relaxed to hide stale results.

Thus the real camera test passes connection/inference checks, but fails a
smooth, continuously visible-box goal. The synthetic replay's20FPS is not a
real-camera result. Next useful work is source-rate diagnosis and making result
consumption/render timing independent of slow camera arrivals, then reviewing
display-only TTL against measured latency. Real object/depth freshness must
remain explicit.

## Visual check and limitations

Offline inference on the first frame of the separate camera-only sample
predicts `laptop`, `person`, `cup` at640 and `laptop`, `person`, `keyboard`, `tv`
at960. These are model labels, not reviewed ground truth. The low-confidence
`cup` label lies over the drink container and needs review; classes differ by
resolution. No accuracy, recall, physical range or99% result can be established
from this single scene. This experiment did not change calibration weights or
connect detections to navigation/skills.

Evidence: `eye/runs/live_pi_v1/`: original camera recording, JSON camera sequence/
timestamps, bridge logs, camera-only sample, annotated snapshot, summary and
tests. `camera_snapshot_detections.jpg` is **offline frame inference**, not an
example of continuously visible live boxes. The original MP4 encodes30FPS and
therefore plays faster than wall time. `eye_camera_live_01_realtime.mp4` retimes
the same220 frames to the measured mean7.32FPS, without interpolation; original
irregular per-frame timing remains in JSON.

PC17 Eye tests pass. Pi15 pass,2 export-fixture tests skip because the PC-only
`onnx` package is absent; native real-camera INT8 ran successfully. Both bridge
processes exit on client disconnect and remove their own sockets. No always-on
camera service remains from this test.

## Reproduce on the Pi

In one SSH terminal:

```bash
cp ~/nimo/current/eye/ros_camera.py ~/docker/tmp/nimo_eye_ros_camera.py
docker exec -u ubuntu MentorPi bash -c \
  'source /opt/ros/humble/setup.bash && python3 -u /home/ubuntu/shared/nimo_eye_ros_camera.py --socket /home/ubuntu/shared/nimo_eye_live.sock'
```

After the bridge reports ready, in another SSH terminal:

```bash
~/nimo/eye --source ros:/home/pi/docker/tmp/nimo_eye_live.sock \
  --duration 30 --headless --report /home/pi/nimo/runs/camera_next.json \
  --save-video /home/pi/nimo/runs/camera_next.mp4
```

Choose new report/video paths. The bridge exits when the consumer closes; its
accept deadline is90s and camera reads have bounded waits. It never starts or
stops the existing vendor camera driver or motor nodes.
