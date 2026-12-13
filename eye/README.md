# NIMO Eye

Local near-first vision module imported into `local_llm_assistant` on2026-12-07.
Runtime uses only this project and installed Python packages: no sibling-project
paths, ROS imports, symlinks to external weights, cloud inference or motor output.
The originating prototype is retained separately for research history.

One YOLO26n model runs one rectangular full-frame pass per selected runtime image.
Normal size640; a960 pass replaces a normal pass roughly once per second. Camera
input keeps the latest pending frame. Separate low/high result slots preserve
infrequent high results. Display tracking uses optical flow and source timestamps;
estimated boxes carry age/`EST` labels and expire after.25s, or1.2s for small boxes
measured by a high pass. Startup warmup makes two calls once, before the stream.

## Sharing CPU with Ear and SLM

`Eye(..., high_allowed=callback)` optionally defers960 passes while the
callback returns `False`; normal640 inference continues. Defaults preserve
existing scheduling. Use a shared coordinator/event, for example
`high_allowed=lambda: not voice_busy.is_set()`, set around the Ear→SLM job
and cleared in `finally`. The callback runs in the inference worker and must
return a boolean quickly without blocking. An already running960 pass finishes;
a deferred due pass resumes when allowed. Standalone CLI processes do not
coordinate automatically; the test harness demonstrates the shared policy.
Deferral can delay refreshing far/small detections. No timestamps, TTLs,
confidence rules or model weights are changed.

[Real-camera three-module measurements](../ear/runs/triple_load_20261212/REPORT.md):
selected CV3.90Hz versus3.98Hz alone, speech text p952.44s; full planning
p953.30s. Observation age p95~580ms exceeds the unchanged250ms physical gate.
This is resource/scheduling evidence, not physical-control acceptance.
That earlier benchmark did not deploy a runtime. The subsequent integrated
`ear.ssh_audio --cv-source ... --cv-report ...` uses `eye.service.SharedVision`
and a shared busy event, including a one-second idle window before960 resumes.
`ear/laptop_audio.py --robot` selects the installed Pi launcher and starts the
existing ROS RGB reader automatically. It supervises one headless CV worker;
do not run a duplicate standalone Eye alongside it. Actual boxes can be drained
with `Eye.measurements()` independently of display/camera waits; the existing
`Eye.view()` display path remains available separately. Headless service reports
retain at most4096 observations, with truncation counts, source stamps, native
classes/boxes and errors; no room images/video are saved.
[Runtime integration evidence](../ear/runs/runtime_integration_20261212/REPORT.md).

## Run

From the repository root, using the current Python environment:

```bash
python -m pip install -r eye/requirements.txt
python -m eye --source 0 --report eye/runs/camera_01.json
```

The example is optional and requires no camera:

```bash
python -m eye.make_example --out eye/runs/pan_01.mp4
python -m eye --source eye/runs/pan_01.mp4 --headless \
  --report eye/runs/replay_01.json --save-video eye/runs/replay_01.mp4
```

Choose fresh output paths. Q/Escape closes the interactive window. Other options:
`--weights`, `--device`, `--low`, `--high`, `--high-interval`. CLI default is CPU mixed INT8
with `eye/models/yolo26n_int8.onnx`; the direct API retains the Torch baseline. The optional ONNX CPU backend
accepts both FP32 and calibrated INT8 models through `--weights`; see below.
The demo sets the requested Torch thread count (default one) and one OpenCV thread; the API
does not silently change global thread counts. Measure combined Pi workloads
before selecting thread counts or claiming target-hardware throughput.

The real Pi camera is currently provided by Docker ROS2 `ascamera`, not a V4L2
source0. It has now been tested using a local read-only RGB bridge with
`--source ros:/socket/path --duration 30`. See `LIVE_CAMERA_REPORT.md` for setup,
actual camera video and limitations:7.32 display FPS/4.16 inference Hz, with
intermittent boxes under the current latency/TTL. Do not use the earlier
synthetic replay to claim a smooth real camera stream.

## INT8 and ONNX CPU

Runtime needs `onnxruntime==1.23.2`. Model export/calibration additionally needs
the packages in `eye/requirements-quantization.txt`; run that step on the PC.
Preprocessing, end-to-end box layout, confidence threshold, class-aware and
cross-class NMS, scheduler and display/observation separation are shared with
the original Torch backend. CPU execution is explicit; there is no silent
fallback if an ONNX model or dependency fails.

```bash
python -m pip install -r eye/requirements-quantization.txt
python -m eye.quantize --data /path/to/coco128 --keep-head-fp32 \
  --out eye/runs/my_quant_export
python -m eye.benchmark_quantization --data /path/to/coco128 \
  --build eye/runs/my_quant_export --report eye/runs/my_quant_comparison.json
```

The fixed seed42 split uses64 calibration and64 development smoke images, with
file/label hashes recorded before export. Calibration uses the exact Eye input
transform at both640/960. Static QDQ quantizes Conv activations to uint8 and
per-channel weights to int8. The selected mixed candidate keeps the24 detection
head convolutions FP32; non-Conv operators and model input/output also stay FP32.
It is not an entirely INT8 graph. Without `--keep-head-fp32`, all Conv nodes are
quantized; that initial candidate lost too much recall and is retained as a
rejected experiment. No SLM or other NIMO module is quantized by these commands.

See `QUANTIZATION_REPORT.md` for the target measurements, quality tradeoff and
Pi launch command. This COCO training-image smoke data is not an independent
camera evaluation, a near/far depth test or evidence of99% accuracy.

`eye/examples/street.jpg` comes from COCO128 train2017 image000000000257;
`make_example` makes a12s affine pan. This is not a real ground-robot recording
or independent test data. Source/model/example hashes are in `provenance.json`.

## Python API

```python
from eye import Eye, Schedule

eye = Eye(schedule=Schedule(low=640, high=960, high_interval=1.0))
eye.warmup(first_frame)  # before starting the camera/render loop

# For each current camera frame, use the same monotonic clock domain:
eye.submit(frame, capture_stamp)
view = eye.view(frame, display_stamp)
measurements = view['observations']
render_boxes = view['display_tracks']

# At shutdown:
eye.close()
```

`Eye` is a context manager too. `view` is nonblocking and may initially return no
measurements while inference runs. It returns two distinct channels:

- `observations`: actual newly received Nx6 detections `[x0,y0,x1,y1,score,class_id]`,
  source timestamp/image shape, size/kind and measurement age. Coordinates refer
  to the source image, not the current display image. `estimated=False` means
  actually measured, not necessarily current enough for execution; consumers
  must enforce their own freshness and pose/depth association.
- `display_tracks`: optical-flow estimates at display time, IDs, last observation
  age and expiry. These are for drawing, never fresh obstacle/skill observations.

Labels are in `eye.detector.names`. Box area is only a screen-size proxy, not
metric distance. The module has no depth, camera pose, colour grounding or 3D
object location. It does not yet connect `find_object` to the Rust dispatcher:
the current SLM specifies colour and some object labels differ from COCO. A
validated label/colour/freshness adapter is required; silently ignoring colour
would execute a different request. Rust perception APIs are unchanged here.

## Verified import

- Twelve Eye tests pass, including real local model calls, frame/size validation,
  bounded scheduling, rare-result retention, flow/expiry, API channel separation
  and shutdown. Run `python -m unittest eye.test_near_first eye.test_runtime`.
- The bundled model checksum matches the original exactly. One-time migration
  parity checks on128 smoke images ×2 sizes match detection counts and outputs
  within1e-3; maximum observed coordinate difference0.0001221px. The origin was
  accessed only for this comparison, not by Eye runtime or its normal tests.
- Self-contained `python -m eye` replay:360 frames,360 runtime network calls plus
  two startup warmup calls, approximately29.995 display FPS and11 high refreshes
  on the PC CPU. Evidence: `runs/import_v1/demo.json`, `parity128.json`, and video.

The preceding static speed/recall comparison remains **historical sibling-project
evidence**, not newly measured Eye accuracy: band49.73ms vs single64019.21ms,
large-proxy recall64.09%→60.91% on COCO training images. This migration does not
fix that tradeoff or establish near/far accuracy. Camera/noise/occlusion, NUC/Pi,
quantized backends and integration with Rust perception remain pending.

## Shared CPU update (2026-12-11)

The CLI now defaults to the previously selected mixed INT8 ONNX model and one
CPU thread, based on actual Pi concurrent Ear/Eye measurements. The direct
`Eye()` / `YoloDetector()` API and export source still default to Torch for
compatibility; pass `weights='eye/models/yolo26n_int8.onnx', threads=1` for the
same shared CPU configuration. For CUDA, explicitly select `--weights eye/models/yolo26n.pt --device cuda`. ONNX sessions disable idle spinning.

A quantized SSDLite MobileNetV3 detector was tested and rejected: it was larger,
slower and had lower development recall than existing YOLO INT8. Details,
latencies, quality limits and evidence: [SHARED_CPU_REPORT.md](SHARED_CPU_REPORT.md).
These source updates have not replaced the production Pi deployment.
