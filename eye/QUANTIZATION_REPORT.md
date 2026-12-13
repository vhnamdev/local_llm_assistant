# Eye INT8 on Raspberry Pi5 — 2026-12-07

Implemented ONNX CPU inference and calibrated mixed INT8 for the unchanged
YOLO26n architecture. The selected candidate quantizes78 backbone/neck Conv
nodes, keeps24 detection-head Conv nodes FP32, and leaves non-Conv operators and
input/output FP32. No parameter pruning, SLM change or motor connection occurred.

Runtime: `onnxruntime==1.23.2`, CPUExecutionProvider,4 intra-op threads,1 inter-op
thread; Torch preprocessing4 threads, OpenCV1 thread. Export uses opset17 and
dynamic image sizes, preserving one model pass per selected frame. The exact
Torch bilinear input transform, coordinate restoration, confidence.25 and both
NMS stages are shared with the PyTorch baseline. The backend rejects invalid
input/output and has no silent fallback. Near-first scheduling and tracking TTL
were unchanged.

## Measured on the Pi

64 development smoke images, letterboxed onto1280×720, each evaluated at640 and
960. Methods are interleaved on the same images, after one warmup per size.
All measurements include preprocessing, inference and postprocessing. Pi5 16GB,
Debian12 ARM64, existing vendor ROS processes left running. This is not a
dedicated or thermally controlled benchmark; temperature observed around59°C,
throttling flags0x0 during the run.

| Backend |640 mean / P95 |960 mean / P95 |
| --- | --- | --- |
| PyTorch FP32 |794.9 /1122.4ms |1013.4 /1455.8ms |
| ONNX FP32 |159.3 /290.2ms |295.3 /498.8ms |
| ONNX mixed INT8 |133.6 /217.0ms |277.7 /461.6ms |

Mixed INT8 is5.95×/3.65× faster than the old PyTorch backend at640/960. Most of
this gain comes from ONNX Runtime: quantization adds1.19×/1.06× over ONNX FP32.
FP32 ONNX is retained as an alternative with no observed precision/recall change
in this smoke test. File sizes: FP32 ONNX9,756,817 bytes; mixed INT8 ONNX3,295,259
bytes. Original `.pt` remains unchanged, SHA256
`9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`.

## Quality and selection

Seed42 creates64 calibration and64 disjoint development images from COCO128,
with image/label hashes frozen in `models/quantization_plan.json`. Calibration
uses both resolutions and the exact runtime input transform. These are COCO
training images, already used for prior smoke research; development was used to
choose the candidate. They are not independent test data or a robot-camera set.

Metrics are greedy class-aware IoU≥.5 matches at confidence≥.25, not COCO mAP.
There are437 ground-truth objects:258 large-proxy and179 small-proxy. Size uses
box area.0025 of the image, not physical near/far distance.

| Metric |FP32 640 → INT8 640 |FP32 960 → INT8 960 |
| --- | --- | --- |
| Recall |45.08% →43.48% |48.51% →48.51% |
| Precision |82.43% →82.97% |82.17% →85.14% |
| Large-proxy recall |66.28% →64.34% |67.83% →66.67% |
| Small-proxy recall |14.53% →13.41% |20.67% →22.35% |

The gates recorded before export were recall drop≤2 percentage points, precision
drop≤3 points and Pi640 speedup≥1.5× versus Torch. The mixed candidate passes,
including all three reported recall groups. It still loses1.60 points overall
and1.94 points large-proxy recall at640; do not call its accuracy unchanged.
The first all-Conv INT8 candidate failed: large-proxy recall dropped6.20/7.75
points at640/960 on PC. Its artifact and results are preserved, not promoted.
PC and Pi final smoke recall results agree; Pi precision differs slightly from
PC at640. No99% real-world accuracy or success claim follows from these data.

## Temporal replay and tests

The deployed Pi launcher ran a360-frame synthetic pan with near-first640/960,
optical-flow display tracking, headless rendering and MP4 recording. It achieved
19.87 display FPS and3.70 inference Hz:67 runtime forwards +2 startup warmups,
292 pending input frames overwritten. A displayed/tracked frame is not a new
detection. This recording workload is heavier than the standalone-image test;
there is no30FPS detection claim. No real camera was opened.

PC:15 Eye tests pass, including real Torch weights, ONNX metadata/output
validation, source-coordinate restoration/NMS, one-forward behavior, matching
metrics, scheduler and shutdown. Pi:15 run,13 pass,2 export-fixture tests skip;
the runtime regression suite is recorded in
`eye/runs/quant_v1/eye_int8_tests.log`; ONNX fixture-generation tests require the
optional PC-only `onnx` package, whereas the real exported models were exercised
for all64 images at both resolutions on the Pi.

Evidence: `eye/runs/quant_v1/`: calibration plan/export hashes, rejected full-Conv
candidate, PC comparisons, `pi64_head.json`, temporal replay/video, source
snapshot and tests. `models/quantization.json` records the selected asset hashes,
quality tradeoff and Pi results. Backup of the previous Pi Eye is at
`/home/pi/nimo/backups/eye-before-int8-20261207`.

## Run

On Pi, `~/nimo/eye` selects the mixed INT8 asset explicitly:

```bash
~/nimo/eye --source 0 --report /home/pi/nimo/runs/eye_camera_01.json
```

For portable API use, pass the model explicitly:

```python
from eye import Eye
eye = Eye(weights='eye/models/yolo26n_int8.onnx')
```

The generic `python -m eye`/`Eye()` defaults remain the original Torch model.
For the faster FP32 alternative use
`~/nimo/run -m eye --weights eye/models/yolo26n_fp32.onnx ...`.
Actual capture hardware/source still needs configuration; source0 was not
validated. Motor, language/control timing and physical sensor integration are
outside this Eye-only change. Real-camera objects, lighting, camera motion and
combined CPU workloads need evaluation before treating this as a final model.

Method references: [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
and [Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx).
