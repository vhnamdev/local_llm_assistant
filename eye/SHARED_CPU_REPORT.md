# Pi shared CPU investigation — 2026-12-11

**Latest actual-camera Ear+SLM+CV comparison (2026-12-12):** RAM fits;
continuous three-stage compute gives CV2.04Hz/ASR p953.52s. Ear→early
transcript→SLM plus continuous640/deferred960 gives CV3.90Hz/text p952.44s,
full reply p953.30s, average host CPU82%. Same mixedINT8 weights. Camera
observation age p95~580ms fails250ms gate. This includes real camera and
frozen SLM; the fixture rates below are historical and not comparable as
camera throughput. [Full report](../ear/runs/triple_load_20261212/REPORT.md).

**Previous streaming correction (2026-12-12):** beam4/1s EOF with the same INT8
weights, ASR1+Eye1:112.005s chapter in23.98s, Eye5.13Hz/p95221ms on640
fixtures. Fresh40 clean recordings compare streaming WER1.12%/CER0.47% versus
native Small Q52.24%/0.83%; general conversation and physical camera acceptance
remain unverified. The incremental improvement over old streaming is only one
word/character on that set. [Current report](../ear/runs/streaming_accuracy_20261212/REPORT.md).

**2026-12-12 follow-up:** the optional streaming Zipformer INT8 backend with
ASR1+Eye1 processes112.005s chapter audio in23.50s while Eye runs5.20Hz with
inference p95217ms on640 fixtures. It is slightly less accurate than Small over
24 reading utterances. No camera/render/960/SLM or physical acceptance is implied.
[Complete streaming report](../ear/runs/zipformer_streaming_20261212/REPORT.md).
Earlier Whisper timings below used `GGML_NATIVE=OFF`; the isolated native build
and large-model context correction are documented in
[the Whisper follow-up](../ear/runs/whisper_native_20261212/REPORT.md).

Read-only fixture tests ran on the connected Raspberry Pi **5 Model B Rev 1.1**,
ARM64, ~16GB RAM. The owner referred to Pi 4; `/proc/device-tree/model` on the
actual SSH target identifies Pi 5. These numbers do not describe a different Pi 4.
Vendor ROS/RF2O remained running; no motor service or physical command was started.

## Detector decision

The owner's requirement is object detection **with bounding boxes**. A bare
MobileNetV3-Small classifier does not fulfil that interface. The pretrained
[torchvision SSDLite320 MobileNetV3-Large detector](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html)
was exported as a fixed-320 candidate and Conv-QDQ INT8 calibrated on the existing
64-image calibration split. The existing 64-image development split was scored
separately, with unchanged confidence .25 / class-aware IoU .5 matching.

Measured at two CPU threads:

| Runtime model | File MB (decimal) | p50 ms | p95 ms | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing YOLO26n mixed INT8, 640 | 3.30 | 112.3 | 133.1 | 43.48% | 82.97% |
| SSDLite320 MobileNetV3-Large FP32 | 14.19 | 159.7 | 304.3 | 25.17% | 60.77% |
| SSDLite320 MobileNetV3-Large Conv INT8 | 4.52 | 154.7 | 280.4 | 21.97% | 53.93% |

**Retain YOLO mixed INT8.** The tested MobileNet detector is larger, slower and
less accurate under this input/decoding contract; its all-Conv quantization also
loses ~3.2pp recall versus its own FP32 baseline. This does not rank every
MobileNet or detector. Different native input sizes are part of these deployable
candidates. COCO128 is training-image development smoke, not an independent
robot-camera or small/far-object test.

YOLO one/two/four-thread p50: 147.1 / 112.3 / 109.4ms; p95: 168.1 / 133.1 /
143.0ms. More threads buy little standalone benefit and compete with Ear.

Raw evidence: `runs/shared_20261211/vision_summary.json`,
`vision_and_first_failure.log`; candidate artifacts/plan/export hashes under
`runs/ssdlite_20261211/`. Torch/ONNX candidate parity passes on five images at
operational confidence .25 (max coordinate/score absolute error <.000054).
Strict equality over all 300 low-confidence proposals failed on near-tied tail
candidates; this is not an all-proposal parity claim.

## Concurrent Whisper and vision

Three LibriSpeech clips (3.02–4.41s), same inputs/configured audio context for each
backend, with a separate process continuously detecting four fixture frames at
640. Raw hypotheses/latencies are retained. This is a small timing investigation,
not an accuracy estimate, microphone trial or full camera/display workload.

| Audio model | Eye / Ear threads | ORT spinning | ASR p95 s | Vision Hz | Vision p95 ms |
| --- | --- | --- | ---: | ---: | ---: |
| Whisper small.en | 4 / 4 | legacy default | 18.92 | 3.90 | 416.9 |
| Whisper small.en | 2 / 2 | off | 11.12 | 6.17 | 206.2 |
| Whisper small.en | 1 / 2 | off | 9.59 | 5.53 | 221.3 |
| Whisper base.en | 4 / 4 | legacy default | 10.24 | 4.33 | 337.7 |
| Whisper base.en | 2 / 2 | off | 3.93 | 6.26 | 222.6 |
| Whisper base.en | 1 / 2 | off | 3.43 | 5.53 | 206.6 |

Whisper small standalone p95 9.87s; base standalone 2.94s (four threads).
The faster settings do not change their transcripts on these three clips.
This intervention changes both thread allocation and spinning, so the results do
not isolate either as the sole cause. The legacy 4+4 contention is reproduced.
Whisper currently reloads the native model for each request; times include that
existing behavior and input validation, not microphone capture duration.

## Code and scope

- Eye ONNX sessions accept `threads=1..8`, disable idle spinning; Eye/CLI forward
  the budget. `python -m eye` now explicitly defaults to the already-selected
  mixed INT8 weights and one thread. Source Torch weights remain the API/export
  baseline; specify them explicitly for GPU use or FP32 reproduction.
- `ear.ssh_audio` / laptop client expose ASR `--threads`, default two. Both client
  and Pi server must be updated together before using the new CLI flag.
- Generic Eye API remains compatible. Observation timestamps, TTLs, source/display
  separation, no-return/freshness rules and motor behavior are unchanged.
- No production Pi files/services were replaced. Candidate code/models ran under
  `/tmp/nimo_shared_20261211`; source changes and reports are on the PC.
- The first combined benchmark rejected FLAC at the existing WAV validation
  boundary. This failed attempt is retained; audio was losslessly converted to
  PCM16 WAV and rerun. No invalid or truncated input was accepted.

Verification: Eye 20 tests pass, plus a real CLI INT8/one-thread replay; Ear tests
and the new general-English candidate are recorded in `ear/GENERAL_ASR_REPORT.md`.
The 960 high pass, real camera/optical-flow rendering, motion control and long
owner conversation/noise are not covered by the concurrency fixture benchmark.

## General-English candidate after native CPU fixes

Final quantized Moonshine Medium with two intra-op threads per native ORT
session and spinning disabled processes the 112.005s read-speech fixture in
76.51s alone, 117.13s with one-thread continuous 640 YOLO. Shared Eye achieves
4.17Hz, inference p95 290.5ms. The original Medium wheel took 127.97s shared
with Eye p95 428.7ms. This improves the measured workload but still misses
continuous joint realtime (RTF 1.046). A rebuilt single-thread alternative
gives Eye 5.08Hz/p95 233.6ms but ASR RTF 1.124. Raw comparisons are
`shared_medium_long.json`, `shared_medium_bounded.json`, and
`shared_medium_budget2.json` under the evidence directory.

The selected Medium model files total 269.31MB; this is not a low total-RAM
claim. General accuracy, optional audio integration, rejected settings and
remaining conversational/camera validation are in the
[Ear report](../ear/GENERAL_ASR_REPORT.md).
