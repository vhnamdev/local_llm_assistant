# Resident Ear → parser → SLM with coordinated headless CV — 2026-12-12

The integrated runtime is **installed and freshly exercised on the actual
Pi5 Model B Rev1.1 /16GB**. The desktop client now offers `--robot`, selecting
`~/nimo/audio`, the persistent streaming Ear assets and one supervised CV worker.
This completes the previously missing runtime coordination step. Live microphone
validation was explicitly deferred by the owner; all audio here is recorded WAV.
There were no physical motor commands or changes to vendor driver/services.

## Behavior

At session startup, load the streaming Zipformer, run one disposable2s silent
ASR warmup, and load the frozen SLM/Decision **before ready**. The silent stream
is discarded, never parsed or reused for speech. Keep both models in RAM until
the SSH session closes. SLM does no predictions while waiting or while Ear
transcribes. For each voice request: Ear → early final transcript → conservative
command parser → already loaded SLM → existing guarded Rust plan. Early text
never authorizes movement. The original typed confirmation and physical limits
remain unchanged; all tests use `motor_backend=None`.

One shared coordinator supervises the headless CV process, using the same
3,295,259-byte mixed INT8 detector and640/960 input sizes. Capture submits the
latest image in its own thread; actual results drain without waiting for another
camera image or doing optical-flow display work. `Eye.view()` remains available
as the separate display API. This headless path is not a simultaneous visual
viewer; do not also launch a second Eye model. Native classes, boxes and source
receipt timestamps are retained. No image/video recordings are saved.

CV640 continues throughout voice work. New960 passes wait while the voice job
is active and until one full second idle; already running high passes can finish.
The idle window prevents short SSH gaps triggering expensive high passes between
back-to-back commands. Gating clears even for invalid audio. Source/worker faults
are reported; closing the session stops its own CV worker and temporary ROS
reader. No boot/autostart service is installed. Reports retain at most4096 actual
observations with a truncation count rather than unbounded image/history memory.

## Fresh installed-runtime results

Two passes over the fixed46 cases (40 clean reading recordings plus six owner
command/negation/conditional/correction/history cuts), **92 requests**. The WAVs
are available before timing; microphone recording/endpoint detection is excluded.
Unlike the earlier benchmark, timings include actual SSH/client reply delivery.
All92 transcripts match the previously frozen standalone hypotheses. This is
load stability, not a new WER/CER or owner/general-conversation accuracy score.
The two complete owner metric actions are preserved and four ambiguous/unsafe
owner examples refuse. Same neural weights, no extra CV quantization or training.

| Measurement | Installed final source |
| --- | ---: |
| Initial process/model/camera readiness | 14.71s once/session |
| Visible final transcript median / p95 / max | 1.51s / 2.51s / 2.73s |
| Transcript events over3s | 0/92 |
| Full guarded reply median / p95 / max | 2.08s / 3.37s / 3.68s |
| Full replies over3s | 15/92 |
| CV detector throughput | 3.94Hz |
| CV observation receipt-age p95 | 465ms |
| Observations over250ms | 764/875 |
| Resident Ear/SLM idle CPU | 0.00s CPU / 2.00s wall |
| Ear/SLM parent PSS while idle | 461.7MiB |
| Parent+CV+resource-tracker PSS after timed requests | 900.1MiB |
| Host available RAM / swap at that snapshot | 12.48GiB / 0MiB |

Memory is one end-of-requests snapshot, **not a measured peak**. The earlier
[three-module stress report](../triple_load_20261212/REPORT.md) contains sampled
CPU/peak PSS evidence and renderer-specific comparisons. Scene/vendor scheduling
is uncontrolled, and this new headless measurement path omits optical flow;
do not attribute every timing difference to a single scheduling change.

**Physical freshness still fails250ms**. Low640 age p95 is
451ms, inference itself p95
281ms. High960 age p95 is
581ms. Original receipt times/TTLs are preserved,
with no timestamp renewal or limit relaxation. Better throughput does not prove
fresh sensing or autonomous-motion acceptance. Deferred high passes can delay
far/small-object refresh. Full SLM replies are not guaranteed within3s.

## Initial failures and corrective evidence

The first staged integration passes92 requests; adding a one-second idle window
reduces returned high passes36→12 in the subsequent92-request staged profile.
Both staged profiles have all transcripts under3s. Their source/metrics are
retained separately; they are not substituted for the installed final run.

The first installed process without native ASR warmup has five transcript
outliers over3s, including **24.84s** maximum
(first request6.36s). These failures remain in `installed.json` and its logs.
The final revision warms native inference before readiness, and installation
writeback is flushed before measurement. It has first-request text
1.14s. This is paired operational evidence,
not an isolated proof separating native initialization from storage/writeback.
A file-cache discard advice was requested only for the owned installed ASR/SDK
files before the final start; it is advisory, not a cold-boot guarantee. No global
cache flush or robot reboot was performed.

Initial PC test environment lacked OpenCV and initial target test staging lacked
optional Moonshine source. Logs are preserved. Final **58 relevant PC checks**
and **39 installed-Pi checks** pass using existing environments. They cover
resident initialization order, isolated/idempotent ASR warmup, parser and motion
guards, early-event protocol, old clients, CV failure/cleanup, defer/resume,
original timestamps and measurements drained without a new display frame.
The actual desktop `--robot --wav --save-response` command also passes against
the installed launcher, using the existing owner clip and no microphone/speaker.

## Installation and rollback

Source/client/docs are installed in `/home/pi/nimo/current`; launcher is
`/home/pi/nimo/audio`. Persistent SDK is `/home/pi/nimo/deps/sherpa_onnx`,
model files `/home/pi/nimo/models/zipformer_online_int8` (190,180,941 bytes).
No temporary model/SDK path is required by the launcher. SDK/model asset hashes,
original frozen SLM/checkpoint plan, Rust adapter and detector are checked after
installation. Generic `~/nimo/run` and frozen weights remain unchanged.

Backups/manifests are in `~/nimo/backups/resident_audio_20261212` and
`~/nimo/backups/resident_audio_warmup_20261212`. `rollback.py` documents the
source restoration order and refuses unexpected source edits or active audio
sessions; rollback was not executed. It retains models/SDK and reports.
Remaining SD space is only **134MiB**; no unrelated files
were deleted. Firmware reports `throttled=0x0`; no owned audio/reader
processes remain after checks.

Use the updated client, keep the session open, and press Enter to record:

```powershell
py .\laptop_audio.py --host pi@raspberrypi.local --robot
```

See [Windows instructions](../../WINDOWS_AUDIO.md). Remaining acceptance work:
user microphone/transport/endpoint timing, physical camera freshness and physical
motion validation. This report does not mark those as complete.
