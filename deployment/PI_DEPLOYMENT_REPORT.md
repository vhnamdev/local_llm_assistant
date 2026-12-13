# Raspberry Pi deployment — 2026-12-07

Completed transfer and native builds on `pi@raspberrypi.local`, observed LAN
address192.168.0.73. Pi5 Model B Rev1.1, ARM64,16GB RAM, Debian12 Bookworm,
Python3.11.2. Runtime root: `/home/pi/nimo/current`, pointing to
`releases/20261207-v1`; launcher: `/home/pi/nimo/run`.

Transferred225 source/asset files, approximately101MiB before native dependencies,
plus pinned whisper.cpp source and small existing test fixtures. This includes
the frozen SLM4,881,920 + Decision77,736 parameters, tokenizer and loader identity
files; accepted PF/OA/Coordinator and MPC; Rust Skills/Tools; whisper tiny;
12 original WAVs; YOLO26n and near-first Eye; MuJoCo source/scenes. Historical
training data, alternate checkpoints and videos stay on PC. Model weights were
not retrained, quantized or substituted. Only copied manifest paths were rebased.

## Direct checks on the Pi

Evidence is mirrored in `deployment/runs/pi_v1/`; original logs remain under
`/home/pi/nimo/runs/` and build logs under `/home/pi/nimo/`.

| Check | Observed result |
| --- | --- |
| Transfer identities |224 files checked, excluding PC build manifest replaced by ARM build evidence |
| SLM + Decision | Correct move100cm and left90deg outputs; approximately288–290ms in check02 |
| Rust Skills/Tools | Native ARM dispatcher returns forward1m; approximately1.3ms |
| PF/OA/Coordinator + MPC |1m numerical task completes in59 ticks with fresh synthetic state; control mean23.25ms, max50.61ms |
| Combined SLM → Rust → RL/MPC | **Rejected**: feedback expired during language inference; no motion occurred |
| Eye CPU FP32 |640 mean750ms,960 mean1177ms; three repeats each after warmup on bundled training-image fixture |
| Ear CPU whisper.cpp | Correct11s JFK WAV transcription;2.46s in check02,3.63s in check01 |
| Mouth |12 WAV identities and ALSA null-device decode pass; physical speaker not tested |
| Python regression suite |103 run:102 pass,1 skip in14.32s |
| Native Rust tests |2 Tools +6 Skills pass |

The skipped test compares reward equations to original USV source, which was
not copied to the Pi. The Python suite includes actual YOLO weights and native
MuJoCo physics/arm proxy checks, plus deterministic integration/cancellation
tests. It does not establish real-robot success or independent command accuracy.
Both smoke runs retain the combined-path failure and exit1. A passing SLM action
or numerical controller check is not a passing combined command pipeline.

An additional thread-count probe with the same frozen model showed1-thread
latency247–285ms,2-thread331–366ms,4-thread227–786ms on three repeats each.
Changing thread count alone did not reliably satisfy250ms. No checkpoint or
deadline was changed. A future integration fix needs current feedback after
language planning, while preserving stop/preemption and per-control-tick freshness.

## Target environment and limits

Python overlays are in an isolated venv that inherits existing ARM PyTorch2.1.2
and torchvision0.16.2. Added Ultralytics8.4.118, OpenCV4.11.0.86,
MuJoCo3.17.0 and Matplotlib3.10.9; existing vendor Python packages were not
uninstalled. Rust1.85.1 uses isolated Cargo/Rustup directories. Native whisper
uses the pinned PC source revision and unchanged tiny model; its new ARM
manifest records architecture and binary hash. No sudo install was required.

Inherited packages cause a Matplotlib Axes3D namespace warning and pip reports
the pre-existing Mediapipe opencv-contrib dependency as unsatisfied in this venv.
The tested Eye,2D replay and MuJoCo physics paths passed. MediaPipe and Matplotlib
3D plotting were not tested or changed to resolve that separate dependency.
The launcher isolates future Ultralytics/Matplotlib configuration under `nimo/`.

Existing vendor ROS processes remained running during measurements, so timings
are small, loaded-device smoke samples, not controlled latency percentiles.
Eye results are inference latency, not display FPS or distance-based accuracy.
No camera stream, microphone recording, audible speaker, sensor integration,
motor driver or real navigation was validated. ALSA reported HDMI playback only
and no capture hardware. Raw camera devices require separate identification.
No automatic service, ROS publisher or motor command was started.

The SD card had3.2GB free before deployment and approximately1.8GB after it;
existing user files/caches were not deleted. Module deployment is complete;
smooth real-time Eye and the combined language/control path still need work.
