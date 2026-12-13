# NIMO on Raspberry Pi

Windows laptop audio: see `ear/WINDOWS_AUDIO.md`. Run the standalone
`ear/laptop_audio.py` client on Windows to record locally, send WAV over SSH to
Pi Ear/SLM/Rust, and play Pi emotion WAVs on the laptop. Pi audio hardware is
not required. This terminal plans motion only; it does not connect motors.

Resident audio/CV integration (2026-12-12): the reviewed source is installed
with a rollback manifest under `~/nimo/backups/resident_audio_20261212`.
`~/nimo/audio` selects persistent streaming Zipformer assets from
`~/nimo/models/zipformer_online_int8` and isolated SDK from
`~/nimo/deps/sherpa_onnx`; nothing depends on temporary `/dev/shm` staging.
Generic `~/nimo/run`, frozen checkpoints and vendor services stay intact.
The updated desktop client command is:

```bash
python ear/laptop_audio.py --host pi@raspberrypi.local --robot
```

This starts a resident Ear/SLM session plus its one headless CV worker and
read-only MentorPi camera bridge. SLM loads before ready and waits without
inference until Ear→parser has a command. CV640 continues;960 resumes only
after one second idle. Session close shuts down its own workers; it does not
install boot services or connect motors. Keep the session open to avoid repeat
startup. The original standalone Eye viewer is a separate alternative, not an
additional process to start with `--robot`. Reports preserve source age; stale
camera results still fail the unchanged250ms physical gate.
[Fresh runtime evidence](../ear/runs/runtime_integration_20261212/REPORT.md).
[Windows guide](../ear/WINDOWS_AUDIO.md).

Target: `pi@raspberrypi.local` (observed LAN IP `192.168.0.73`), Pi5 16GB,
ARM64 Debian12, Python3.11. No passwords are stored in this project.

The runtime release is `/home/pi/nimo/releases/20261207-v1`.
It contains completed Python/Rust source, documentation, the frozen SLM and
Decision checkpoints/tokenizer/validation identities, frozen PF/OA/Coordinator
checkpoints with MPC, whisper tiny, original WAVs and unchanged YOLO26n weights.
Historical training checkpoints/datasets and PC report videos remain on the PC.
The release has no motor transport and does not start automatically.

`deployment_manifest.json` records transferred file SHA256 values. Only paths
inside the two copied language/navigation manifests were rebased to the Pi;
model weights and configuration values were preserved. Native whisper setup
replaces `ear/build_manifest.json` with ARM build evidence. Rust and whisper
are built on the target, not copied from x86 binaries.

Python uses `/home/pi/nimo/.venv` with system/user packages visible so the
existing ARM PyTorch2.1.2/torchvision0.16.2 can be reused without changing the
robot's existing installation. The venv overlays Ultralytics8.4.118 and
OpenCV4.11.0.86. It consequently depends on those inherited packages remaining
available. Rust1.85.1 is isolated under `nimo/.cargo` and `nimo/.rustup`.

From an SSH shell, use the launcher:

```bash
~/nimo/run -m inference.run_navigation --hybrid --text 'Go forward 100 cm.' \
  --report-dir /home/pi/nimo/runs/text_01
~/nimo/run -m ear.whisper_cpp --wav ear/vendor/whisper.cpp/samples/jfk.wav
~/nimo/run -m mouth.player happy
~/nimo/run -m eye --source 0 --report /home/pi/nimo/runs/camera_01.json
~/nimo/run deployment/verify_pi.py --report /home/pi/nimo/runs/check_02.json
```

Eye quantization update: `~/nimo/eye` explicitly selects mixed INT8.
The actual Pi camera is a ROS2 ascamera topic inside `MentorPi`, not source0.
Follow `eye/LIVE_CAMERA_REPORT.md` to start its local bridge, then run
`~/nimo/eye --source ros:/home/pi/docker/tmp/nimo_eye_live.sock --duration 30 --headless --report /home/pi/nimo/runs/int8_camera_01.json`.
Generic `~/nimo/run -m eye` still uses Torch;
`--weights eye/models/yolo26n_fp32.onnx` selects the ONNX FP32 alternative.
See `eye/QUANTIZATION_REPORT.md` for the measured speed/recall tradeoff and
synthetic replay. Real RGB capture has now been tested:7.32 display FPS,
4.16 inference Hz, intermittent boxes. Driver/source rate and display timing
still need work; other sensor/control hardware remains unverified.

Use new report paths on each run. The navigation command is a numerical
simulation and never drives motors. Eye camera input requires an actual capture
device; the built-in example is only a smoke fixture. The WAV example is
non-command speech and should not be used as a robot instruction. Mouth needs a
configured speaker; Ear microphone capture needs an ALSA recording device.
An ALSA null-device check proves file decoding only, not audible playback.

The original250ms sensor freshness check remains enforced. First inference,
CPU contention, or a slow frame can cause rejection. This deployment does not
establish99% accuracy, live-camera smoothness or real-robot control readiness.
The first Pi checks reproduce `Perception expired during language inference` in
the combined text-to-motion path. Consequently `verify_pi.py` currently exits1
and saves that failure alongside the passing module checks; it is not an all-green
system acceptance test. The numerical RL/MPC path passes with fresh synthetic
feedback. Do not increase sensor TTL merely to hide the integration failure.
Perception colour/depth grounding, physical motor transport and arm manipulation
remain unconnected, as in the PC checkpoint; deployment does not add them.
The Pi already runs its vendor ROS processes; this deployment does not modify,
stop or publish commands into them.

Measured results and remaining checks are recorded in `PI_DEPLOYMENT_REPORT.md`.
