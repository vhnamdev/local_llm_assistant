# NIMO — Local Robot Assistant

NIMO is a local robot assistant combining a custom small language model,
speech recognition, computer vision, navigation, and Rust tools. The project
aims to process commands on constrained hardware while keeping each module
independently testable and measurable.

**Status:** Ear + SLM + CV have been deployed and benchmarked on a Raspberry Pi 5
with 16GB RAM. The find → approach → grasp → return workflow is a simulation
prototype; autonomous retrieval of a physical object has not been demonstrated.

## Architecture

```mermaid
flowchart LR
    A[Laptop microphone] --> B[SSH / PCM16 WAV]
    B --> C[Ear: streaming ASR]
    C --> D[Command compaction and validation]
    D --> E[Preloaded SLM + Decision]
    E --> F[Rust Skills / Tools]
    F --> G[Plan results and nonverbal emotion sounds]
    H[Pi ROS camera] --> I[CV: detector and bounding boxes]
    J[Runtime coordinator] -. schedules compute .-> C
    J -. schedules compute .-> I
```

- **Ear:** streaming Zipformer INT8 for English, with Whisper.cpp available as
  a separate backend. The transcript is delivered before SLM planning finishes.
- **Brain:** a custom SLM and Decision Model with a current combined budget of
  **4,959,656 parameters**. ASR, CV, and RL models are accounted for separately.
- **Eye:** a mixed-INT8 YOLO detector retaining object classes and bounding boxes.
- **Navigation:** waypoints → PF/OA/Coordinator → MPC → motor command limits.
  The new A* planner generates detours through a known metric map.
- **Arm/fetch:** forward kinematics, position-only inverse kinematics, joint
  trajectory candidates, and mission states tested with a provisional model
  containing five positioning joints and a gripper.
- **Mouth:** nonverbal emotion sounds, without text-to-speech.

The SLM loads **before the runtime announces readiness** and stays in RAM for
that session. It waits while Ear transcribes, then runs once the parser accepts
the command. CV continues at 640px; new 960px passes wait until voice processing
has been idle for one second. By default, the client only plans motion and does
not connect to a motor backend.

## Status and measurements

Results from **December 12, 2026**, on a Pi 5 with 16GB RAM, using 92 requests
with prerecorded WAV files over SSH. Microphone recording time is excluded.

| Metric | Result |
| --- | ---: |
| Transcript latency — median / p95 / maximum | 1.51s / 2.51s / 2.73s |
| Full response including SLM — p95 / maximum | 3.37s / 3.68s |
| CV inference throughput | 3.94 inferences/s |
| Combined process PSS in one end-of-run snapshot | approximately 900MiB |
| Swap in that snapshot | 0 |
| Session startup, including models and camera | approximately 15s, once per session |

All 92 transcripts matched their standalone outputs. This demonstrates
stability under the tested load, **not 100% recognition accuracy** or superiority
over Whisper Small across general conversation. The PSS figure is a snapshot,
not a measured memory peak.

Current limitations:

- Camera observation age is approximately **465ms at p95**, exceeding the
  project's 250ms freshness limit.
- Concurrent Ear + SLM + CV + RL/MPC operation while driving has not been measured.
- The fetch prototype uses an oracle object pose from the simulated scene.
  Grasp/place acknowledgements are mocked only when explicitly enabled; the
  default demo waits for a verified arm backend.
- The physical arm's DOF, dimensions, and limits remain unconfirmed. This
  development has not executed servo commands, verified physical grasps, or
  trained an arm RL policy.

The latest measured runtime and simulation summaries are published in
[results/latest.json](results/latest.json). Historical reports and local test
files are excluded from Git.

## Getting started

### Clone and prepare assets

```bash
git clone https://github.com/vhnamdev/local_llm_assistant.git
cd local_llm_assistant
```

The repository contains source code, configuration, this README, and a latest
results summary. **Datasets, checkpoints, downloaded models, build outputs,
native SDKs, and most experiment artifacts are excluded from Git.** Cloning
alone is insufficient to run commands that require model assets.

Prepare or train the weights for each module, together with the manifests or
bundles required by its pipeline. Some experiment configurations contain local
paths; verify paths and checkpoint identities when moving to another machine.
Build native components for the target architecture rather than copying x86
binaries to an ARM64 Pi.

The source entry points are:

| Component | Entry point |
| --- | --- |
| Coordinated Pi launcher | [deployment/run_audio_pi.sh](deployment/run_audio_pi.sh) |
| Streaming Ear | [ear/zipformer.py](ear/zipformer.py) |
| SSH audio runtime | [ear/ssh_audio.py](ear/ssh_audio.py) |
| Desktop audio client | [ear/laptop_audio.py](ear/laptop_audio.py) |
| Whisper.cpp setup | [ear/setup_whisper_cpp.py](ear/setup_whisper_cpp.py) |
| Eye | [eye/demo.py](eye/demo.py) |
| Fetch simulation | [navigation/fetch_demo.py](navigation/fetch_demo.py) |

The current language loader also validates the frozen selection plan at
`brain/evaluation_reports/nimo_v5_step4/plan.json` and the selected dataset's
`brain/data/nimo_v3/nimo_v41_byte/{metadata.json,val.jsonl}`. Restore these with
the matching checkpoints. They are local assets, not generated automatically
by the launcher.

For the existing Pi layout, install the launcher as `~/nimo/audio`, keep source
under `~/nimo/current`, and place the Sherpa ONNX SDK under
`~/nimo/deps/sherpa_onnx`. The model directory is
`~/nimo/models/zipformer_online_int8`; required filenames are defined by
`MODEL_FILES` in `ear/zipformer.py`. The tested SDK version is 2.0.4. The runtime
requires the configured MentorPi ROS camera container. This is a hardware-specific
layout, not a universal robot installer.

### Use audio with an already configured Pi

The laptop needs Python and OpenSSH. The Pi must already have the `~/nimo/audio`
launcher, models, SDK, and MentorPi ROS camera configured. From PowerShell in
the repository root:

```powershell
py -m pip install numpy sounddevice
py ear/laptop_audio.py --host pi@raspberrypi.local --robot
```

Keep the session open and press Enter to record. Models remain loaded between
requests. The robot backend currently supports English. To use an existing file
instead of the microphone:

```powershell
py ear/laptop_audio.py --host pi@raspberrypi.local --robot --wav command.wav --save-response response01.wav
```

Input must be PCM16 mono 16kHz WAV, at most 500KB. Choose a new output filename.
The client uses an SSH connection to the installed Pi launcher; no cloud ASR
service is required.

### Check the planner and FK/IK on a PC

Example Linux environment for a basic check without checkpoints. Local test
suites are intentionally excluded from the published repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python -m pip install -r navigation/requirements-simulation.txt
python - <<'PY'
import numpy as np
from navigation.arm import ArmKinematics
from navigation.route_planner import RoutePlanner

planner = RoutePlanner([-1, -1, 2, 1], radius=.2, margin=.08)
route = planner.plan([0, 0], [1, 0], [[.5, 0, .12, 0, 0]])
assert len(route) > 1 and route[-1] == [1., 0.]
arm = ArmKinematics.concept()
target = np.array([.2, .03, .245])
assert np.linalg.norm(arm.forward(arm.inverse(target)) - target) <= .001
print("Planner and position-only IK check passed.")
PY
```

The following demo additionally requires a configured Torch environment,
prepared navigation checkpoints/bundle, and a Rust toolchain supporting
edition 2024:

```bash
cargo build --manifest-path skills/Cargo.toml --bin nimo_skill_bridge
PYTHONPATH=brain python -m navigation.fetch_demo --report /tmp/fetch_guarded01.json
```

By default, the demo reaches the approach position and waits for an arm backend.
Use `--mock-manipulation` only to exercise the simulated return lifecycle; it
does not simulate grasp contact or demonstrate successful physical grasping.
Choose a new report path for each run.

## Repository structure

The maintained language training entry points are
`brain/training/train_nimo_v43.py` and
`brain/training/train_nimo_v4_pretrain.py`, with Decision training in
`brain/decision/train_nimo_v5.py`. Earlier trainer/evaluator variants and completed
navigation experiment campaigns have been removed from the source tree.

Some shared data generators retain older version names because the current
schema and dataset preparation still depend on them. They are dependencies,
not alternative runtime versions. The current ASR runtime uses Zipformer, with
Whisper.cpp and Moonshine compatibility backends; the superseded scratch CTC
implementation is no longer maintained here.

| Directory | Contents |
| --- | --- |
| `brain/` | Model, tokenizer, data preparation, training, Decision, and inference |
| `ear/` | ASR adapters, audio client, and SSH runtime |
| `eye/` | Detector, camera bridge, and CV runtime |
| `mouth/` | Nonverbal emotion sounds and player |
| `navigation/` | RL/MPC, route planner, simulation, and fetch/arm prototype |
| `skills/` | Rust Skills and dispatcher |
| `tools/` | Rust tools and primitives |
| `deployment/` | Pi launchers and deployment instructions |

Only this root README and the latest JSON results are published as project
documentation. Detailed project status, goals, historical reports, test suites,
datasets, and experiment output remain local and are ignored by Git.
