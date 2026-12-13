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

See the [runtime report](ear/runs/runtime_integration_20261212/REPORT.md) and
[fetch report](navigation/runs/fetch_v1/REPORT.md).

## Getting started

### Clone and prepare assets

```bash
git clone https://github.com/vhnamdev/local_llm_assistant.git
cd local_llm_assistant
```

The repository contains source code, tests, source configuration, and
documentation. **Datasets, checkpoints, downloaded models, build outputs,
native SDKs, and most experiment artifacts are excluded from Git.** Cloning
alone is insufficient to run commands that require model assets.

Prepare or train the weights for each module, together with the manifests or
bundles required by its pipeline. Some experiment configurations contain local
paths; verify paths and checkpoint identities when moving to another machine.
Build native components for the target architecture rather than copying x86
binaries to an ARM64 Pi.

Follow the component guides; this repository is not a universal robot installer:

- [Pi deployment](deployment/README.md)
- [Streaming Ear models and SDK](ear/ZIPFORMER.md)
- [Whisper.cpp](ear/README.md)
- [Eye and detector](eye/README.md)
- [Brain/inference](brain/inference/README.md)
- [Navigation](navigation/README.md)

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
See the [Windows/audio guide](ear/WINDOWS_AUDIO.md) for setup and protocol details.

### Test the planner, FK/IK, and mission logic on a PC

Example Linux environment for the basic tests, which do not require checkpoints:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python -m pip install -r navigation/requirements-simulation.txt
python -m unittest navigation.test_fetch -q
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
Choose a new report path for each run. See the
[fetch/arm development guide](navigation/FETCH_DEVELOPMENT.md).

## Repository structure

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

Read [GOAL.md](GOAL.md) for objectives and constraints.
[PROJECT_STATUS.md](PROJECT_STATUS.md) records evidence, progress, and open work.
Historical sections in the documentation do not supersede the latest status.
