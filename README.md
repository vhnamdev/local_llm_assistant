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

## Paper experiment pilot — December 14, 2026

Three experiment groups used frozen production code and checkpoints, without
training, parser changes, or checkpoint selection from the evaluation results.
The aggregate counts, intervals, per-session measurements, and model identities
are in [results/latest.json](results/latest.json), under `paper_experiments`.

| Experiment | Scope | Result |
| --- | --- | --- |
| Language | 25 user-supplied commands; 20 eligible after corpus/schema audit | SLM 18/20; SLM + Decision 18/20; deployed guards 13/20 |
| Navigation | 1,000 matched simulated scenes per configuration | RL 78.3%; MPC 96.2%; RL + MPC 96.3% success |
| Resources | Actual Pi 5, live camera, synthetic RL/MPC load; 4 profiles × 3 sessions | Early-text profile: server transcript p95 1.50s; full reply p95 2.08s |

**Language:** the original labels and all failures were retained. Commands 11
and 12 overlap existing local corpora; 03, 04, and 13 require unsupported lateral
movement, 40cm, or the bottle class. Eligible strict accuracy has wide command
bootstrap intervals: SLM and SLM + Decision 75–100%, deployed guards 45–85%.
Including all supplied commands, capability-adjusted scores are 40/50 for each
neural arm across paired arm states and 15/25 for deployed guards with the arm
unavailable. Paired states are not independent commands. The existing parser
component scores 2/20 on eligible arm-unavailable commands; it is a component
ablation, not a complete engineered rule baseline.

Decision changed none of the 40 eligible paired-state predictions. Raw neural
outputs incorrectly move backward for both unsupported lateral commands;
deployed guards reject them. Guards also reject valid paraphrases, reducing
strict accuracy. The white bottle is incorrectly interpreted as a white ball.
The supplied commands now constitute a consumed evaluation set; future parser
development needs a fresh holdout for an unbiased follow-up score.

**Navigation:** each configuration receives 400 single-static, 400 three-static,
and 200 crossing-obstacle scenes with the same two mandatory waypoints. RL has
202 collisions and 15 timeouts; MPC has 0 and 38; RL + MPC has 0 and 37.
RL + MPC improves success over MPC by only 0.1 percentage point, with paired
bootstrap 95% interval −0.4 to +0.6. This does **not establish an RL benefit over
MPC**. These simulations use exact state and metric obstacle geometry.

**Resources:** 16 prerecorded clips of 2.4–5.825s were reused across 12 sessions,
giving 192 requests. The numerical controller uses synthetic feedback and no
motor interface. With preload, gated CV, and early text, delivered detections
range from 4.31 to 4.39 results/s; peak sampled summed PSS for Ear/SLM, CV, and
control is 1,121MiB, with zero swap. All transcripts match standalone outputs;
this measures stability, not ASR accuracy. The 723 timed controller ticks in
that profile stay below 100ms compute time, excluding sensor and motor IO.
Camera result age p95 remains 380–403ms, exceeding the 250ms target.

Timing starts with a WAV already resident on the Pi and ends at server text
release or full reply; microphone capture, endpoint detection, upload, and SSH
delivery are excluded. Startup and cold-first requests are reported separately.
Three sessions per profile provide limited evidence; these short clips do not
establish long-conversation latency or accuracy. This workload differs from the
December 12 measurements above. Physical concurrent driving, sensor freshness,
and real grasp/delivery remain unverified.

Raw predictions, scene lists, experiment runners, plots, logs, and detailed
reports remain local and ignored. The public aggregate alone is insufficient
to reproduce the experiments; a paper would need a separate artifact package.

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
