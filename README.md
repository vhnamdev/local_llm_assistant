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
    J[ResourceAgent: task and CPU budget] -. admits compute .-> C
    J -. schedules compute .-> I
    J -. admits compute .-> E
    J -. admits compute .-> K[Navigation and arm compute]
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
has been idle for one second and the CPU budget permits it. By default, the client only plans motion and does
not connect to a motor backend.

## ResourceAgent scheduling

A small rule-based ResourceAgent admits work by task phase and measured CPU.
Models stay resident; inactive modules skip inference. It adds no language model.

| Task | Admitted compute |
| --- | --- |
| Listen / plan | Ear, then SLM/Decision; camera continues |
| Search / approach / return | Navigation and camera; voice remains available |
| Grasp / place | Arm compute; Ear, SLM and navigation paused after the base stops |

Sensor IO, emergency stop, motor leases and camera remain active. Grasp/place
admission requires fresh stationary feedback, confirmed stopped navigation and
finished in-flight inference. Hardware arm readiness remains false.
At 85% CPU, CV submissions are reduced to at most 2 Hz and 960px passes defer;
normal scheduling resumes at 75%. This reduces load; it is not a CPU quota.
Classes, boxes, source timestamps and existing motion guards are unchanged.

On the Pi, the budgeted full-compute trial uses about 85% mean host CPU,
with 1.7 Hz CV; earlier unbudgeted short trials used 91–92%. A separate numerical
grasp phase blocks Ear/SLM/navigation, keeps camera running and uses 62–72% CPU
with concept FK/IK. These are short stationary tests, not real grasp acceptance.
104 PC checks and installed voice/viewer smoke pass. Detailed local evidence:
`deployment/runs/2026-12-15/resource_agent/REPORT.md`.

The running legacy motor service is preserved. New voice sessions use a local
coordinator with it; the updated service exposes shared coordination after its
next permitted restart. Mission-phase integration is verified in the research
fetch workflow; physical fetching remains unavailable.

## Current prerequisite work (December 15)

The owner has repaired/replaced LiDAR; a stationary recheck finds at least 98.2%
valid scan points. Tape-measured odometry is still pending, so pointing turns,
physical approach and retrieval are not accepted. The owner has deferred ground
trials. Arm geometry and calibration remain unknown.

The resident voice session now serves its own annotated camera frames at
`127.0.0.1:8090`. `eye_view live` reuses the session's detector; a second camera
session or clip capture is refused while the camera is owned. CV has lower CPU
priority than control/sensors and continues during speech. From the laptop:

```bash
ssh -N -L 8090:127.0.0.1:8090 pi@raspberrypi.local
```

Start the usual `ear/laptop_audio.py --robot --cv-threads 1` session in another
terminal, then open `http://localhost:8090`. No separate detector is needed.
Frames show actual classes, boxes, confidence and age at publication. A frozen
image is stale; this view does not supply calibrated distance.

67 PC checks and an installed stationary camera/prerecorded-audio smoke pass.
Detection delivers 2.97 Hz, including 24 observations during voice; camera age
p95 678 ms still exceeds 250 ms. No driving or odometry accuracy result is claimed.
Busy polling was not confirmed; bridge/driver code and motion guards are unchanged.
Local evidence and rollback: `deployment/runs/2026-12-15/phase0/REPORT.md`.

### Full available compute load (December 15)

Stationary Pi measurement with continuous recorded voice, live camera/MJPEG,
actual frozen RL/MPC at a 10 Hz target with 72 synthetic obstacles, and existing
ROS/sensor/motor services:

| CV threads | Mean whole-host CPU | Peak sampled CPU | Numeric control rate |
| --- | ---: | ---: | ---: |
| 1 | 91.3% | 98.3% | 9.89 Hz |
| 2 | 92.0% | 97.1% | 9.95 Hz |

Each configuration processes 16 WAVs over 27–28 seconds, after warmup.
No control compute exceeds 250 ms; some exceed the 100 ms period. Camera
remains about 2.5 Hz, with source-age p95 664–695 ms. Tracked AI/control PSS peaks
at 1.06–1.08 GiB, with zero swap. Numeric feedback and commands stay inside the
benchmark; no real movement, calibrated arm or end-to-end hardware acceptance.
Local raw results and limits: `deployment/runs/2026-12-15/full_load/REPORT.md`.

## Latest improvements and measurements

The December 14 update keeps the selected model weights and action schema.
The updated audio, vision, waypoint, and no-arm mission sources are installed
on the Pi. Older files were retained for rollback; the software/performance
verification issued no motor or servo commands.

A subsequent owner-supervised test with lifted wheels confirmed all four wheels
rotated and stopped during a bounded pulse. It exposed a missing native board
node, which is now restored; arming also checks for the board's motor subscriber.
This verifies limited actuator operation, not ground navigation. The LiDAR fault
recorded then is superseded by the December15 recheck above; odometry ground
truth and physical navigation acceptance are still pending.

| Area | Measured change | Scope |
| --- | --- | --- |
| Audio parser and guards | 13/20 → 20/20 eligible commands; 22/25 overall | Repair check on the consumed user set, **not fresh holdout accuracy** |
| Live camera | Approximately 4.2 → 4.8 delivered detections/s | Pi 5, 1 → 2 detector threads; unchanged mixed-INT8 model and 640/960 inputs |
| Static-map navigation | RL+MPC: 96.4% → 99.4%; MPC: 96.5% → 99.7% | A* detours; 1,000 fresh matched simulated scenes per configuration |
| No-arm mission | Search → approach → stop → verify target → complete | Real SLM/Rust and numerical RL/MPC on Pi; oracle target position |

The parser now recognizes additional bounded motion paraphrases, clockwise
turns, and quarter turns. Stop/stay commands have a direct path. Metric neural
predictions must still match the parsed direction and value; motion confirmation
is unchanged. Unsupported lateral movement, 40cm, and bottle requests are
explicitly rejected. The 25 supplied commands have already been used for error
analysis; a new human holdout is required to measure generalization. Selected
SLM and Decision weights are unchanged; these repairs do not establish a neural
accuracy gain or a benefit from Decision.

Camera measurements use three sessions per thread setting, 16 prerecorded
short clips per session, live ROS RGB, and a concurrent synthetic RL/MPC load.
The controller has no motor interface. Two detector threads improve vision at
an audio/CPU cost:

| Metric | 1 CV thread | 2 CV threads, current default |
| --- | ---: | ---: |
| Server transcript release p95 | 1.50s | 1.84s |
| Full reply p95 | 2.05s | 2.48s |
| Delivered detection results/s, across sessions | 4.15–4.26 | 4.78–4.84 |
| Camera result age p95, across sessions | 381–427ms | 348–355ms |
| Mean whole-host CPU, across sessions | 73–75% | 85–86% |

Sampled summed PSS for Ear/SLM, CV, and control stays around 1.1GiB, with zero
swap. All transcripts match standalone outputs; this measures stability, not
ASR accuracy. Two threads produced four controller compute times over 100ms,
none over 250ms; sensor IO and motor transmission are excluded. Camera age
**still exceeds the 250ms target**. Smaller detector inputs were rejected after
losing recall on the existing development smoke data. Use `--cv-threads 1` on
the laptop client or Pi server to prioritize voice.

Latency starts with a WAV already resident on the Pi. It excludes recording,
endpoint detection, upload, and SSH delivery. Clips are 2.4–5.825s, reused across
sessions; they do not establish long-conversation performance. A separate final
16-request integrated smoke and post-installation command/mission checks also
passed on the Pi.

The navigation comparison uses 400 single-static, 400 three-static-circle,
and 200 crossing scenes, exact metric state, unchanged limits, and a 30s
horizon. A* preserves mandatory waypoints and applies only to known static maps;
dynamic scenes retain the original local controller. RL+MPC timeouts decrease
from 36 to 6; MPC timeouts from 35 to 3. No collisions were observed in the
4,000 outcomes. These results support adding detours, **not an RL advantage over
MPC or safe physical driving**. Planning cannot block the emergency-stop lock
or extend the sensor freshness limit.

The no-arm mode requires a stationary base and a fresh matching target before
reporting success. Missing, stale, or moved targets do not complete the mission.
The demo uses a fixed oracle scene; live bounding boxes are not yet converted
to calibrated metric world coordinates. Real autonomous approach, grasping,
and delivery remain unverified. The physical arm's DOF, dimensions, and limits
remain unconfirmed.

See [results/latest.json](results/latest.json) for current aggregates and the
separately scoped frozen paper pilot. Local reports, raw predictions, plots,
logs, and tests remain ignored; the public aggregate alone is insufficient to
reproduce the experiments.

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
# Prioritize voice latency:
py ear/laptop_audio.py --host pi@raspberrypi.local --robot --cv-threads 1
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

### Supervised real-drive session

**Ground trials deferred by the owner:** LiDAR now returns valid measurements,
but20/50cm tape trials and a measured90deg turn are still needed to diagnose
RF2O versus wheel motion. Do not advance to pointing turns or autonomous
approach before owner confirmation of the measured error.

When the owner is ready for supervised measurement, start the installed service
in a separate laptop terminal and keep it open:

```bash
ssh pi@raspberrypi.local '~/nimo/motion --lidar-yaw-deg 180 --unknown-ray-m 1.5'
```

It requires the native motor-board driver and three distinct consecutive valid
sensor samples before printing `ready`. The service retains a 0.06m/s speed
limit and 250ms deadlines. Ctrl+C stops it and restores vendor motor writers.
Install [deployment/run_motion_pi.sh](deployment/run_motion_pi.sh) as
`~/nimo/motion` when preparing another Pi with the same asset/container layout.

After `ready`, use a second laptop terminal:

```powershell
py ear/laptop_audio.py --host pi@raspberrypi.local --robot --drive --cv-threads 1 --seconds 5
```

Begin with “Move forward ten centimeters” in a clear supervised area and type
the exact direction/distance confirmation. Ctrl+C stops the client; S/Esc also
stops motion on Windows. Microphone recording is turn-based: spoken stop is not
an always-listening interrupt during movement. Do not treat this as autonomous
retrieval or verified collision avoidance.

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

For the no-arm numerical workflow, a text command can pass through the real
language planner before approaching a target in the fixed oracle scene:

```bash
PYTHONPATH=brain python -m navigation.fetch_demo --approach-only --command "Please find the blue ball." --report /tmp/approach01.json
```

This stops, verifies the simulated target, and completes without mocked grasp
acknowledgements. It does not use live ASR/CV or connect to hardware motors.


## Natural-language intent research (PC preview)

The latest isolated experiment runs the full sentence through Decision first,
then a parser that retains its tag, then SLM using both the tag and compact text.
Negation, conditions and compound clauses remain in the input. Tags come from
the actual frozen Decision, not gold labels. Previous scene-adapter and soft-prior
experiments remain separate. The combined brain stays below 5M parameters. Candidate routing still causes legacy regressions and false
activations: it has **not passed promotion** and is not deployed on the robot.

With the local research checkpoints available:

```bash
PYTHONPATH=brain:. python -m inference.run_intent \
  --checkpoint brain/checkpoints/intent_vnext_20261215_tagged/best.pt \
  --router brain/checkpoints/intent_router_20261215_daily/best.pt \
  --text "go to that things has blue colour"
```

The trace includes the original text, Decision tag and parser result. This example
produces an approach-object intent with `color=blue`, together with
`motion_allowed=false`. Optional `--image PATH` previews colour selection in a
recorded image; it provides neither a fresh metric target nor motor access.
Shapes, sizes, relations and owner-relative compound commands need a further
contract revision. Train Decision first with `training.train_intent_router`, then SLM with
`training.train_intent_vnext` (`--teacher-weight` controls legacy distillation); `evaluation.evaluate_intent_routing` selects on
validation and reports exposed synthetic regression. Data, weights and detailed
local reports are excluded from Git.

For the tagged input contract, prepare predicted tags using
`data.generators.prepare_tagged_intents` and train SLM with `--teacher-weight 0`;
the old teacher expects a different prompt. The checkpoint is tied to the exact
Decision hash and refuses a missing/mismatched Decision. Tagged inputs use the
same formatter during data preparation and inference. Tagged candidates still fail safety and legacy
acceptance, so they remain PC previews.

For a long campaign:

```bash
PYTHONPATH=brain:. python -m training.run_tagged_campaign --epochs 500 --out deployment/runs/2026-12-15/slm_vnext/epoch500_20261215
```

It runs Decision, regenerates tags, runs SLM, then scores regression.
Each model receives 500 epochs at 512 steps per epoch. Live progress is in
`status.json`, with a final `REPORT.md`; stage failures stop the chain. Trainers
keep rolling `last.pt` and validation-selected `best.pt`, without one file per
epoch. The campaign checks source files have not changed before each stage and
never promotes weights to the robot.

Reviewed cancellation and object-intent contrasts can be generated with
`data.generators.generate_intent_contrasts`. The dataset keeps a new test separate
from `regression.jsonl`; tagged evaluation writes each result separately.
`prepare_tagged_intents --training-alternative-decision PATH` uses real predictions
from an older producer for 20% of unique training texts only, while validation and
test retain the current producer. No gold tags are supplied to SLM. Decision
continuation now distills the full output distribution from its frozen
initialization model, including all 18 labels, to reduce old-skill forgetting.
The reviewed-data experiments remain rejected; see local reports for measured
tradeoffs rather than treating added examples as an accepted robot capability.

The PC-only `training.experiment_two_stage` trial compares the flat Decision
with a shared-encoder binary gate followed by conditional action classification.
It uses matched sampling, initialization, optimizer and training budgets; selects
both checkpoints on validation before scoring exposed regression cases. The
extra gate adds 65 parameters. Its checkpoint format is intentionally separate
from the runtime router; it cannot authorize execution or replace deployed
weights. The binary target means a supported immediate intent versus a schema
rejection, including unsupported requests; it is not a separate conversation
model. Run from `brain/` with `python -m training.experiment_two_stage --help`.
The first matched pilot was rejected: on the same exposed 500-case contrast
regression, parent/two-stage Decision intent accuracy was 325/318, false commands
50/54 and missed stops 6/3. These are intent tags, not full SLM action scores.
No new SLM training or robot deployment followed that result.

Targeted continuation data can be prepared with
`data.generators.expand_intent_hard_cases`. Both training entry points accept
`--init` to continue compatible checkpoint weights with a fresh optimizer;
Decision also accepts `--lr`. Regenerate predicted tags after changing Decision,
and keep validation/test sentences out of the added training examples.

The daily-life/control/instruction curriculum adds 1,000 unique training
utterances, 500 validation utterances and 500 held-out synthetic test utterances.
Generate the local dataset with `data.generators.generate_daily_intents`.
The new bank is mixed with existing replay and expanded to both arm-capability
states; these paired records are not counted as extra spoken sentences.
Use `training.train_intent_vnext --defer-test` to keep test scoring until after
checkpoint and soft-prior selection. Everyday conversation is labelled for
social response or no physical action; this does not add free-form dialogue.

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

## Stationary pointing preview

From the project root, install the optional dependencies in a Python 3.10 or 3.11 environment with `python -m pip install -r eye/requirements-pointing.txt`. The preview uses the local Eye INT8 and English Zipformer assets. For a webcam and default microphone, run the following command, hold the pointing pose and say “go there” when prompted.

```bash
python -m eye.pointing --camera 0 --output eye/runs/my_pointing_trial
```

For replay, replace `--camera 0` with `--image scene.jpg --wav command.wav` using a paired frame and mono PCM16 16 kHz recording. Choose a new output directory for each trial. Inspect `preview.jpg` and `result.json` for the transcript, detected boxes, image-plane pointing ray, selected target or clarification. Clarifications are displayed as text. This standalone preview makes no motor requests.

## Voice-only mission simulation

From the project root, run `PYTHONPATH=brain:. python -m navigation.voice_mission --text 'Turn left, then go to the blue object.'`. Use `--wav request.wav` instead of `--text` for local Zipformer speech input. This uses the existing control campaign bundle and a simulated scene with known object colours and positions. The JSON report includes the ordered steps, pose and visible matches after turning. An unspecified turn defaults to 90 degrees in this demo.

The optional trained planner reuses the frozen V5 Decision encoder for short turn/approach paraphrases. To reproduce the CPU study in a new directory, run `PYTHONPATH=brain:. python -m training.train_mission_adapter /tmp/nimo-mission-study --require-command-opener` in the training environment with scikit-learn installed. Use the resulting checkpoint in the simulator:

```bash
PYTHONPATH=brain:. python -m navigation.voice_mission --planner-checkpoint /tmp/nimo-mission-study/adapter.pt --text 'Swivel to your left then get close to that blue object'
```

Supply `--wav` in place of `--text` for Zipformer input. For a turn followed by an approach, `--post-turn-image scene.jpg` replays an explicitly paired frame with Eye after the simulated turn. One colour match stops at `needs_metric_range`; multiple matches request clarification. Without an image, the simulator uses its oracle scene.
