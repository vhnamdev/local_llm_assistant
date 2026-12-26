# NIMO: a voice-commanded mobile robot on a Raspberry Pi 5

NIMO turns an English sentence into a checked sequence of robot skills and drives a
mecanum robot around obstacles. Speech recognition, mission planning and navigation
all run on the robot's Raspberry Pi 5, without a cloud service.

**Status (26 December 2026):** tested on the real robot in one room, with one speaker.
Moving, turning, going around an obstacle, waiting for a person who crosses, approaching a
coloured target and exploring work within the limits listed below. There is no working arm: picking up objects exists
only in simulation.

## How it works

```mermaid
flowchart LR
    A[Speech] --> B[Zipformer ASR, INT8]
    B --> C[Byte-level planner, 6.5 M parameters]
    C --> D[Confidence gate and grounding check]
    D -->|unsure| E[Beep, stay still]
    D -->|accepted| F[Skills: move, turn, approach, stop]
    G[RGB-D camera] --> F
    F --> H[RL experts propose a velocity]
    I[LiDAR and RF2O odometry] --> H
    H --> J[MPC safety layer: check over 2 s, replan if unsafe]
    J --> K[Mecanum base]
```

- **Planner:** an encoder-decoder Transformer that reads bytes and writes a skill
  sequence. A plan runs only if every token has probability of at least 0.9 and its
  colours, sides and numbers were actually heard.
- **Navigation:** three SAC experts (path following, obstacle avoidance, coordinator)
  propose a velocity. The MPC executes it only if the 17 x 21 cm body keeps a 5 cm margin.
- **Obstacles and people (since 26 December):** the robot corrects its pose for sensor and motor
  delay, keeps one chosen path around an obstacle until it is blocked, and brakes when
  something moves into its way.
- **Target approach:** colour segmentation with depth, six colours.
- **Area skills:** frontier exploration, returning home and named places, on a map built
  while driving. Its rule for avoiding swivel-chair feet is tested in simulation only.
- **Motions have no time limit.** They end on arrival, on a stop request, or when a safety
  or progress check fails.

## Results

### Language: 500 held-out and 500 harder sentences

| Planner | Exact plan (%) | Correct when it acts (%) |
| --- | ---: | ---: |
| Qwen3-8B, 20 examples | 61.8 / 64.2 | 63.3 / 64.5 |
| Qwen2.5-0.5B, fine-tuned on the same data | 95.2 / 75.2 | 94.7 / 74.1 |
| NIMO planner (76 times fewer parameters) | 93.6 / 75.8 | 98.6 / 74.8 |
| **NIMO planner with gate and grounding (deployed)** | 91.2 / 71.2 | **99.75 / 89.2** |

Median planning time on the Pi 5 is 0.25 s on one core; the fine-tuned Qwen needs 2.6 s on
four cores. The 0.9 threshold was chosen on the harder sentences, so the deployed row is
optimistic there.

### Navigation: 491 reachable simulated scenes

| Controller | Reached | Contacts |
| --- | ---: | ---: |
| Three RL experts alone (3 seeds) | 66.5% | 3 to 24 |
| MPC on every tick | 96.3% | 0 |
| **RL experts with MPC safety layer (deployed, 3 seeds)** | **97.8 ± 0.7%** | **0** |

The deployed controller is on par with MPC on every tick, at about one seventh of the median
compute time per tick (5 ms against 35 ms on a workstation).

### Real robot, 25 and 26 December 2026

The navigation code was changed between the two days: v1 ran on 25 December, v2 (current) on
26 December.

| Test | Day | Version | Result |
| --- | --- | --- | --- |
| Recorded spoken movement commands | 25 | v1 | 19 of 27 understood, 4 declined, 4 run with a wrong number |
| Recorded sentences that must not move the robot | 25 | v1 | 8 of 8 rejected |
| Single moves of 50 cm to 1 m (n=15) | 25 | v1 | largest error 1.6 cm |
| Single turns (n=10) | 25 | v1 | mean error 0.99°, largest 2.4° |
| "Go to the blue object" | 25 | v1 | 3 of 3 reached (the first was reported as a failure; fixed) |
| Exploration | 25 | v1 | 2 valid runs, 21.4 and 16.1 m² mapped, chair feet touched |
| 2 m around an obstacle, passages of at least 57 cm | 25 | v1 | 14 of 15 reached (forward 9 of 9, backward 5 of 6) |
| 2 m around an obstacle, one passage of 53 cm | 25 | v1 | 0 of 2, the robot stopped itself |
| 2 m around an obstacle, disturbed by a person | 25 | v1 | 0 of 1 |
| 2 m past one box, forward, gate 65 to 66 cm | 26 | v2 | 3 of 3 reached, 8.3 to 11.8 s |
| 2 m past the same box, backward, gate 67 to 70 cm | 26 | v2 | 3 of 3 reached, 8.1 to 10.9 s |
| 2 m past three boxes, 57 cm wide, gate 57 cm | 26 | v2 | 3 of 3 reached, 18.0 to 18.9 s |
| 2 m past a box, narrow face forward, gate 63 to 67 cm | 26 | v2 | 3 of 3 reached, 10.2 to 15.2 s |
| 2 m past four boxes, 90 cm wide, forward, gate 50 cm | 26 | v2 | 3 of 3 reached, 17.0 to 18.3 s |
| 2 m with a person walking across, no box | 26 | v2 | 3 of 3 reached, 12.4 to 13.1 s |

"Gate" is the narrowest width the robot drove through, measured by its LiDAR on both sides of
the body in one scan. The v1 passage widths were measured from the start pose only, which is
too optimistic because an obstacle hides what is behind it.

In total, v1 reached the goal in 14 of 18 obstacle runs and v2 in 18 of 18 counted runs. The
scenes differ, so this is not a direct comparison. Nine v2 pilot runs came before the counted
ones and are not included; one of them stopped as stuck, probably against a shoe of a person
standing in the path. Eight more backward runs only brought the robot back: seven reached, and
one did not start (see the limits). Mean CPU load in the counted v2 runs was 35 to 45% of the
four cores and the highest temperature 52 °C.

Errors compare the robot's own LiDAR scans before and after a motion; no tape measurements
were made. The split of the v1 runs by passage width was made afterwards, and many obstacle
runs share nearly the same scene. The simulation table above does not include the v2 changes.

### Known limits

- The narrowest gate shown on the real robot is 50 cm, driving forward. From the goal side of
  the same scene the robot found no safe way back and stood still.
- The LiDAR scans about 16 cm above the floor. It misses lower objects, shoes and swivel-chair
  feet, and lost a box of about 18 cm at 1 m behind the robot. Use obstacles of at least 25 cm.
- It cannot see behind an obstacle: beside the three boxes it first went left, found that side
  narrower than it looked, turned back and passed on the right.
- Misheard numbers that form another valid command are executed.
- One speaker, one room, two days.

Aggregates are in [results/latest.json](results/latest.json) under `final_results`; its older
entries describe the December 12 to 15 system. Raw logs, recordings, datasets, model weights
and tests are not in this repository.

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

### Drive the robot

The robot needs its models, the MentorPi ROS container and the source on the Pi.
[deployment/run_voice_mission_pi.sh](deployment/run_voice_mission_pi.sh) starts the motion
service with the measured sensor frames (`--lidar-yaw-deg 0 --odom-yaw-deg 180`):

```text
run_voice_mission_pi.sh --start-service       start the motion service
run_voice_mission_pi.sh command.wav           plan only
run_voice_mission_pi.sh command.wav --drive   plan and drive
run_voice_mission_pi.sh --area explore        explore and map
run_voice_mission_pi.sh --stop-service        stop and restore the vendor motor nodes
```

**Do not use `--lidar-yaw-deg 180`,** as earlier versions of this README said: it mirrors
obstacles front to back. When you start [deployment/run_motion_pi.sh](deployment/run_motion_pi.sh)
yourself, pass `--lidar-yaw-deg 0 --odom-yaw-deg 180 --unknown-ray-m 1.5`.

Keep a person beside the robot, the floor clear of low objects, and stay out of its path.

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
