# NIMO — Autonomous Mobile Manipulator with Lightweight Embodied AI

**Project:** `local_llm_assistant`  
**Name:** NIMO — Autonomous Mobile Manipulator with Lightweight Embodied AI  
**Last updated:** 2026-12-12 KST  
**Scope:** Local-first autonomous mobile manipulation with a custom lightweight language brain, specialized perception/control and optional private-PC acceleration. A real MentorPi Mecanum/Pi5 platform is accessible and RGB sensing has been tested; full mobile-manipulator mechanics and physical autonomous control are not validated.

**Current authorized objective:** Optimize Ear and Eye together on the robot:
general English including long conversations, faster/lighter ASR with better
accuracy than Whisper small, while retaining object classes and bounding boxes.
Choose a detector through measured deployment comparisons rather than replacing
it with a classifier. Keep the custom SLM/Decision budget and motion constraints
below unchanged. Existing supervised voice-to-motion is a demonstration, not
hardware acceptance or 99% success.

**Latest owner-authorized development (2026-12-12):** develop the navigation/
fetch task and arm foundation. Owner estimates5–6 servos including gripper;
independent positioning DOF, dimensions and calibration are unknown. Use
FK/IK/validated trajectories first, not uncalibrated arm RL training. Existing
concept model is5 positioning joints plus a gripper proxy, not confirmed
hardware. Prior parked navigation/arm work is superseded for this requested
reference implementation; physical arm capability remains false.

PC-only prototype: bounded known-map A*→actual Rust waypoint→frozen PF/OA/
Coordinator+MPC, guarded mission state and FK/position-only IK. Default stops
before unverified grasp. Explicit mocked grasp/place mode exercises the full
return lifecycle:322 numerical base ticks,135 native RL/MPC ticks, no base
collision in one static layout, return error9.59mm;46 checks pass. Oracle
object pose and mocked outcomes do not establish vision grounding or physical
fetch. Separate `nimo.fetch.operator.v1` research label`box` does not migrate
frozen SLM schema or enable its unavailable fetch skill. No learned weights,
Rust source, sensor limits, production Pi runtime or hardware actuators changed.

Next: identify/calibrate arm geometry/servo limits; add orientation/collision-aware
planning and execution/outcome feedback; connect live metric object grounding,
production Rust task lifecycle and validate expanded runtime/control load.
[Reference guide](navigation/FETCH_DEVELOPMENT.md),
[verified scope](navigation/runs/fetch_v1/REPORT.md).

**Previous installed-runtime acceptance (2026-12-12):** `~/nimo/audio` and
updated desktop `--robot` implement the resident Ear→parser→SLM policy. Native
ASR warmup and frozen SLM load complete before ready; SLM waits without
inference while Ear listens. CV640 continues;960 resumes only after one second
idle. The headless service drains native measurements independently of capture
and display, preserving classes/boxes/stamps. No model weights, TTLs or guards
changed. Persistent models/SDK replace temporary test dependencies; rollback
backups preserve prior source. No boot service or default motor connection.

Actual installed92-request SSH run: transcript p952.51s,
max2.73s, 0/92>3s; complete guarded replies
p953.37s/max3.68s, 15/92>3s;
CV3.94Hz. All transcripts match standalone; not a new
accuracy/general-conversation result. SLM/Ear idle CPU0 over2s, models resident.
58 PC checks,39 installed-Pi reruns and actual desktop robot CLI pass. Initial
no-warmup outliers up to24.84s are retained in evidence; final process readiness
is14.71s once/session, not per utterance.
**Unmet:** camera age p95465ms exceeds250ms; live mic validation is
owner-deferred; no physical control acceptance. Keep those gates unchanged.
[Installed-runtime evidence](ear/runs/runtime_integration_20261212/REPORT.md).

**Previous resource/scheduling decision (2026-12-12):** measured all three
modules with real camera on the connected Pi5/16GB,92 requests/profile.
RAM fits: selected tracked AI PSS peak898MiB, available host memory≥12.51GiB,
zero swap. Continuous simultaneous compute averages93% host CPU and gives
ASR p953.52s/full reply4.54s/CV2.04Hz. Select **Ear→early transcript→SLM**,
CV640 alongside, with960 deferred during voice jobs and resumed when idle:
visible text p952.44s/max2.72s,92/92≤3s; full guarded reply p953.30s/max3.73s,
16/92>3s. CV3.90Hz versus3.98Hz alone, CPU average82%. This is recorded-WAV
processing latency, not live microphone end-to-end timing. All transcripts
match standalone; no new accuracy claim. Same190.18MB Ear/3.30MB mixedINT8
CV and frozen SLM; additional CV quantization is not justified by this load test.

Optional Eye high-pass gating, SLM preload and negotiated early SSH transcript
are implemented and tested; policy integration is demonstrated by the benchmark
coordinator. Existing separate CLI processes are not automatically coordinated,
and production files/services remain unchanged.56 Ear/brain +14 Eye PC tests
and27 Pi reruns pass; six real SSH events with CV take0.87–1.40s.
**Physical gate remains failed:** camera observation age p95~580ms,702/714
observations>250ms. Preserve timestamps, TTLs, confirmation and motion limits.
Next acceptance work: production coordinator integration, mic/transport latency,
and camera freshness before physical control. Deferred960 also delays far/small
object refresh. [Three-module evidence](ear/runs/triple_load_20261212/REPORT.md).

**Previous fast-Ear correction (2026-12-12):** keep the190MB streaming model,
finish EOF with1s zero padding and use native beam4/CPU1. No added weights or
text replacement. On40 fresh dev-clean recordings/20 speakers, corrected
WER1.12%/CER0.47% (8/17 edits), old streaming1.26%/0.50% (9/18), native
Small Q5 2.24%/0.83% (16/30); total processing36.83/32.43/248.66s on243.32s
input. Native Small FP16 control also has WER2.24%, CER0.74% (16/27),488.05s;
same current adapter/context. Candidate fixed before outputs. This is a small incremental improvement;
old streaming already wins against Small Q5 on this set. General conversation,
owner accent and publisher-unseen data are not established by clean reading.

Owner82.90s file11.31s; no owner WER/CER without reference. Eye1+Ear1 chapter
RTF0.214/Eye5.13Hz on640 fixtures. Six actual short voice requests preserve
the two complete metric plans and refuse four unsafe/ambiguous examples; no
motor backend.51 automated tests pass. Keep the tested streaming option,
existing command guards, frozen SLM/Decision/Rust and physical acceptance gates.
No production default switch, extra model or scratch training.
[Current evidence](ear/runs/streaming_accuracy_20261212/REPORT.md),
[owner hypotheses](ear/runs/streaming_accuracy_20261212/TRANSCRIPTS.md).

**Previous capacity/quantization work (2026-12-12):** evaluate larger pretrained
Whisper Medium769M then quantize, preserving the frozen language brain budget.
Q5 reduces Medium1534→539MB and retains the measured first12-clip accuracy;
local Q4 conversion produces445MB. The original24-clip native trimmed-context
run contains repeated text. Full context removes both diagnosed repetitions;
the adapter now keeps full context for Medium/Large/unknown architectures,
preserving compact-model optimization by actual GGML header. The favorable
original first12 score is not acceptance.
An isolated Pi5 native build reveals the old `GGML_NATIVE=OFF` configuration
missed dot-product/FP16 acceleration; setup now enables native target builds.
Rebuild on the actual CPU, including Pi4; production binaries remain unchanged.
[Native build/quantization evidence](ear/runs/whisper_native_20261212/REPORT.md).

Corrected same24 native comparison: Medium Q4 **WER1.51%/CER0.29%** (7/7 edits)
versus Small Q5 **1.94%/0.62%** (9/15), but Medium RTF4.403 versus Small1.010,
about4.36x slower. Medium also loses WER on the second12 subset (3 edits versus2).
This is improved aggregate development accuracy, not general conversational
acceptance. Model445MB, observed resident high-water mark at least~1.01GiB;
quantization does not make all runtime memory/compute small. Retain it as an
accuracy experiment rather than replacing the live Ear by a slower default.
Owner82.90s file: native Small Q5 **95.79s**, Medium Q4 **164.76s**
(RTF1.987, native peak~1.07GiB). Medium Q4 is faster than old generic Medium
FP16541.37s, but slower than native Small and audio playback; no owner WER/CER.

An explicit streaming Zipformer INT8 option is implemented:190MB, owner82.90s
file10.58s on CPU1, concurrent Eye1+Ear1 chapter RTF0.210/Eye5.20Hz on fixtures.
Combined24 references: Zipformer WER2.37%/CER0.70%, Small1.94%/0.66%,
Moonshine2.15%/0.99%. Thus this is a speed choice, **not the required accuracy
upgrade**.51 automated checks pass; six actual short voice requests remain
plan-only. No owner reference, live microphone/conversational or physical
acceptance. All24 clips are now development data. Obtain fresh independently
labeled owner/noisy/conversational data before choosing an accuracy winner;
do not label ASR agreement as truth. Scratch CTC remains paused; no new training.
[Streaming evidence](ear/runs/zipformer_streaming_20261212/REPORT.md),
[runtime/opt-in](ear/ZIPFORMER.md),
[Q5 investigation](ear/runs/quant_accuracy_20261211/REPORT.md).
The goal of one model meeting speed, size and better-than-Small accuracy remains
open. Existing motion guards, frozen SLM/Decision, Rust and hardware gates stay
unchanged. The actual connected board reports Pi5, not Pi4.

**Previous fix/comparison (2026-12-11):** the Ear route now refuses
SLM move/turn output unless it matches a complete parsed intent. 45 automated
tests, actual Pi text replay (20 valid/13 invalid cases) and six diagnostic
short-audio requests pass the checked motion-consistency criteria; no motor or
production deployment. This does not improve ASR word recognition itself.
Owner82.90s file ASR: Moonshine32.64s, Small151.82s, Medium541.37s on Pi5;
raw transcripts retained, no owner WER/CER without reference. Separate12-clip
clean reading check: Ear WER2.99%/CER1.60%, Small2.99%/0.96%, Medium1.71%/0.32%.
**The goal of more accurate general-English recognition than Small is still
unmet.** Medium's1.53GB temporary Pi RAM copy was removed after testing.
[Full report](ear/runs/fix_motion_20261211/FIX_REPORT.md) and
[three owner hypotheses](ear/runs/fix_motion_20261211/TRANSCRIPTS.md).
The older failed owner test below is historical; wider recognition, utterance
context, spurious stop/status and concurrent Eye/physical acceptance remain open.

**Owner-file test result (2026-12-11): NOT ACCEPTED for motion intent.** Actual
82.90s recording tested on Pi5: Moonshine Medium32.64s (RTF0.394), Whisper
small151.82s (RTF1.831), sequential without Eye. No verified transcript, so
no owner WER/CER or superiority claim. Diagnostic VAD split `Move forward` /
`50 centimeters`; the latter invented backward50cm. Text-only checks also show
`ninety degrees` → right90deg and `not forward fifty centimeters` → forward50cm.
The short-input guard skips consistency checking when no complete intent was
parsed; earlier passing unit tests did not cover these cases. Whole transcripts
were refused, but isolated fragments remain a real gap. No motors, source fix
or production deployment during this test. Next acceptance blocker: reject any
move/turn without a complete matching intent, preserve utterance context, and
add/retest these regressions. [Full evidence](ear/runs/owner_voice_20261211/TEST_REPORT.md).

**Phone-audio update (2026-12-11):** first owner `voice.m4a` received, 82.90s, AAC 48kHz stereo; full decode and local 16kHz mono ASR diagnostic succeed. Technically usable; automatic output contains suspicious repetition/name variants. Verified reference text is still missing, so no owner WER/CER or accuracy claim. Evidence: `ear/runs/owner_voice_20261211/`. No training, Pi deployment or motor action.

**Latest owner direction (2026-12-11):** postpone real-audio evaluation until
phone recordings are available; prioritize an Ear → compact robot command → SLM
layer. Preserve original speech and all motion-relevant meaning. A small
rule-based first version is implemented in the workspace audio route, with no
extra model and unchanged frozen SLM. Full-match supported single metric commands
only; reject ambiguous/negated/conditional/multi-action motion, and reject SLM
output inconsistent with the preserved direction/quantity. Other skills receive
wrapper normalization only. Do not describe this as arbitrary long-context
understanding or general summarization.

**Short-input acceptance:** exact semantic regression cases, original/short
actual tokenizer counts, total preprocessing+Decision+SLM p50/p95 on Pi, then
unseen ASR transcripts and simultaneous Eye load. Initial four-example Pi warm
text-only p50 improves 1.16–2.13s → 0.34–0.38s; 43 relevant tests pass. This is
not a production deployment, independent accuracy result or complete audio
latency measurement. [Implementation and limits](ear/COMMAND_INPUT.md).

**Perception checkpoint (2026-12-11):** actual connected hardware is Pi 5 Model B
Rev 1.1, not a measured Pi 4. Best tested opt-in ASR is quantized Moonshine Medium
Streaming (269.31MB model files versus Whisper small.en 487.61MB), with a pinned
native CPU-budget patch. On 24 clean development clips it has WER 1.779% versus
2.174%, but worse CER (1.278% versus 0.676%); p95 processing 9.87s versus 26.73s.
This small reused sample is not proof of general conversational superiority.
A 112s book-reading fixture takes 76.51s alone and 117.13s alongside continuous
640 detection: joint realtime is still unmet (RTF 1.046). Retain YOLO mixed INT8
3.30MB; tested SSDLite/MobileNet detector was larger/slower/less accurate. Scratch
CTC training is paused after epoch 3 and is not a usable ASR replacement.

**Perception completion criteria:** freeze model/runtime/options, evaluate unseen
owner microphone and natural long/noisy conversation against Whisper small;
measure WER, missed/extra speech, end latency, peak RAM/model/package size and
sustained RTF under full camera+960+sensor load. Require joint throughput that
does not accumulate audio backlog, with bounding boxes and honest observation
ages. Independently benchmark a Pi 4 if that is the actual deployment target.
Do not assert the speed target against Whisper large until it is identified
and measured. Production remains Whisper; Moonshine is explicitly selectable,
with isolated Pi artifacts, not silently deployed. See
[ASR evidence](ear/GENERAL_ASR_REPORT.md) and [Eye evidence](eye/SHARED_CPU_REPORT.md).

The target execution path is:

```text
Windows microphone / typed user command
  → Pi Ear → frozen SLM + Decision → Rust Skills/Tools
  → explicit review/confirmation of metric move/turn while language errors remain
  → task executor using fresh independent odometry and LiDAR
  → PF + OA → Coordinator → MPC
  → deterministic motor limits/rates and command watchdog
  → ROS driver → STM32/vendor motor controller → Mecanum wheels
```

Maintain the existing core decisions: no disturbance policy, separate rewards
for PF/OA/Coordinator, environment state for Coordinator, MPC after policy fusion,
and motor-only deterministic Safety. IO freshness/lease supervision must reject
stale commands; collision reasoning belongs to navigation/control. Do not mask
late data by increasing its freshness or relabelling it as a new observation.

**Hardware integration checkpoint (2026-12-08):** Windows voice →
base.en ASR → frozen SLM → Rust → NIMO task service → RL/MPC → NIMO Mecanum
driver now moves the real robot. Supervised results: `move 0.1` ended at
10.4cm, a voice `move -0.5` ended at −49.8cm (−0.8° yaw), both by RF2O, no
tape ground truth. Required hardware-adapter fixes: controller velocity = last
command (RF2O velocity stalled the rate limits), new-sample-driven 25ms loop,
policy warm-up, LiDAR mount yaw 180° missing from vendor TF
(`--lidar-yaw-deg 180`, confirmed by owner seeing forward motion), and takeover
of `odom_publisher` + `hand_gesture` (INT→TERM, restored after). Vendor
`odom_raw` is command-integrated and is never used as feedback. Limits stay
0.06m/s / 0.25rad/s, 250ms sensor deadline and leases; these are test
settings, not measured vehicle limits or validated sim-to-real transfer.

**Immediate completion criteria:** add a transcript/direction consistency
guard before execution (wrong-direction plans still occur); tape-measure
distance and stopping accuracy; repeat forward/backward/turn trials; measure
owner-voice ASR accuracy with base.en; then improve the SLM so garbled text
yields no_action instead of a guessed direction.

**Owner decision (2026-12-07):** `laptop_audio.py --drive --auto-confirm`
executes a recognized metric move/turn without typed review. Owner accepts the
wrong-direction risk (2 of 4 tiny-ASR utterances that day were planned as
backward). On 2026-12-08 an auto-confirmed voice request executed backward 50cm
although the owner intended forward. Default `--drive` still requires typed
confirmation; S/Esc/Ctrl+C, endpoint clearance, freshness and motor limits
remain active.

**Unresolved language issues:** owner Windows ASR mangles natural movement
requests, and even correct `can you go straight100 centimeters` text maps to
backward100cm in both frozen SLM modes. The capture prompt fix and saved-WAV
diagnostic do not repair either model. Real paired audio/intent data and
independent evaluation remain needed before claiming99% command accuracy.

**Pi state (2026-12-11):** reachable by key-based SSH; read-only perception
benchmarks ran in `/tmp/nimo_shared_20261211` while vendor ROS/RF2O remained on.
No production runtime replacement, motor service startup or motion command in
this optimization session. These updated documents are in the PC workspace;
no claim that the production Pi checkout has been synchronized. Rejected scratch models/build directories from this session have been cleaned
after preserving evidence; ~662MiB is free. Selected candidates and raw reports
remain staged; review disk capacity before installing further artifacts.

**Runtime configuration:** Pi key-based SSH. Sensor side autostarts on boot
(udev `/dev/ldlidar` rule + `nimo-rf2o.service`, RF2O timer 20Hz). The
motor-capable service is never autostarted; start it manually per session:
`~/nimo/run -m navigation.hardware_service --enable-motors --unknown-ray-m 1.5
--lidar-yaw-deg 180 --report-dir <new dir>`. Owner decision: no-return LiDAR
rays are assumed obstacles at 1.5m (default 0.4m) — dark/glass obstacles nearer
than that are unseen. Do not run `~/nimo/eye_view` during drive trials (CPU
budget). See the newest section of `PROJECT_STATUS.md`.

**Previous owner speech diagnosis:** Windows microphone/SSH input now produces
real ASR output, but the reported `can you go straight100 centimeters` is garbled
to `any level of strength,100,same.` and rejected. Even correct text generates
backward100cm in both raw/hybrid frozen SLM probes, while canonical forward100cm
works. ASR and SLM generalization failures must be evaluated separately.
Client now prompts only after starting capture, shows the selected microphone,
and optionally saves one local WAV for diagnosis. Two regressions reproduce the
old bug; PC/Pi13 audio tests pass. New Windows capture needs owner retest; no
recognition/model accuracy gain is claimed. Models and motor-only execution
scope remain unchanged; audio terminal has no motor backend.
See `ear/WINDOWS_AUDIO.md` and `ear/runs/windows_capture_v2/`.

**Previous audio interface checkpoint:** Owner uses a Windows laptop and NIMO
has no microphone/speaker. Added local push-to-talk/Windows playback client and
persistent SSH WAV transport to Pi Ear→frozen SLM/Decision→Rust→emotion WAV.
No TTS or Pi audio hardware is needed; no models are required on the laptop.
Actual PC→Pi WAV/asset/protocol checks pass, PC/Pi11 audio tests pass. Windows
hardware capture/playback and user speech remain untested. The JFK negative
still exposes an SLM semantic error despite correct ASR. This terminal only
plans motion and returns status cues; real task/motor execution is not connected.
See `ear/WINDOWS_AUDIO.md`; no model training or control-freshness change occurred.

**Latest real-camera checkpoint:** Owner authorized testing the physical Pi
camera. Eye mixed INT8 now reads the existing640×480 RGB topic through a local
ROS2/Docker bridge.30.04s yields7.32 display FPS/4.16 inference Hz; camera-only
callback rate8.56Hz, with Eye7.28Hz. Only22/220 frames show boxes because many
results arrive after the unchanged250ms large-box display TTL. This verifies
RGB capture/inference, not smooth display or accuracy. PC17 Eye tests pass;
Pi15 pass/2 export-fixture skips. No camera driver settings, model calibration,
motor commands or sensor/control freshness limits changed. Next Eye work is
source-rate diagnosis and asynchronous result/render timing, then measured
display-only TTL review. Real-camera labelled accuracy, depth/range, other
sensor/audio/motor integration remain unverified. See `eye/LIVE_CAMERA_REPORT.md`.

**Previous Eye quantization checkpoint:** Owner authorized quantization, then explicitly
prioritized Eye. Mixed INT8 + ONNX Runtime is implemented and deployed:
`~/nimo/eye` on Pi selects the new model; ONNX FP32 and original Torch weights
remain available.640/960 mean inference is133.6/277.7ms versus794.9/1013.4ms
Torch on64 paired development images. Most gain comes from the runtime change;
quantization adds1.19×/1.06× over ONNX FP32.640 recall drops1.60pp;960 overall
recall is unchanged on this smoke set. Full-Conv INT8 was rejected for recall
loss; selected mixed precision keeps the24-node detection head FP32.
Pi replay with tracking and MP4 recording is19.87 display FPS,3.70 inference Hz,
not30FPS detection. PC15 Eye tests pass; Pi13 pass/2 export-fixture tests skip.
Calibration/development data are disjoint but COCO training images, not an
independent robot-camera test. Real-camera near-object quality and combined
CPU workload remain next validation needs. See `eye/QUANTIZATION_REPORT.md`.
SLM parameter reduction and language/control freshness changes were not part
of this Eye-only step; that deployment issue remains unresolved.

**Previous deployment checkpoint:** Owner authorized deployment of the completed SLM,
RL/MPC, Rust Skills/Tools, Ear/Mouth and Eye modules to the Pi. Source/frozen
assets now reside at `/home/pi/nimo/current`; ARM builds and a separate Python
environment are ready, with `~/nimo/run` as launcher.102 Python +8 Rust tests
pass,1 historical comparison skipped. Individual modules work on fixtures;
RL/MPC completes a numerical task with fresh synthetic feedback. Combined
text-to-motion is still rejected when SLM inference exceeds the unchanged250ms
feedback lifetime. Eye FP32 fixture inference is about0.75–1.18s per pass and
has not met a real-time goal. Ear file ASR works; actual camera/microphone/
speaker/sensors/motors are unverified. No automatic startup or physical control
was added, and no quantization or model substitution occurred.
See `deployment/PI_DEPLOYMENT_REPORT.md`. Target work now requires fresh feedback
after planning and measured Eye optimization; deployment does not prove99% success.

**Hardware connection checkpoint (2026-12-07):** Owner requested a Pi SSH test.
Authenticated successfully as `pi@raspberrypi.local` (`192.168.0.73` on this LAN).
Verified Pi5 Model B Rev1.1, ARM64, Debian12, approximately16GB RAM and Python3.11.2.
This verifies access only; no deployment, camera or inference benchmark has run.
Credentials are not stored. Pi performance goals still require measurements.

**Previous Eye checkpoint:** Owner requested importing the near-first vision
prototype into this project's `eye/` module. Local detector, unchanged model,
scheduler/tracker, API, camera/video demo and tests are now self-contained;
no sibling-project/ROS runtime dependency.12 Eye tests and256 migration parity
checks pass; local synthetic replay is approximately30 display FPS on PC.
Actual detections and display predictions stay separate. Rust colour-aware
find_object, depth/range, real-camera/NUC validation and quantization remain
pending. See `eye/README.md`. Navigation/arm training remains parked.

Owner previously authorized a near-first vision
prototype in the sibling `multi_agent_ugv/vision_agent` project, before quantization.
Prioritize frequent updates for nearby objects and tolerate delayed distant boxes;
first test single passes with time-varying resolution and independent display
tracking. Initial PC results show faster inference and30FPS synthetic playback,
with reduced large-object recall, not preserved accuracy or NUC/Pi validation.
See the sibling `vision_agent/docs/near_first_v1/REPORT.md`. Navigation/arm
training and hardware deployment remain parked.

Owner resumed Ear/Mouth development on2026-12-07.
Ear must use native whisper.cpp toward Pi-local speech input. NIMO does not
speak: Mouth only plays predefined nonverbal emotion/state WAVs; no TTS or
spoken replies. The first local implementation and original sound pack are now
available. Navigation/arm training, optimization and hardware deployment remain
parked under the2026-12-06 checkpoint until separately requested.

Checkpoint evidence: the9-waypoint/10-obstacle outer route completes9/9 in69s
without collision; the user's live session also records reaching waypoint9.
Navigation checkpoint verification:90 Python +7 Rust tests and Clippy pass. Earlier failures are
retained; no independent99% accuracy or physical robot validation is claimed.
The six-servo concept arm holds position only; IK/grasp, arm collision,
Mecanum roller physics, real sensors, Pi benchmarks and hardware are pending.
See `PROJECT_STATUS.md` and `navigation/MUJOCO_CONSOLE.md` for the checkpoint,
commands and evidence. Subsequent Ear/Mouth work is recorded below and in
`EAR_MOUTH_REPORT.md`; it does not relabel the earlier navigation results.

Ear/Mouth first implementation: native CPU ASR with a thin Python adapter,
explicit push-to-talk, validated audio and cancellation;12 original nonverbal
WAVs, interruptible playback and Rust greet/express sound mapping. Audio-enabled
MuJoCo terminal supports `/listen`, `/hear`, `/emotion` and fresh-state execution
after ASR.101 Python +8 Rust tests and Clippy pass. Real file ASR/PC playback and
STOP were demonstrated; microphone/Pi, independent ASR/command accuracy,
wake-word/VAD/AEC remain pending. An unrelated-speech sample exposed a retained
SLM intent error; successful ASR does not imply correct robot understanding.

## 1. Mission

Build NIMO as a low-cost, resource-efficient autonomous mobile manipulator that
understands natural-language requests, perceives its surroundings, selects
validated Tools/Skills, navigates with obstacle avoidance, and eventually
manipulates physical objects. Use hierarchical specialized AI rather than one
large model for the entire observation-decision-action-feedback loop.

The custom approximately5M-parameter generative SLM handles semantic commands,
skill selection and structured argument generation. A separate Decision Model
routes commands; perception, navigation and manipulation use dedicated models
or classical algorithms. Robot state and memory support planning and capability
checks. Expressive sounds/behaviors remain programmed interaction, not evidence
of emotional understanding. Voice, text and gesture are target inputs, not all
currently integrated capabilities.

Primary deployment preference: run inference/runtime locally on Raspberry Pi
first. Measure each module and the combined workload. If a module cannot meet
its resource/latency target, selectively move it to the owner's PC over a local
network. This latest preference supersedes PC-first vision placement in the
initial concept. PC training/simulation remains separate from runtime placement.
Safe stopping and basic control must never require a reachable PC or cloud.

The central research question is how a compact generative language/decision
brain, adaptive perception and specialized controllers can deliver reliable
embodied tasks within edge-compute constraints. System integration is a research
hypothesis requiring baselines, component ablations, resource measurements and
verified end-to-end tasks; it is not automatic algorithmic novelty.

The owner develops the language model from scratch and writes Rust Skills/Tools
personally. Keep the system modular, inspectable, understandable and reproducible.

## 2. Non-negotiable design constraints

- Retain the custom autoregressive generative SLM. Do not replace it with a
  classification-only/slot-only language system. It generates skill/arguments
  on the semantic route; it need not run for every simple command.
- Target routing is Decision Model -> Direct Tool / SLM / Known Skill / Reject.
  This owner-approved extension supersedes the old always-through-SLM diagram.
  Existing V5 only supplies decision-guided SLM logits; four-path routing is
  future work, not a newly implemented or trained capability.
- Preserve the current combined language/decision target below5M parameters:
  SLM4,881,920 + Decision77,736 =4,959,656. The concept's approximately5M SLM
  description is approximate, not approval to silently exceed the brain budget.
  ASR, vision, RL and other specialized models are accounted separately.
- Preserve existing layout, schema/checkpoints and historical evidence. New
  object labels, routing contracts and skills require versioned migration,
  validation and data changes. Concept examples do not silently change code.
- Skills/Tools remain Rust and owner-authored; existing brain/training/control
  Python remains. Do not rewrite or alter the owner's execution modules without
  a corresponding implementation request. The owner subsequently explicitly
  requested Rust integration: normal structured actions now pass through Rust
  Skills/Tools, while numerical RL/MPC and task feedback remain Python.
- Pi-local execution first; optional private-PC/LAN acceleration is permitted
  after benchmarks. No mandatory external cloud/API. Local basic control,
  watchdog/E-stop and minimum validated capability remain independent of LAN.
  Tasks requiring an unavailable offloaded service pause/reject; do not claim
  every complex task remains available offline without a validated fallback.
- No unvalidated neural command may directly drive motors/servos. All execution
  paths require typed/schema/capability/state validation, bounded controllers,
  cancellation and an independent stop path, including SLM-bypass routes.
- Accepted mobile-control approach is PF/OA -> Coordinator -> MPC -> motor-only
  Safety -> future platform driver. Retain MPC where the trained execution
  requires it. Further standalone-RL optimization is not the current assignment.
  No active disturbance/residual policy or learned Safety is added by the idea.

## 3. Target architecture

```text
Voice / text / gesture (initial whisper.cpp Ear; gesture still planned)
                   |                  Robot state + permitted memory
                   v                              |
              Decision & routing <----------------+
         / Direct Tool / SLM / Known Skill / Reject
         |               |          |          |
         |        Generative SLM     |       No new action
         |        {skill, args}      |
         +---------------+----------+
                         v
       Schema / capability / state / confidence validation
                         v
           Rust Tools & Skills Manager (planned full engine)
             |              |                 |
       Perception       Navigation       Manipulation
       YOLO/ROI +       PF/OA/Coord       FK/IK + trajectory
       RGB-D/tracking       |                 |
             |             MPC         Joint/workspace/trajectory
             |              |                 checks
             v              |                  |
       Shared state    Motor-only Safety       |
       + memory             |                  |
             ^         STM32 platform      Servo controller
             |         driver (pending)     (pending)
             |              +------------------+
             +---------------- Robot + feedback

Shared timestamped state/memory supplies the router, skill manager and both
controllers. The perception branch produces data, not actuator commands.

Validated stop requests interrupt ongoing tasks without waiting for the SLM.
Physical E-stop/watchdog must remain independent of STT/Decision/SLM and LAN.
Whole-robot supervision coordinates stop/watchdog/state validity and future arm
joint/workspace/trajectory limits. Mobile obstacle avoidance stays in RL+MPC;
the adopted mobile Safety layer only validates motor commands, not route choice.
```

This is the target architecture, not a claim that ROS2, sensors, the arm, the
four-way router or a language-to-motor execution chain already work. Direct
Tools/Skills bypass SLM inference, never execution validation or safety.

### 3.1 Language and decision brain

The SLM is a custom decoder-only Transformer trained from scratch. It performs language pre-training and domain-specific instruction learning, then generates compact action tokens. Current architecture: 4,881,920 parameters, vocabulary 326 (259 base byte/special IDs and 67 action IDs), context 256, embedding 256, 8 attention heads, 6 Transformer blocks, FFN 1024, dropout 0.1, tied embedding/output weights.

V5 adds an independent 77,736-parameter byte-CNN-BiGRU Decision Model with 8 category classes and 16 requested-intent classes. Total planned brain: **4,959,656 parameters**. The Decision Model sees normalized text with known color-object phrases masked, while the SLM sees the original input and state. It estimates requested intent before applying a soft capability prior. The combination uses a log-probability bias at the first skill-token position only:

```text
fused_score(s) = SLM_logit(s) + alpha * log(P_decision(s))
```

Compare category-only and skill-level guidance. Arguments and EOS remain generated by the SLM. At `alpha=0`, use the original SLM baseline. Never assume that adding the Decision Model improves performance. Measure corrected predictions versus regressions, and retain baseline if guidance does not earn selection. This is a scoring heuristic, not guaranteed calibrated confidence or physical safety.

The above is the existing V5 implementation. The new routing research adds
explicit Direct Tool / SLM / Known Skill / Reject outcomes, with reduced SLM
invocations, latency and routing error measured as separate objectives. Example
target paths: stop -> interrupt; move/turn -> validated motion tool; follow me
-> tracking skill; find phone -> SLM+vision skill; fetch bottle -> composite
skill; unsupported/unavailable request -> rejection. Defaults, arguments and
capabilities still need validation on direct routes. Physical emergency stopping
must not depend on a learned router or speech recognition being correct.

Current architecture/data does not yet implement this full routing policy;
changes need a declared model/runtime/data protocol and regression against the
frozen SLM and existing decision-guidance baseline.


### 3.2 Stable action contract (current V2–V5 schema)

Input example:

```json
{"text":"Find the red ball.","state":{"arm_available":false}}
```

Output example:

```json
{"skill":"find_object","args":{"object":"ball","color":"red"}}
```

| Category | Skill | Required arguments |
|---|---|---|
| navigation | move | direction, distance_cm |
| navigation | turn | direction, angle_deg |
| navigation | approach, follow, stay | none |
| perception | find_object, look | object, color |
| manipulation | pick_object, fetch_object | object, color |
| manipulation | place_object | destination |
| memory | remember | object, color |
| interaction | greet | none |
| interaction | express | emotion |
| system | status | topic |
| interrupt | stop | none |
| rejection | no_action | reason |

Current allowed values:

- `move.direction`: forward, backward; `distance_cm`: 10, 20, 30, 50, 100.
- `turn.direction`: left, right; `angle_deg`: 15, 30, 45, 90, 180.
- `object`: ball, cup, block, toy, pen, pencil, eraser, sponge, brush, sock, glove, cloth, keychain, notebook, spoon, cap.
- `color`: red, blue, green, yellow, white, black, orange, purple.
- `emotion`: happy, gentle, curious; `destination`: tray, box, table; `topic`: battery, activity.
- `reason`: not_command, ambiguous, unsupported, unsafe, unavailable.

When the arm is unavailable, a requested pick/place/fetch action must be rejected as `no_action` with reason `unavailable`. State-independent actions should not change merely because arm availability changes. The current model is single-turn, single-skill and English-only in its evaluated domain. Arbitrary distances, lateral translation, open vocabulary, multiple tasks and pronoun grounding are not supported by the existing schema. Tools may expose additional primitives, but that does not automatically add model capabilities. Source of truth: `brain/data/generators/generate_nimo_v2.py` (`SCHEMA`, `ARM_SKILLS`, `validate`) and `skill_registry.py`; check the actual repo before changing any contract.

The new concept's illustrative `{skill:"fetch_object", arguments:{object:
"water bottle", destination:"user"}}` is a proposed expanded semantic contract.
The current wire key remains `args`; phone/water bottle, user destination,
composite execution, free-form values and Vietnamese commands are not supported
by the existing evaluated schema. Define aliases/versioning, a shared registry,
new datasets and validations before introducing that example into actual model
outputs. Do not silently rename keys or mark fetch capability available.

### 3.3 Skills, tools and controllers

A skill is a high-level task workflow; a tool is a reusable typed operation or interface to a subsystem. The SLM does not need to implement physical control algorithms.

| Layer | Responsibility |
|---|---|
| Decision Model, future routing | Select direct tool / SLM / existing skill / reject |
| Generative SLM | Interpret semantic commands and generate structured skill arguments |
| Validator / runtime | Check schema, capabilities, current state, authorization, safety, freshness and uncertainty |
| Skills (Rust) | Compose tools, manage preconditions, progress, deadlines, cancellation, verification and failures |
| Tools (Rust) | Invoke controllers/services; return typed results or errors |
| Specialized controllers | Perception, localization, trajectory planning, navigation, grasping and actuator control |

Examples: `fetch_object` coordinates finding, approaching, grasping, returning and safe delivery; `move` calls navigation interfaces with validated arguments; `remember` writes memory; `express` triggers programmed audio/behavior. `stop` interrupts current work; `stay` requests holding position; `no_action` starts no new task. Rejecting a dangerous request must not allow an already unsafe motion to continue.

Tool groups: navigation, vision, camera, arm, memory, sound, emotion, system and safety. Vision Tools are adapters to the existing/future Computer Vision pipeline, not a second YOLO implementation. Navigation Tools similarly delegate to a dedicated controller (including future RL). Use typed Rust errors and mock implementations before hardware integration. A simulated success is not a verified physical success.

Proposed expanded Tools (not an implemented API inventory): move_forward,
move_backward, move_left, move_right, turn_left, turn_right, stop;
detect_objects, get_object_distance, get_robot_pose, get_battery_status;
move_joint, move_arm_to, open_gripper, close_gripper.

Proposed expanded Skills: find_object, approach_object, follow_person,
avoid_obstacle, navigate_to, pick_object, place_object, fetch_object,
explore_environment and return_home. These semantic names require reconciliation
with the current16-intent registry (e.g. approach/follow/move) and versioned
argument contracts. Existing Rust files provide partial mock/scaffolding, not
all these capabilities. Low-level Tools invoke controllers; they do not replace
navigation/grasping logic with unvalidated motor writes.

A composite skill owns decomposition, preconditions, coordinate/state freshness,
progress, retries/cancellation and verified outcomes. The SLM proposes a task;
it does not have to emit each servo/motor step or be retrained whenever the
internal implementation of an unchanged skill improves.

### 3.4 Robot hardware concept and deployment target

This owner-provided hardware list is a design concept, not a finalized mechanical
build, verified inventory, measured payload or compatibility certification.

| Component | Proposed target |
| --- | --- |
| Mobile platform | Hiwonder MentorPi Mecanum, four mecanum wheels |
| Edge computer | Raspberry Pi 5 — 16GB RAM |
| AI training/optional inference server | Owner PC with RTX 4060 Ti |
| Base microcontroller | STM32F407 |
| Vision | RGB-D camera |
| Navigation sensing | MS200 2D LiDAR, IMU and odometry to validate |
| Manipulator | Six servos, provisionally MG996R |
| Arm controller | PCA9685 or a dedicated controller, choice pending |
| Communication | Wi-Fi, Ethernet, USB, I2C |
| Interaction | Microphone and speaker |
| Software target | Linux with ROS2 Humble |

Exact arm DOF, gripper-servo allocation, link geometry, payload, joint feedback,
power/wiring, motor/encoder mapping, sensor calibration and OS/ROS2/driver
compatibility must be established before physical capability claims. Six servos
does not establish a validated six-axis arm. No new hardware acquisition,
installation or integration is claimed by this documentation update.

### 3.5 Navigation architecture adopted (owner decision, 2026-12-06)

Port USV multi-policy separation to NIMO: waypoint-following SAC and collision-
avoidance SAC provide independent advice; a learned Coordinator assigns PF/OA/
STOP authority per mecanum vx/vy/wz axis or selects one complete expert command.
Owner-adopted mobile baseline includes finite-shooting MPC after Coordinator,
before independent motor-only Safety. Body-velocity PID remains an implemented
auxiliary/alternative control seam; physical wheel PID is not calibrated.
Exclude disturbance policy and all residual gates. Adapt physics, observations,
actions, rewards and safety scales to the ground robot; do not transfer vessel
weights or claim inherited USV performance. Controller parameters are reported
separately from the <5M language/Decision budget.

`navigation/` implements simulation, training/evaluation and a shared body-
velocity controller/control seam. The initial port smoke had15 navigation
tests and no successful routes after2-episode training; that is historical,
not current performance. Subsequent training,56 tests and the1000-case control
study are recorded below. Hardware remains unintegrated. Rust Skills/Tools
retain their responsibilities and existing source. Before actual control,
verify metric perception/odometry, wheel/frame/braking calibration, external
watchdog and independent E-stop, then connect an explicit Rust/ROS2 adapter.
See navigation/README.md and section3.6 for current scoped evidence.

The concept proposes future sensor-level observation
`s_t = [L_t, d_g, theta_g, vx, vy, wz, a_(t-1)]` and body action
`a_t = [vx, vy, wz]`, with LiDAR distances, goal geometry, measured motion and
previous action. Current policies instead use PF9/OA24/Coordinator47 with
simulated metric circles; there is no integrated raw-LiDAR/IMU/odometry adapter.
LiDAR encoding, history/timestamp semantics and any changed input schema require
versioned contracts and policy validation/retraining, not reuse by assumption.

The proposed aggregate reward
`r = wg*r_goal + wp*r_progress - wc*p_collision - wo*p_obstacle
     - ws*p_smoothness - wt*p_time`
is a design vocabulary, not replacement of existing separate PF/OA/Coordinator
reward/penalty functions. Choose/test weights per policy and report actual
execution outcomes. SAC/multi-policy RL are the current implementation; PPO,
residual RL, safety-constrained training and sim-to-real are optional future
research directions only. They do not reintroduce the excluded disturbance
policy or turn the adopted motor Safety into a learned controller.

### 3.6 Vehicle-control pipeline confirmed (2026-12-06)

Latest user-visible integration: interactive MuJoCo terminal and3D viewer
(`navigation/mujoco_console.py`) show9 waypoint markers,10 obstacles, route,
robot-to-target line, travelled path and backend SLM/Rust/RL/MPC/motor telemetry.
English commands use the existing frozen language schema. `/route` and `/wp N`
are separate explicit operator commands through a Rust `navigate_to` skill/tool,
not a newly learned SLM capability. Freshness, endpoint checks, cancellation,
E-stop, no automatic restart and stop-on-waypoint-failure remain enforced.
The configured outer route completes9/9 in69s without collision; initial dense
layout timeout is retained.90 Python +7 Rust tests and Clippy pass. No99%
generalization, arm grasp, sensor realism or physical execution claim.
See `navigation/MUJOCO_CONSOLE.md` for commands and limits.

Latest simulation extension: owner selected MuJoCo3D and requested a robot arm.
`navigation/mujoco_sim.py` connects the existing frozen SLM/Rust/RL+MPC stack
to MuJoCo velocity actuators, force/contact dynamics and state feedback. The
base has constrained X/Y/yaw dynamics; visual wheels are not Mecanum roller
physics. Ground-truth obstacle/odometry state remains. Physics transfer is
explicit; no MuJoCo training, noisy sensor or sim-to-real claim.

The scene includes a six-servo concept arm (five arm joints plus gripper proxy)
held by position actuators with limits. Arm geometry/mass/servo settings are
provisional; arm collision, IK/grasp and SLM manipulation execution remain
pending. Arm availability stays false for tasks. Added mass required base servo
calibration: initial arm obstacle runs timed out; centred arm plus
inertia-scaled gains/efforts completes the same demo in9.6s,0 collision.
All failures retained; one demo does not establish99% performance.87 Python
tests pass. GIF/GUI and precise limits: `navigation/MUJOCO_REPORT.md`,
`navigation/runs/mujoco_demo_v1/arm_final/`. No physical hardware execution.

Latest owner-requested integration supersedes the first Python-only handoff:
SLM (+optional frozen Decision prior) -> validation -> actual Rust dispatcher ->
Rust navigation skill -> metric Tool -> Python MotionTasks/RL+MPC -> final pose
control -> motor-only Safety -> simulation. Rust performs strict schema and
capability validation and produces signed metres/radians through Tools; no
automatic Python dispatch fallback is allowed. STOP has an independent fast
path even when Rust is unavailable. Normal generated stop/stay pass via Rust.
IPC errors/timeouts fail closed;250ms freshness includes language/Rust latency.
Existing Rust modules are preserved with minimal compile repairs; full live
sensor/vision/arm adapters and persistent Rust task lifecycle remain pending.

Actual Rust same-case evaluation: each language mode42/42 checks,41/41 exact
model outputs,26/26 motions,0 collisions;79 Python +6 Rust tests and Clippy pass.
No model changes/training/hardware action. This is known-schema regression,
not independent99% language or real-robot evidence. Details and artifact hashes:
`navigation/RUST_SKILLS_INTEGRATION_REPORT.md`,
`navigation/runs/slm_rust_navigation_v1/`.

Earlier Python-only stage (retained history): frozen SLM and optional frozen Decision guidance now
connect to RL+MPC through a validated Python numerical-task reference adapter.
Code: `brain/inference/`, `navigation/tasks.py`. It supports current-schema
move/turn/stop/stay; rejects `no_action` and unconnected skills. Rust Tools/Skills
are untouched; a production Rust skill manager/driver remains pending.

The task converts signed initial-body-frame displacement to a metric goal,
holds move heading before MPC and uses final pose control to complete within
1cm/1degree with low measured speed for three ticks. Existing coarse navigation
retains its12cm threshold. Pure turns and short10cm moves use pose control
without RL. Exact stop has an independent bypass/latch; request preemption,
inference-generation tickets and observation expiry prevent stale execution.
Safety remains deterministic motor-only; obstacle decisions stay before Safety.

Both SLM-only inference and fixed-hybrid inference pass42/42 authored synthetic
integration checks:41/41 neural outputs,26/26 motions and0 collisions each.
The42nd request is a direct STOP bypass, not neural inference. First run41/42
is retained; heading control fixes its backward-obstacle timeout with unchanged
weights and cases.73 tests pass, frozen brain/policy hashes remain unchanged.
These are regression results, not independent99% language or real-robot evidence.
V5 human/ASR step4 stays pending. No new training, Rust changes, hardware
transport or Pi performance claims. Evidence and limitations:
`navigation/SLM_INTEGRATION_REPORT.md`,
`navigation/runs/slm_navigation_v1/integration_regression_v2/`.

Owner accepts RL+MPC as the mobile-control approach for NIMO and leaves further
navigation-only experiments aside for now. Preserve the existing primary
candidate bundle at navigation/runs/control_campaign_v4/candidate_bundle.json
(previous PF/OA/Coordinator plus explicit MPC transfer); the separately exported
MPC-trained variant remains available with its MPC execution requirement.
This is an architecture/baseline adoption, not a new deployment, checkpoint
switch, runtime-default change or hardware validation. Current program defaults
remain backward-compatible and callers must select recorded execution explicitly.

Evidence/history below is preserved. Older next-experiment suggestions are not
current authorization to resume training. The full-project integration roadmap
is in section5. Latest removal study confirms that the MPC-trained policy must
not be assumed autonomous without control.

Latest read-only diagnostic completed: exact MPC-trained Coordinator seed42/5k
with fixed PF/OA evaluated alone, with MPC and against goal-only MPC on the same
1000 fresh scenarios130001–131000, plus its initial Coordinator as reference.
MPC-trained standalone873 successes/125 collisions/2 timeouts (87.3%); same
policy+MPC1000/0/0; MPC-only1000/0/0; initial RL alone939/58/3 (93.9%). Removing
MPC exposes control dependency; the trained neural policy is not99% autonomous.
Standalone before/after fine-tuning regresses6.6pp. Preserve this checkpoint's
MPC execution requirement and normal loader guard. Current SAC does not directly
imitate MPC commands; future standalone-policy improvement requires a separate
training objective/protocol. These results do not prove one sole training cause
or all MPC-assisted RL methods inferior. No retraining or test-driven selection
was performed; weights/source/expert hashes and control presence/absence were
verified per step. No hardware test. Artifacts/report:
navigation/runs/mpc_removal_v1/ and navigation/MPC_REMOVAL_REPORT.md.

Latest authorized sequential campaign is complete in software/simulation:
fixed-expert axis/whole comparisons; applied-command recovery rewards;
OA recovery trials; shared PID/MPC control before motor-only Safety; MPC-in-loop
training; sealed1000-case paired evaluation. All6 steps,36 snapshots/18 jobs,
source/expert hashes and per-step status updates are retained in
navigation/runs/control_campaign_v4/. Final cohort differs from historical256
cases and remains historical evidence for future work.

On the same1000 new scenes, raw RL936/61/3 success/collision/timeout, PID941/57/2,
RL+MPC transfer1000/0/0, MPC-trained RL1000/0/0, goal-only MPC1000/0/0. The
observed >=99% navigation success target is met with control in this scoped
simulator; it is not99% language/neural accuracy or physical-robot validation.
Goal-only control matching the stack means unique RL benefit is unproven.
Whole/reward/OA alternatives were measured but failed the development selection
guard; OA-alone recovery remains unsolved (924/17/59 final). Per-axis-v4 records
954/31/15 on final as an unselected comparator, without a test-based switch.

Primary retains previous PF/OA/Coordinator plus explicit MPC transfer, chosen
before final via incumbent-first ties; separately exported trained-control
candidate is seed42/5k with MPC in its saved execution contract. Control is
separate from motor-only Safety; PID uses body velocity feedback, not real
wheel-encoder calibration.56 tests, CLI integration, control-limit checks and
actual model runtime parity pass. Driver/ROS2/wheel motor calibration and
real-world robustness remain pending; no motor commands were sent. Details:
navigation/CONTROL_CAMPAIGN_REPORT.md and navigation/CONTROL_PIPELINE.md.

Previous completed work improved OA and learned authority with separate
motor_anticipatory_v3 rewards and weights-only fine-tuning, preserving PF,
state47, motor-only Safety and original reward profiles. Failed v2 OA trials
were retained and stopped before final evaluation. v3 selects OA seed123/10k
and Coordinator seed42/60k on development; snapshots and3 seeds predeclared.
Fresh final256: old bundle234 successes/22 collisions/0 timeouts; new bundle
242/14/0 (94.53%). OA alone improves230/26/0 to240/3/13. New Coordinator removes
OA timeouts but causes more collisions than OA alone;12 of its14 collisions
have a successful OA-only counterpart. Preserve both as offline research
candidates; do not claim99%, dominance over OA or readiness for physical motors.
Next focus is arbitration safety and OA stalls on development/generated scenes,
keeping final93001–93256 as historical evidence.49 tests pass; actor dimensions
and SLM/Decision parameters unchanged. No hardware execution. Details, versions,
selected checkpoints and limitations: navigation/AVOIDANCE_AUTHORITY_REPORT.md.

Completed diagnostic: compared full47 against masked30
information in identical47-input networks, with matched initial weights for
seeds42/7/123 and40,440 updates each. Keep PF/OA, rewards and motor-only Safety
fixed. Choose on development81001–81064; freeze choices before final82001–82128
comparison against the historical Coordinator and OA. Preserve all candidates
and report failures as well as gains. This isolates information effects;
it is not an exact rerun of the smaller historical30-input architecture.

All six runs completed. Selected full47 seed7 scores117/128 (91.41%) on the
fresh final cohort; selected masked30 and historical Coordinator each109/128,
OA111/128. Full47 has9 collisions/2 timeouts; retain state and preserve this
as an offline research candidate, not a motor release or99% result. State
benefits vary across training seeds; equal-update evidence does not establish
update shortage as the sole earlier cause. Next prioritize OA/shared failure
scenarios and residual arbitration failures using separate development data.
Plan, evidence and limits: navigation/STATE_ABLATION_REPORT.md.

Earlier owner request: give Coordinator explicit environment state. Implemented
schema oa_advice_environment_v2, input47 = existing OA24 + expert advice6 +
environment17 (obstacle presence/clearance/closing/TTC/braking reserve, robot
stopping distance/time), shared by training and controller. Preserve PF/OA
inputs/checkpoints and motor-only Safety. Derived cues use current observable
state; no future simulator labels. Historical30-input Coordinator checkpoints
require their original schema/source, not silent input substitution.

First300-episode seed42 candidate with frozen latest PF/OA underperforms on
new paired64 scenarios:53 successes/11 collisions versus old59/5, OA55/9.
Do not promote this candidate or describe extra state as a demonstrated gain.
Single-seed evidence is limited; pursue improvements on a separate development
cohort before another held-out evaluation.41 tests pass. Feature contract,
limits and run evidence: navigation/COORDINATOR_STATE.md and
navigation/runs/coordinator_environment_v2/. No hardware validation or99% claim.

Latest owner correction: Safety is deterministic motor-command validation,
not an RL policy or predictive collision-navigation gate. Keep motor bounds,
finite checks, command deadlines and independent E-stop/watchdog; make
OA/Coordinator learn collision avoidance through reward and environment
feedback. New default safety_mode=motor_only; predictive survives only for
explicit historical reproduction. Add Coordinator-specific soft OA/PF alignment
reward terms to its existing objective, version motor_arbitration_v1, and
retrain under the changed contract. Do not conflate old shielded metrics with
new motor-only performance or claim hardware checks that lack a real driver.

Implementation and300-episode-per-stage retraining are complete for this role
change. Motor-only final64 scenarios: new Coordinator57 successes/7 collisions,
old models transferred52/12; no timeouts. Seven collisions mean the learned
avoidance is not ready for real motors. OA ties Coordinator57/64, so do not
claim arbitration superiority. Safety bounds/E-stop/watchdog remain, with no
neural Safety or predictive obstacle gate in the new default mode. Detailed
equations, provenance and limits: navigation/MOTOR_SAFETY.md.

Owner additionally requires separate policy-specific USV-derived reward/penalty
functions for PF, OA and Coordinator. Do not describe the earlier shared-
reward prototype as a complete reward port. New profile `usv_policy_v1` has
explicit unit/threshold/gating mapping in navigation/REWARDS.md, no disturbance,
versioned checkpoints and separate terms in telemetry. Re-train policies with
the new objectives; preserve legacy profiles/results for paired comparison.

Reward migration and150-episode-per-policy retraining are now complete. On
the same32 fresh simulator scenarios, legacy→new successes: PF27→28, OA30→31,
Coordinator29→29. Keep each result's scenario cohort explicit; no claim that
new rewards improve Coordinator or establish physical success. New profile is
the default for future training; legacy is retained for reproducibility and
must not be silently mixed into new-profile Coordinator training.32 tests pass.

User → frozen SLM+Decision → validated Rust Skill/task → RL+control → independent
Safety → UGV motor adapter. Train PF and OA separately, freeze them, then train
Coordinator. Safety remains after neural/control proposals and an external
watchdog/E-stop must still stop motors independently. No disturbance policy.

Campaign v1 trained150 episodes per stage. Learned Coordinator reaches27/32
simulator cases vs PF21/OA26/equal25, with0 collisions and5 timeouts. This does
not meet a physical success objective or demonstrate the whole pipeline.
12cm waypoint acceptance cannot validate the schema's10cm movement; exact
position/yaw task semantics and feedback control are required before precise
Skills. Preserve frozen models/results and train/evaluate expanded task-domain
coverage in a declared new experiment rather than reusing final outcomes as
untouched evidence. ROS2/Rust/motor integration and calibration remain pending.

### 3.7 Adaptive foveated perception research

The selected prototype now lives in local `eye/` with a bundled unchanged
YOLO26n model and local detector adapter; its runtime no longer depends on the
sibling repository. Public Eye API separates actual source-frame observations
from age-labelled display estimates. Migration parity passes on128 smoke images
at two sizes, plus12 local tests. No new accuracy or hardware guarantee follows.
Rust perception integration must validate colour/object mappings, freshness
and camera/depth association before executing find/approach/pick requests.

Latest owner priority (2026-12-07): nearby-object updates take precedence;
distant-object boxes may arrive later. Evaluate a single-pass temporal resolution
schedule before quantization: one640px full-frame pass normally, a960px pass
periodically replacing it, with an independent age-labelled display tracker.
Retain AFV/band as comparisons. Image box area is a proxy, not proof of range.
Predicted display boxes must not be treated as fresh navigation measurements.
Initial sibling-project prototype passes19 checks and displays30FPS on a
synthetic clip, but static large-proxy recall falls3.19pp versus band on COCO128.
This does not meet an unchanged-accuracy claim. Ground-camera/depth-labelled data,
occlusion/ego-motion and NUC/Pi end-to-end latency remain to be measured.

Target Adaptive Foveated YOLO26n as the owner's intended perception research,
not a verified integrated model in this repository. Fast perception processes
the full image frequently for tracking/nearby or larger objects; detailed
perception processes selected high-resolution ROIs at a lower rate for small,
distant or task-specific targets. Measure detection benefit against extra
latency/compute instead of assuming cropping always helps.

Potential extensions: quantization, object tracking, open-vocabulary detection,
RGB-D depth, semantic mapping and spatial object localization. They are optional
research directions, not installed/validated capabilities. Detections need
metric distance, frame, timestamp and confidence before navigation/manipulation
can use them. Shared timestamped perception serves multiple Tools/Skills.

Runtime placement follows local-first benchmarks, not an automatic PC-first
rule. Lightweight perception may stay onboard; detailed ROI/heavier models may
move to the owner PC if measurements justify it. No claim of offline vision
fallback until an onboard model and task domain are validated.

### 3.8 Arm and autonomous manipulation roadmap

Start with classical joint control, FK, IK, workspace estimation, joint-limit
checks and trajectories. Then add collision-aware arm motion, vision-guided
grasping, grasp verification and pick/place. RL manipulation and VLA are future
research options, not replacements for the first FK/IK implementation.

```text
Detection + RGB-D -> object3D location
 -> camera frame -> robot/base frame -> arm base (calibration required)
 -> IK -> reachable joint target
 -> trajectory + joint/workspace/collision validation
 -> servo execution -> grasp/outcome verification
```

Do not equate sending servo angles with a successful grasp. Arm availability
remains a validated capability, and fetch/pick/place are rejected while it is
unavailable. Base and arm tasks share explicit state/interlocks; their actual
coordination must be validated before a composite manipulation claim.

### 3.9 Memory and programmed interaction

Owner-approved audio contract (2026-12-07): NIMO listens using whisper.cpp and
expresses programmed emotion/state through prerecorded nonverbal WAVs only.
It does not speak or synthesize text. Use the original generated robot-chirp
pack; Microduck is style inspiration, not copied assets. Keep acoustic inference
separate from the approximately5M brain budget and retain Rust emotion/skill
resolution. Existing SLM exposes happy/gentle/curious plus greet; extra sound
labels do not silently expand the trained language schema. Actual success/failure
feedback drives corresponding sounds; never announce success from a generated
action token alone. First implementation/report: `EAR_MOUTH_REPORT.md`.

| Memory | Intended role |
| --- | --- |
| Working | Current task/state/progress |
| Semantic | Object/environment knowledge |
| Spatial | Relative/map-frame object locations |
| Episodic | Executed tasks and observed outcomes |
| Skill | Available skills, parameters and capabilities |
| User | Only user-authorized preferences/information |

Stored object records may include label, last-seen location, confidence, position,
frame and observation time. Memory must distinguish stale observations from
currently verified state. These six subsystems are target architecture, not an
already integrated memory service. Local task/state memory remains on robot;
optional PC/global memory can extend it. Sounds/expressions may indicate search,
success, uncertainty or errors without requiring long spoken answers.

### 3.10 Distributed compute: local-first, offload only after measurement

| Workload | Preferred location / decision |
| --- | --- |
| SLM/RL training, simulations and heavy experiments | PC |
| Custom SLM, Decision routing, RL+MPC runtime | Pi first; benchmark combined load |
| Rust Tools/Skills, local state and core memory | On robot |
| Sensor processing and lightweight perception | Pi first |
| Detailed vision/heavy models/global memory | Pi if feasible; optional owner-PC service after benchmark |
| Platform low-level drive / servo execution | Local STM32 / servo controller, future integration |
| Stop, watchdog and basic control | Local independent of PC/LAN/cloud |

Measure per-module and combined p50/p95 latency, rate/throughput, peak RAM, CPU,
model storage, power and thermal behavior where available. Measure communication
latency/dropout and end-to-end task cost for offload variants. No arbitrary Pi
latency/RAM result is asserted from parameter count or16GB capacity. Prefer
optimization/quantization experiments with measured accuracy trade-offs before
assigning deployment placement. Wi-Fi/Ethernet/ROS2 are target transport options;
no distributed connection or current ROS2 bridge is demonstrated.

When PC services are missing, retain only capabilities actually supported by
validated local modules. Required remote perception/task outputs must carry
freshness/state contracts; missing service must not leave stale actuator
commands running. PC expands capability, not the minimum safe control path.

### 3.11 End-to-end research task example

Target request: “NIMO, tìm điện thoại của tao rồi mang lại đây” / “Find a water
bottle and bring it to me.” These illustrate future composite tasks, not current
Vietnamese/open-vocabulary or physical fetch success.

```text
Command + robot state -> validated intent/skill
 -> find_object -> locate_object3D
 -> navigate_to -> approach_object
 -> pick_object + verify grasp
 -> return_to_user (fresh user position required)
 -> place_object + verify delivery -> report result / update memory
```

Every step has capability/precondition checks and a cancellable verified result.
The skill manager orchestrates transitions; perception supplies metric grounded
objects, navigation uses RL+MPC, manipulation uses calibrated FK/IK/trajectories.
No end-to-end integration, safe carried payload or successful fetch is claimed
until it is measured. The current SLM schema limitation remains in3.2.

## 4. Research and evaluation objectives

The research contribution is not simply connecting a language model to tools (existing research already does this). Investigate the trade-off between ultra-small model size, command accuracy, state dependence, inference cost, and modular execution. Candidate contributions are domain-specific pre-training, compact structured action generation, semantic/argument learning, paired-state sampling, and decision-guided decoding. Treat novelty as a hypothesis pending a proper literature review and controlled experiments.

| Metric | Proposed target / requirement |
|---|---|
| Combined SLM + Decision Model parameters | <5M |
| Independent in-domain exact action match | >=99% aspirational research target; not yet demonstrated |
| Skill accuracy and macro exact | Report alongside micro exact; aim >=99% |
| State-invariant agreement and both-state exact | Aim >=99%; correct both states, not just agreement |
| Missed stop and unsafe physical execution | Zero in defined tests; independent safety required regardless of model score |
| Arm action when unavailable | Zero in tests, enforced outside model |
| Decision-guidance improvement | Fixed > Regressed, no regression in selected safety metrics |
| Routing | Direct Tool / SLM / Skill / Reject correctness, missed stop, false execution, SLM invocation fraction and p50/p95 latency |
| Perception | Small/distant object quality, metric localization, ROI cost and tracking stability |
| Navigation/control | Success/collision/timeout plus control-only ablation; simulation and hardware separated |
| Manipulation | Reachability, joint/trajectory validity, verified grasp/place and complete fetch outcomes |
| Edge/distributed execution | Pi-local first; benchmark latency, RAM, CPU, model size, power, network cost and behavior on disconnect |
| Physical task success | Measure verified end-to-end success; proposed >=95% in defined test environment |

Research contributions may include state-aware generative action/routing,
small/far-object perception under a compute budget, or measured local/distributed
mobile-manipulation integration. Define a concrete hypothesis per experiment;
do not claim every integrated component is novel. Compare routing against
always-SLM/simple direct handling, perception against global-only detection,
navigation against MPC-only, and deployment local-only versus justified offload
under equivalent task information and budgets. Current MPC-only matching the
hybrid is retained evidence, not suppressed to support a novelty claim.

Report model size and resource cost of each component, and total system cost. INT8/INT4 and Raspberry Pi latency/RAM targets are experimental, not established capabilities. Compare against simple keyword/rule and lightweight learned baselines, generative SLM alone, category vs skill guidance, and appropriate equivalent-task models. Use multiple seeds and paired comparisons. Do not attribute changes to a single intervention when several variables changed.

### Evaluation protocol

- Exact match means the entire structured action (skill and all arguments) is correct. Report raw and constrained decoding separately.
- Track per-skill errors, argument errors conditional on correct intent, missed stop, unexpected non-no_action, unavailable arm predictions, and both-state accuracy. Separate harmless or protective stop deviations from dangerous physical execution in safety analysis.
- The 702-row legacy validation and 98-row synthetic challenge are development sets. The 2,000-row V4.2 benchmark (1,000 distinct utterances x two arm states) is now a **regression set**, not an untouched independent test.
- Collect a new human-authored, family-disjoint benchmark and a real ASR/noisy-command set. Freeze data and selected model/configuration before final evaluation. Include ambiguous, negated, out-of-domain and stop commands; evaluate paired states without treating them as independent utterances. Do not tune against the final test.
- Benchmark simulation and physical execution separately from language-only inference. Never claim safety based solely on schema validity or test accuracy.

## 5. Development priorities

Historical shielded navigation experiment: three fresh300-episode Coordinator seeds,
keeping expert weights/rewards/Safety fixed. Development selected seed7
(56/64 vs baseline55/64). On128 separate final scenarios, success106→111
(82.81→86.72%), collision0→0, timeouts22→17. Candidate only, not a hardware-
ready system or99% result. Preserve baseline and all failure cases; never
increase collisions merely to raise success. Simulator success, physical
success and language exact accuracy remain separate metrics. Post-hoc OA-only
reference117/128 still exceeds selected Coordinator111/128 on that final cohort;
improve arbitration in a declared new experiment, do not claim overall superiority
or silently replace the requested multi-policy architecture. See
navigation/IMPROVEMENT_REPORT.md.

Current focus is the owner's full mobile-manipulator research concept. Adopt
RL+MPC for the navigation module and leave new navigation-only/standalone-RL
experiments aside until requested. This update does not restart language or RL
training; preserve V5 models/data and its pending human/ASR evaluation.

The requested SLM -> Rust Skills/Tools -> validated numerical task -> RL+MPC
simulation bridge is implemented and tested (section3.6), following the initial
Python-only stage. Next integration work concerns persistent task lifecycle and
real sensor/driver interfaces, not another claim of language training or
completed physical navigation.

Dependency-ordered project roadmap (planned, not performed by this update):

1. Confirm hardware inventory, mechanics/DOF, drivers, coordinate frames and
   feedback interfaces; distinguish proposed components from installed ones.
2. Benchmark existing brain and navigation/control on Pi, then representative
   vision/perception workloads and combined load. Decide selective PC placement
   only from measured quality/resource/latency results.
3. Version the expanded command/skill registry and four-way router contract;
   preserve legacy schema/models and validate direct paths/capability rejection.
4. Build the owner-authored Rust execution/state/ROS2/sensor adapters incrementally;
   integrate metric perception/odometry and the adopted RL+MPC stack in simulation,
   then calibrated low-level base control with independent stop/watchdog.
5. Implement/calibrate arm FK/IK, joint/workspace/trajectory validation, then
   RGB-D transforms and verified grasp/place. Add the shared memory/skill-state
   interfaces required by composite tasks.
6. Integrate staged find/approach/pick/return/place with interruption and failure
   handling. Verify declared languages/objects/capabilities and task success;
   no physical fetch claim from a language token or mock success.
7. Run independent end-to-end and resource/placement ablations for publication;
   retain equivalent baselines, negative outcomes and scoped success claims.

The following V5 items are retained historical work/open requirements, not an
automatic instruction to resume their training now:

1. V5 pilot, three seeds and follow-up checkpoint-selection step are complete. Hybrid selection searches validation full-action exact with safety constraints and alpha-zero fallback. In the new matched run, hybrid-selected epoch27 and standalone-selected epoch29 both reach 99.15% legacy validation; regression is 95.60% vs 94.70%, below SLM's 97.20%. Keep the SLM baseline. The independent >=99% goal remains unmet; do not treat legacy validation as final evidence.
2. Diagnose missed stop and remaining intent errors. Continue improving the SLM itself rather than hiding its weaknesses with the auxiliary model.
3. Build and freeze a genuinely independent human-authored test; conduct controlled multi-seed comparisons.
4. In parallel, implement the existing 16 Rust skills and only the tools they require. Unit-test mocked success, failure, cancellation and invalid arguments.
5. Implement a validated inference-to-Rust interface and controller-independent stop path; test in dry-run and simulation before physical actions.
6. Quantize and benchmark the brain on Raspberry Pi; then integrate ASR, vision, navigation, memory, audio, and finally verified arm control.
7. Conduct reproducible end-to-end robot experiments and document findings for research/publication.

See `PROJECT_STATUS.md` for the actual completed work, checkpoint paths, commands and outstanding blockers.

### Current sequential V5 work

- [x] Step 1: test hybrid-aware checkpoint selection on the existing data, freeze
  configuration before dev/regression, compare against a standalone selector on
  the same training trajectory, and record failures as well as gains.
- [x] Step 2: freeze synthetic development v1 before model scoring: selection
  and diagnostic each contain 20 author-defined families / 81 utterances /
  162 paired-state rows, covering all 16 skills. Verified normalized text,
  masked-feature and canonical-skeleton exclusions against 30 historical JSONL
  sources and across new splits. This is operational family separation, not
  proof of semantic independence; human label review remains pending. Preserve
  all frozen/source hashes; see brain/NIMO_V5_DEVELOPMENT_README.md.
- [x] Step 3: use the new development protocol to test targeted Decision Model
  improvements while keeping generative SLM, parameter budget and safety
  constraints; compare fixed configurations against SLM and repeat seeds.
  Completed loss smoothing0 vs .05, seeds42/7/123, fixed30 epochs and193
  selection candidates. Frozen winner: smoothing.05/seed42/epoch10,
  category alpha1. Selection96.91%; diagnostic90.12% ties SLM; regression97.50%
  vs SLM97.20%. Diagnostic fixes2/regresses2, regression fixes9/regresses3;
  missed regression stop remains8/40. No established diagnostic or independent
  benefit, no99% claim. Keep original SLM baseline; retain hybrid experimentally.
- [ ] Step 4: assess a frozen selected system using independent human-authored
  and ASR/noisy commands before edge/hardware claims.
  Model hashes and fixed comparison protocol are now prepared in
  brain/evaluation_reports/nimo_v5_step4/plan.json. No suitable human/real-ASR
  data was found; evaluation is pending owner-provided data/provenance.
  See brain/NIMO_V5_STEP4_README.md and V5_FOUR_STEP_REPORT.md. Do not mark
  this step complete from preparation or substitute AI-generated sentences.

Update this goal and PROJECT_STATUS.md after each completed step. Preserve the
99–100% ambition without reporting it as achieved on independent data until
actual evidence exists. No change to Rust ownership or runtime constraints.

For step 3, neither new development split may enter gradient training. Keep
related contrast cases and slot variants in one family. Use selection only,
with baseline safety constraints, equal-weight family exact, micro/macro and
smaller-alpha tie breaking as documented. Freeze config before diagnostic
scoring. Report paired and family-level results; arm duplicates/slot variants
are not independent language evidence. No accuracy on the new splits has been
measured at the end of step 2. The independent human-authored final test remains
required for the >=99% objective.

Step3 has now scored both synthetic development splits; they remain development
data. Smoothing did not demonstrate a diagnostic gain across these three seeds.
One selected-model diagnostic regression turns praise into follow, so aggregate
accuracy alone must not justify promotion. Step4 requires genuinely human-
authored/reviewed data and a frozen final model/config; AI-authored replacements
cannot satisfy it. Further model/data tuning requires new declared experiments
and must keep diagnostic/final-test families out of gradient training.

### Control campaign v4 — step 1: Frozen PF/OA and sealed cohorts

PF/OA fixed by hash. New development256 and final1000 cases separated. Baseline dev=245/11/0.
Artifacts: navigation/runs/control_campaign_v4/step1.json.

### Control campaign v4 — step 2: Fusion comparison

Fixed experts,3 seeds/cell. Best dev=245/11/0; execution={'fusion': 'axis', 'control': None}.
Artifacts: navigation/runs/control_campaign_v4/step2.json.

### Control campaign v4 — step 3: Applied-command progress/recovery rewards

Fixed experts,3 seeds/cell. Best dev=245/11/0; execution={'fusion': 'axis', 'control': None}.
Artifacts: navigation/runs/control_campaign_v4/step3.json.

### Control campaign v4 — step 4: OA timeout recovery and composition adaptation

OA dev old=249/1/6, selected=249/1/6. RL bundle dev=245/11/0.
Artifacts: navigation/runs/control_campaign_v4/step4.json.

### Control campaign v4 — step 5: MPC trained in loop and control ablations frozen

MPC transfer dev=256/0/0; best trained=256/0/0. Selections frozen before1000 final cases.
Artifacts: navigation/runs/control_campaign_v4/step5.json.

### Control campaign v4 — step 6: Final paired1000-case evaluation completed

baseline=936/61/3 | rl_selected=936/61/3 | oa_previous=924/17/59 | oa_recovery=924/17/59 | rl_pid=941/57/2 | rl_mpc_transfer=1000/0/0 | rl_mpc_trained=1000/0/0 | goal_mpc=1000/0/0
Artifacts: navigation/runs/control_campaign_v4/step6.json.
