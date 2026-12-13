# NIMO — Project Status

**Last updated:** 2026-12-12 KST  
**Repository:** `local_llm_assistant`  
**Current phase:** Resident Ear/SLM/CV remains installed on Pi. New PC-only fetch/arm reference prototype verifies known-map A*→actual Rust waypoint→frozen RL/MPC, provisional FK/position-only IK and guarded mission states. Physical arm identity/calibration, live object grounding and real grasp/delivery remain unavailable.  
**Primary generative baseline:** `brain/checkpoints/nimo_v43_js00/best.pt` (epoch 20).

Read `GOAL.md` first for project constraints, target architecture and current action schema. This document records evidence and next actions, not promises of future results.

## Latest: fetch/arm reference development started (2026-12-12)

Owner authorized development of finding a yellow box, navigating, grasping and
returning; physical arm estimated5–6 servos **including gripper**, not verified
positioning DOF. Read-only MentorPi description search found base models but
no identified/calibrated arm. Prior navigation/arm development pause is lifted
for this requested reference work; physical actuation is not enabled.

Added known-circle-map A*, reference search→approach→grasp→return→place
mission states, frame-aware FK/position-only IK and rate-bounded joint
candidates from the existing provisional5-joint+gripper MuJoCo model. Default
demo uses actual Rust waypoint dispatch and frozen PF/OA/Coordinator+MPC to
reach approach, then stops waiting for a verified arm backend. Explicit mock
mode completes the return/delivery lifecycle:322 numerical base ticks including
135 real policy/MPC ticks, no numerical base collision in one static layout,
minimum footprint clearance8.06cm, return XY error9.59mm. These are not physical
success/accuracy measurements.46 PC checks pass.

A native Rust float roundtrip exposed a one-ULP waypoint mismatch. The Python
adapter permits≤1e-12m serialization noise, still rejects changed goals; Rust
source and all weights remain unchanged. Failed fixture/serialization trials
are retained. No Pi deployment or servo/motor commands.

**Limits:** oracle object/colour/world pose, mock grasp/place acknowledgements,
no arm collision/contact/orientation or payload validation, no real colour/depth
grounding/SLAM/exploration. `box` exists only in a separate versioned research
operator request; frozen SLM schema/arm availability stay unchanged. No arm RL
training; FK/IK/calibration is the baseline before learning corrections. Full
Ear+SLM+CV+RL/MPC load remains unmeasured.

[Development guide](navigation/FETCH_DEVELOPMENT.md),
[results](navigation/runs/fetch_v1/REPORT.md),
[verification](navigation/runs/fetch_v1/verification.json).

## Previous: resident robot audio/CV runtime installed (2026-12-12)

Completed the previous pending integration step. Updated desktop client
`--robot` selects `~/nimo/audio`: persistent SDK/190.18MB Ear, one disposable
silent native warmup, frozen SLM loaded before ready, then models kept resident
for the session. SLM waits without inference while Ear listens/transcribes;
Ear→early transcript→conservative parser→SLM uses the existing guards. CV640
continues separately,960 waits until one second idle. One headless measurement
worker/ROS reader is supervised and cleaned up at disconnect; this does not
start a display viewer or boot service. No default motor connection.

Final installed source: **92/92 unchanged transcripts**, median
1.51s/p952.51s/max2.73s;
0/92 text events>3s. Full guarded reply p953.37s,
max3.68s, 15/92>3s. CV3.94Hz.
Timings include SSH but start after the WAV exists. Actual desktop robot CLI
also passes with an owner clip. No new WER/CER or general accuracy claim.

Ear/SLM CPU while waiting: 0.00s over
2.00s, resident parent PSS462MiB.
One post-request parent+CV snapshot: 900MiB PSS,
12.48GiB host available, no swap. This is not a peak.
58 PC and39 installed-Pi checks pass. The first installed no-warmup run had
five text outliers, worst24.84s; all evidence retained. Final startup warmup
and flushed installation writeback remove those large outliers in this pass;
initial readiness takes14.71s once per session.

**Still open:** camera age p95465ms,
764/875 observations>250ms, so physical
freshness acceptance still fails. No timestamp/TTL/weights/SLM budget changes
or further quantization. Microphone test deferred explicitly by owner; no
physical motor test. SD has only134MiB free.

Production source and the explicit `~/nimo/audio` launcher are now installed;
generic Whisper launcher and frozen model identities are preserved. Rollback
backups exist for both integration and warmup. [Full report](ear/runs/runtime_integration_20261212/REPORT.md),
[verification](ear/runs/runtime_integration_20261212/verification.json),
[updated client guide](ear/WINDOWS_AUDIO.md).

## Previous: three-module load on real camera (2026-12-12)

The owner requested measurement of Ear, SLM and CV together, then sequential
scheduling or further CV quantization if needed. Actual target identifies as
**Pi5 Model B Rev1.1 /16GB**. Each completed profile processes92 recorded3–10s
requests with read-only live640×480 camera input,640/960 detector scheduling
and optical-flow display. Timing starts after the WAV is available.

| Policy | ASR/text p95 | Full guarded reply p95 | CV inference |
|---|---:|---:|---:|
| Three compute stages continuously active |3.52s ASR|4.54s|2.04Hz|
| Ear→SLM, full640/960 CV alongside |2.56s ASR|3.38s|2.67Hz|
| Selected: Ear→early text→SLM, defer960 during voice |2.44s visible text|3.30s|3.90Hz|

Selected profile: **92/92 transcript events≤3s**, median1.49s/max2.72s;
complete replies median2.02s/max3.73s, **16/92 exceed3s**. CV-only baseline
3.98Hz, so selected scheduling retains98% of detector throughput. CPU average
93→82%; tracked AI peak summed PSS~898MiB, at least12.51GiB host memory
available and zero swap. Memory fits; CPU contention explains the slowdown.
All92 transcripts match the standalone outputs; this checks load stability,
not a new accuracy score. Six owner clips over actual SSH with live CV emit
text in0.87–1.40s; two legacy protocol compatibility checks also pass.

Source changes prepare the frozen SLM before streaming-server readiness,
negotiate an early transcript event on both SSH ends, and expose optional
`Eye(high_allowed=...)` gating. The benchmark coordinator defers960 until the
voice job ends;640 continues and overdue960 resumes afterward. **Separate
stock CLI processes are not automatically coordinated**: the callback needs a
shared coordinator/event. Updated source is in workspace/isolated Pi staging;
production services/defaults are unchanged. Same190.18MB Ear and3.30MB mixed
INT8 detector, no further quantization or model replacement. Deferring960
can delay refresh of far/small objects; original stamps and TTLs stay intact.

**Physical CV acceptance fails:** observation age p95~580ms;702/714 delivered
observations exceed the existing250ms gate. Do not equate3.90Hz with fresh
physical observations. No motor commands or mic-to-reply timing were tested.
56 Ear/brain +14 Eye checks pass on PC;27 affected checks also pass on Pi.
Startup camera/socket and initial test-environment failures are retained in
artifacts; successful timing profiles synchronize camera readiness first.

[Full report and artifacts](ear/runs/triple_load_20261212/REPORT.md),
[machine-readable metrics](ear/runs/triple_load_20261212/summary.json).
Next: wire the tested shared scheduling policy into a chosen production
launcher, measure microphone/transport timing, and reduce camera observation
age below the unchanged250ms acceptance gate before physical use.

## Previous: improve the fast streaming Ear (2026-12-12)

The owner asked to improve the fast recognizer rather than keep increasing model
size. `ear.zipformer` now uses1.0s final zero padding and modified beam search
with at most4 active paths, CPU1 and the same190,180,941-byte model assets.
Explicit model type matches verified ONNX metadata and avoids redundant loader
detection. No extra weights, training, hotwords or transcript replacements.
The old route clipped final subwords (`republic` in development; a separate
fresh recording's `autobiography` also loses its final letter before the fix).

- **Fresh comparison:**40 dev-clean recordings/20 speakers/243.32s/714
  normalized words, fixed before outputs and speaker-disjoint from prior
  test-clean tuning. Old streaming **WER1.26%/CER0.50%,9/18 edits**;
  corrected **1.12%/0.47%,8/17**; native Small Q5 **2.24%/0.83%,16/30**.
  Native Small FP16 control **2.24%/0.74%,16/27**; same adapter/context rule.
  Processing32.43/36.83/248.66/488.05s respectively. The improvement versus old
  streaming is just one word/character; bootstrap includes zero at the95%
  upper bound. Old streaming already beats Small Q5 here, so the full gap is
  not caused by this fix. Clean reading results are not general conversation.
- **Owner file:**82.90s in **11.31s** versus old streaming10.43s in this paired
  pass. No owner reference/WER/CER. Current native parent peak~340.5MiB,
  ~8.6MiB more than old streaming; observed cold load1.31s versus2.22s is
  a single observation, not p95.
- **Eye1+Ear1:**112.005s chapter in **23.98s**, RTF0.214; owner18.38s;
  Eye **5.13Hz/p95221ms**, average ASR~0.98 CPU cores.640 fixtures, no
  camera/render/960/SLM or physical deadline claim. Same owner hypothesis
  standalone and under Eye load. Vision weights and sensor limits unchanged.
- **Actual API regression:** two complete short voice requests still plan
  forward50cm/backward50cm; negation, condition, correction and history clips
  refuse. First2.47s includes SLM initialization; later backward0.99s.
  All six are plan-only with no motor backend.51 relevant tests pass.
- **Protocol:** the candidate was frozen on prior24 development recordings;
  no changes after fresh40. All requests/errors are retained and scored with
  the same normalizer. More general conversation/noise/owner-accent data is
  still needed. Scratch CTC stays paused; frozen SLM/Decision/Rust unchanged.

[Full evidence and scope](ear/runs/streaming_accuracy_20261212/REPORT.md),
[fresh scores](ear/runs/streaming_accuracy_20261212/fresh40_scores.json),
[owner hypotheses](ear/runs/streaming_accuracy_20261212/TRANSCRIPTS.md),
[runtime instructions](ear/ZIPFORMER.md).
This updates the explicitly selected streaming backend. The production default
Whisper route was not switched; model/SDK/source tests remain isolated staging.

## Previous: larger quantized ASR and streaming alternative (2026-12-12)

The owner requested improved accuracy, including a larger pretrained ASR then
quantization. Official Whisper Medium769M and Small244M were evaluated at Q5;
Medium was also locally converted from verified FP16 weights to Q4_0. No ASR
training, SLM parameter changes or production deployment. The connected board
identifies as **Raspberry Pi5 Model B Rev1.1**, not Pi4.

- **Native CPU fix:** earlier Whisper builds explicitly set `GGML_NATIVE=OFF`.
  An isolated Pi5 build enables native Cortex-A76 dot-product/FP16 vector
  instructions; dot-product changes0→1. `ear.setup_whisper_cpp` now enables
  native builds on the actual target. Rebuild for each CPU/Pi generation;
  archived Pi5 binaries are not portable Pi4 executables. Old timings below
  remain historical measurements of the generic build.
- **Quantization:** generic-build Q5 retains aggregate measured12-clip accuracy
  while reducing Small488→190MB and Medium1534→539MB. Medium Q4 is444,506,557
  bytes. Its original native trimmed-context24-clip run repeats text on two
  utterances. Full context removes both diagnosed repetitions. The shared
  adapter now retains full context for Medium/Large/unknown architectures,
  preserving compact-model optimization by actual GGML header, not filename.
  The favorable original first12 result is not aggregate superiority.
  Native measurements, raw hypotheses and build/model hashes are in the
  [native follow-up](ear/runs/whisper_native_20261212/REPORT.md).
- **Corrected native24 result:** Medium Q4/full context **WER1.51% /CER0.29%**,
  7 word/7 character edits; Small Q5/compact context **1.94% /0.62%**,9/15.
  Same162.26s input, native binary and CPU2. Medium RTF4.403 versus Small1.010:
  about4.36x slower. Medium makes3 word edits versus Small2 on the second12
  subset, so the favorable aggregate is not universal or independent accuracy
  acceptance. The original repeated-text Q4 run had28/138 edits. Sampled
  resident high-water marks are at least~1.01GiB for Medium/~535MiB Small;
  445MB weights do not imply445MB runtime RAM. Native Small Q5 owner82.90s
  file takes95.79s; Medium Q4 **164.76s**, RTF1.987, native peak~1.07GiB.
  Medium is~1.72x slower than native Small Q5 on this long file, but~3.29x
  faster than the old generic FP16 Medium541.37s. Whole-file text is identical
  across the original successful decode and repeated timing collection.
  Neither profile proves fast concurrent recognition.
- **Streaming speed option:** `ear.zipformer` plus explicit SSH/laptop backend
  selection, SDK2.0.4, published streaming English mixedINT8 assets190.18MB.
  Owner82.90s file10.58s with budget1 /9.41s with2. Combined24 references:
  Zipformer11 word/17 character edits (WER2.37% /CER0.70%), Small9/16
  (1.94% /0.66%), original Moonshine10/24 (2.15% /0.99%). Confirmation12
  was utterance-disjoint but shared speakers. **Zipformer is not more accurate
  than Small.** All24 are now development data, not a fresh acceptance set.
- **Concurrent fixture load:** Zipformer1+Eye1,112.005s audio in23.50s,
  Eye5.20Hz/p95217ms. Separate ASR peak~336MiB and Eye~463MiB. This excludes
  camera/render/960/SLM/physical deadline acceptance. Six actual plan-only
  short voice requests preserve the two complete metric actions and refuse
  the four negation/condition/correction/history examples. No motor backend.
- **Verification:**51 relevant automated tests pass. Large-model context,
  renamed/unknown metadata, streaming EOF, no silent
  truncation, formats, cancellation/native failures, model/thread constraints,
  factory selection and movement consistency covered. Scratch CTC stays paused
  at epoch3. Offline Zipformer candidates and a PC VAD workaround were rejected.

[Quantization investigation](ear/runs/quant_accuracy_20261211/REPORT.md),
[streaming measurements](ear/runs/zipformer_streaming_20261212/REPORT.md),
[streaming owner hypotheses](ear/runs/zipformer_streaming_20261212/TRANSCRIPTS.md),
[opt-in instructions](ear/ZIPFORMER.md).
Owner audio still has no verified reference: no owner WER/CER. New independent
owner/noisy/conversational references are required before acceptance. The
speed, size and better-than-Small targets have not all been established in one
model. Frozen SLM/Decision, Rust, sensor limits and physical gates stay intact.
Selected models/SDK/native build remain temporary Pi staging; RAM copies vanish
on reboot. Unused/rejected session artifacts were removed only after matching
retained PC copies by SHA256/size. Production installation was not changed.

## Previous: movement guard fixed; three-model comparison complete (2026-12-11)

The owner authorized the fix and testing against Whisper small/medium. The
Ear SSH audio route now refuses **any move/turn without a complete matching
parsed intent**, including quantity-only, malformed and negated fragments whose
SLM output invents direction. Valid requests retain confirmation. A rejected
new request invalidates older pending confirmation. No model weights, Rust,
sensor limits or production Pi files were changed.

- **Verification:** 45 relevant automated tests pass. Actual Pi5 replay removes
  all3 incomplete/malformed movement proposals from the35-segment diagnostic
  (4→1 proposals; the valid backward50cm remains). 20/20 canonical valid text
  commands match,13/13 selected invalid/ambiguous motion examples refuse.
- **Real short audio:** six clips through the actual voice-request API:
  coherent first command yields forward50cm, backward-half-meter yields
  backward50cm, negated/conditional/correction/history clips refuse. No motors.
  One-shot processing1.14–3.90s, includes first SLM initialization in the first
  request; these are diagnostic cuts, not independently scored accuracy labels.
- **Actual owner82.90s file, Pi5 ASR only:** Ear/Moonshine Medium **32.64s**,
  Whisper small.en **151.82s**, Whisper medium.en **541.37s**. Small/Moonshine
  reuse identical prior complete runs; Medium ran later. All raw hypotheses
  saved. Owner declined/provided no verified reference: **no owner WER/CER**.
- **Separate fixed12-clip/12-speaker/84.195s clean reading check**,234 normalized
  words: Ear **WER2.99% / CER1.60%** (7 word/20 character edits), Small
  **2.99% /0.96%** (7/12), Medium **1.71% /0.32%** (4/4). Aggregate processing
  **60.97 /154.68 /525.71s** respectively. Same English normalizer; tiny public
  reading check, not general conversational superiority. **Ear is faster and
  smaller, but the better-than-small recognition target remains unmet.**
- Medium FP16 model1.53GB was staged in Pi tmpfs due low SD space and removed
  after tests; verified PC copy kept. No ASR labels were fabricated from model
  agreement and no training was performed. Fix affects motion acceptance, not
  acoustic accuracy; complete but incorrectly heard ASR can still be wrong.

[Fix/evaluation report](ear/runs/fix_motion_20261211/FIX_REPORT.md),
[owner transcripts from all three](ear/runs/fix_motion_20261211/TRANSCRIPTS.md).
Shared Eye/microphone/physical acceptance, robust unseen owner reference audio,
spurious stop/status and unsupported-language interpretations remain open.
The failure report below records the **pre-fix** state, not the final guard.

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

## Latest: short robot-command input before SLM (2026-12-11)

Owner postponed real phone-audio evaluation and explicitly selected **robot
commands** for the new Ear → short input → SLM layer. The workspace SSH audio
route now strips known polite wrappers and fully normalizes supported single
metric commands, preserving original text, direction, exact units/quantity.
There is no additional model; frozen weights, schema and <5M budget stay fixed.
Unsupported/negated/conditional/multiple-motion inputs return no_action; parsed
commands whose SLM action changes direction or magnitude also return no_action.
Other skills receive conservative wrapper normalization only. This is not an
arbitrary-paragraph or general conversational summarizer.

Read-only Pi5 text benchmark, seven alternating warm repetitions on four
hand-selected examples: **90–123 → 53–65 prompt tokens**; original model p50
**1.16–2.13s → full short pipeline 0.34–0.38s** (~3.25–6.23x). p95 and exact
outputs are retained. Excludes ASR, vision, network and cold initialization;
not an independent accuracy or combined deadline claim. **43 relevant tests
pass**, plus actual Pi plan-only measurement; no motors or production files
changed. See [command input report](ear/COMMAND_INPUT.md).

The ASR cadence experiment 2→4s reduced development RTF 0.700→0.590 without
improving WER/CER. Its new 24-clip evaluation was paused on the focus change;
partial evidence is retained and not scored. Main Moonshine remains at 2s.
Next: unseen phone utterances, semantic regressions and actual ASR→short-input→
SLM under shared Eye load. Previous general-English and physical acceptance
limitations below remain open.

## Latest: general-English Ear and shared CPU benchmark (2026-12-11)

Owner requested fast, accurate, lightweight general-English recognition including
long conversations, retained object detection/bounding boxes, quantization, and
benchmarking on the robot. The SSH target actually reports **Raspberry Pi 5 Model
B Rev 1.1**, ARM64/~16GB, despite the owner's Pi 4 description. These are Pi 5
measurements. Whisper small.en/base.en exist; no large-v3 comparison was run.

- **Ear candidate:** Moonshine Medium Streaming native quantized model, 269.31MB
  versus Whisper small.en 487.61MB (~45% less model storage). Pinned 0.1.6 native
  source plus a small thread-budget/no-spin patch, two intra-op threads per ORT
  session (6 total process threads in the initialization probe). Optional
  `--asr-backend moonshine --asr-arch medium --asr-model <Pi directory>` is
  integrated in both SSH server and laptop client; Whisper remains default.
- **24-clip development comparison:** 24 speakers, 187.29s clean LibriSpeech,
  506 normalized words. Final candidate WER **1.779%** versus small **2.174%**
  (9 versus 11 word edits); p95 **9.87s versus 26.73s**, total RTF **0.700
  versus 1.863**. CER is worse (**1.278% versus 0.676%**). Repeated selection
  on this tiny sample does not establish better general conversation accuracy.
- **Long stream/shared CPU:** 112.005s book-reading fixture takes **76.51s**
  alone and **117.13s** with continuous 640 vision (RTF **1.046**); Eye **4.17Hz**,
  inference p95 **290.5ms**. Improved from original Medium shared 127.97s /
  Eye p95 428.7ms, but **continuous simultaneous realtime remains unmet**.
  Final ASR-process peak RSS ~792MiB and shared Eye worker ~1113MiB are recorded
  separately; neither is complete application RAM. No camera/960/rendering test.
- **Vision:** retain existing YOLO26n mixed INT8 **3.30MB**. At two threads on
  the existing 64-image development smoke split: p50 **112.3ms**, recall
  **43.48%**, precision **82.97%**. Tested SSDLite320 MobileNetV3-Large Conv-INT8
  is **4.52MB**, **154.7ms**, recall **21.97%**, precision **53.93%**. It loses
  this comparison; a bare MobileNetV3-Small classifier cannot retain bounding
  boxes. No claim of globally lightest detector or independent camera accuracy.
- **Code fixes:** CTC streaming stride phase, complete file/manifest
  train/eval/export path, ONNX idle spinning and thread budgets. Eye CLI defaults
  to existing mixed INT8/one thread; SSH Ear defaults two threads. Scratch CTC
  training paused after epoch 3; early WER 108.1%, so it is not deployed. Dynamic
  GRU INT8 was slower, and ONNX GRU coverage is not full INT8. Moonshine Small,
  partial-decoding-off and forced affinity experiments were rejected.
- **Validation:** 24 Ear + 20 Eye tests pass, real INT8 CLI replay,
  seven-case native budget check and real Pi ASR → SLM → Rust plan-only smoke.
  No motor backend attached. No sensor freshness, controller, Rust skills,
  SLM weights or TTS behavior changed. Candidate files are isolated in Pi
  `/tmp/nimo_shared_20261211`; current production files/services are untouched.

Detailed evidence and reproduction: [Ear report](ear/GENERAL_ASR_REPORT.md),
[Eye/shared CPU report](eye/SHARED_CPU_REPORT.md),
[native build/patch](ear/native_build/README.md). Binary/model hashes, failed
attempts and raw transcripts are retained. After preserving evidence, rejected temporary model/build/archive assets were
removed from this session directory only; Pi free space is ~662MiB. The selected
runtime/model and raw reports remain staged. Review capacity before deployment.

**Next acceptance:** freeze the candidate, collect unseen owner/conversational
and noisy speech, compare WER/missed/extra speech/end latency, and measure the
full camera+960+sensor workload. Then decide deployment. Previous wrong-direction
SLM behavior, tape-measured motion accuracy, and independent V5 evaluation
remain open; this ASR investigation does not close those gates.

## Latest: sensor autostart, stale feedback resolved, endpoint still blocked (2026-12-07,23:20 KST)

Owner approved the three pending actions and asked that needed services start
automatically on boot. **No motor command sent; vendor controller untouched.**

- **Autostart (sensor side only):**
  - `/etc/udev/rules.d/99-nimo-ldlidar.rules`: `/dev/ldlidar` for
    `ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523"` (the LiDAR is the only
    such device), so the alias survives reboots and port changes. Vendor
    `ldlidar.rules` left unchanged.
  - `nimo-rf2o.service` (host systemd, enabled): runs RF2O inside `MentorPi`
    via `docker exec` with `~/docker/tmp/nimo_rf2o.yaml` (= vendor launch
    params except `freq` 20Hz); pkills any in-container copy before start/after
    stop because `docker exec` does not forward signals; `Restart=always`.
  - Verified by a full Pi reboot: `/dev/ldlidar` present, MS200 `/scan_raw`
    ~9.8Hz, `/odom_rf2o` ~8.7–10Hz, one RF2O instance.
  - **Motor-capable `hardware_service` is deliberately NOT autostarted**
    (no automatic physical control; must be started manually per trial).
- **Stale files removed:** `~/docker/tmp/nimo_motor_bridge.{pid,sock}` and
  `~/nimo/motion.sock` (all 16:58, no listener/owner process).
- **Stale feedback cause:** stamp age at receipt — scan ~100ms (MS200 stamps
  rotation start), RF2O 120–180ms bounded sawtooth with vendor 10Hz timer
  beating against 10Hz scans; bridge holding up to one more period pushed the
  oldest sample over 250ms. CPU ~79% idle, not load. With RF2O `freq` 20Hz:
  odom ~125ms (max 152ms over 60s). Read-only `hardware_service`
  (`dry_reboot01`): 60/60 status polls without error, source age p50 183ms /
  p95 225ms / max 237ms. 250ms limit unchanged; margin is thin (~13ms).
- **Endpoint rejection cause:** `move 0.2`, `move 0.1` and `turn 0.3` all
  rejected ("blocked or lacks footprint clearance") in read-only mode.
  `clearance_diag02`: clearance at the current pose is −0.102m (need >0.09m).
  Nearest sector circles are 0.145–0.18m from base centre at ~+70° and ~−110°,
  i.e. inside robot_radius 0.2m. Raw scan: continuous arc of 0.15–0.33m returns
  over laser angles 53°–94°, plus rear-right. Previous session's minimum was
  0.36m, so surroundings likely changed. Not yet known whether this is a real
  object beside the robot or robot structure; no self-filter was added and no
  data were altered.
- Artifacts: `navigation/runs/hardware_v1/{dry_reboot01,clearance_diag01,clearance_diag02}`
  (`clearance_diag01` failed: first snapshot before any message arrived).

- **Floor re-check (`clearance_diag03_floor`, owner placed robot on floor):**
  near-body returns gone; clearance at pose 0.113m (>0.09) — so the earlier
  0.15–0.33m arc was external. `turn 0.3` accepted (plan only); `move 0.1`/
  `move 1.0` still rejected. Real front ±15° minimum 1.284m, but laser bin
  +5..+10° has 126/138 zero (no-return) rays over 22 scans (some in 0..5°,
  10..15°); by design these become 0.4m obstacle proxies, which block the
  endpoint. That bin was valid at the previous location → likely a
  non-reflective/black/glass object ahead-left. Code unchanged (no-return
  stays conservative). Note: 1m move also needs ≳1.7m clear ahead given
  robot_radius 0.2 + margin 0.08 + sector radius.

- **Blind sector follow-up:** after the robot was moved/rotated the no-return
  sector stayed ~+9..+18° but ragged (20–91% per degree, varying per run, low
  neighbour intensity); LiDAR rate 11.1Hz. Not a fixed robot occlusion (owner:
  nothing covers it) — likely a dark/glossy surface at range.
- **Owner decision (2026-12-07):** accept this and lower the no-return
  assumption for trials. Added `feedback(..., unknown_m=.4)` and
  `hardware_service --unknown-ray-m` (allowed 0.4–2.0m, default 0.4,
  recorded in `manifest.json`). No-return rays are still obstacle proxies, now
  placed at the owner-chosen distance; valid returns unchanged. Test added.
  31/31 tests pass on PC and Pi; Pi backup of previous files under
  `~/nimo/backup_*`.
- `dry_unknown15_01` (read-only, `--unknown-ray-m 1.5`): front min 1.99m;
  `move 0.1`, `move 1.0`, `turn 0.3` all accepted; no motor command sent.
  **Risk accepted by owner:** a dark/glass obstacle closer than 1.5m in a
  no-return direction is not seen.

- **Owner Windows voice test (plan-only, `motor_backend: null`, 4s capture,
  ASR `ggml-tiny`):** (1) "can you go forward 100 centimeters" → ASR "Then you
  will go for walk 100 cm." → SLM `move backward 100cm` (`-1.0m`) ✗ — ASR
  error plus SLM guessing a direction for garbled text instead of no_action.
  (2) "go forward 100 cm" → ASR "go forward 100 cm." → `move +1.0m` ✓,
  processing 2.59s. Two samples only; not an accuracy estimate. Proposed:
  compare `base.en`/`small.en` + command-vocabulary prompt on owner WAVs
  (awaiting approval/recordings); SLM no_action-on-garbled needs data work.
  Owner reports having tested the motors separately (outside NIMO driver).

- **First NIMO motor trials (owner beside robot, 2026-12-07 night):**
  - Takeover fixes: vendor `odom_publisher` catches SIGINT without exiting →
    takeover escalates INT→TERM (never KILL); vendor app `hand_gesture`
    publishes directly to `/ros_robot_controller/set_motor` → now also stopped
    during ownership and restored after (`VENDOR_MOTOR_WRITERS`). Restore of
    both verified after each run.
  - `motor03`: robot only nudged (5.8cm/11s), then `inference_deadline`.
    Cause 1: `motor_limits`/MPC rate-limit from RF2O-measured velocity; first
    +0.012m/s step is below wheel response, so measured ≈0 and commands never
    ramp. Fix (hardware adapter only): controller velocity = last command sent
    (training assumption; board servoes wheel speed); pose stays RF2O.
    Cause 2: 10Hz loop held samples up to 100ms. Fix: poll bridge every 25ms,
    compute once per new sample (no relabelling). Pi compute p50 25ms/max 67ms;
    dry 0.3m move 101/101 steps ok, age after compute max 224ms (limit 250).
  - `motor04`: robot drove at ~0.055m/s; owner saw it go **forward** while RF2O
    reported backward 18cm → LiDAR/RF2O front axis is 180° off vs vendor TF.
    Added `feedback(mount_yaw)` / `--lidar-yaw-deg 180` (laser angles +180°,
    RF2O displacement/velocity rotated back, heading unchanged). Stop causes now
    logged as `stop_error` in trace. Policy/MPC warm-up at service start (first
    cold inference missed the deadline in `motor05_flip`).
  - `motor06_flip` (`--lidar-yaw-deg 180 --unknown-ray-m 1.5`): `move 0.1`
    **complete**, 10.4cm forward, 0.6cm lateral, −0.3° yaw by RF2O; ~2.5s of
    near-zero progress at start of ramp. One trial only; no stopping-distance or
    ground-truth tape measurement yet.
- **Eye clip tool:** `~/nimo/eye_clip [5..120s]` (source `eye/eye_clip.sh`)
  records an annotated MP4 from the real camera; 8s test: 59 frames, detect
  2.6Hz, boxes intermittent (known display-TTL limit). Eye uses ~1.6 cores; do
  not run it during drive trials (controller deadline budget).

- **Windows `--drive` voice trials (tiny ASR):** of 4 utterances, "So for what
  100 cm." and "Go for work 100 cm." were planned as **backward 100cm** (owner
  cancelled at the typed confirmation); "Go forward 100 cm" → forward 100cm,
  confirmed, then correctly refused (endpoint clearance; ~1.2m free ahead).
  A concurrent `eye_view live` (~2 cores) slowed ASR to 9.8s; run one at a time.
- **ASR upgrade (owner approved download):** `ggml-base.en.bin`
  (sha256 a03779c8…) and `ggml-small.en.bin` (c6138d6d…) in
  `~/nimo/current/ear/models/`. Pi5 4 threads, JFK 11s: tiny 3.2s, base.en
  7.7s, small.en 27.5s (too slow). 6s clip: base.en full context 6.6s,
  `-ac 350` 1.9s same text, `-ac 300` looped/repeated. Ear now uses base.en for
  English when installed (multilingual tiny for `vi` or explicit model) with
  `-ac = 50·seconds + 100` (cap 1500); result reports `model`. Pi: 4s clip
  2.06s, 6s clip 3.4s. Owner-voice accuracy with base.en not yet measured.
  Pi disk 98% full (~1GB free); small.en is a removal candidate.
- **Live Eye view:** `eye/mjpeg.py` (loopback-only MJPEG) + `eye/demo.py
  --serve-mjpeg PORT`; `~/nimo/eye_view live|clip [5..300s]` (replaces
  `eye_clip`). Laptop: `ssh -L 8090:127.0.0.1:8090 pi@… "~/nimo/eye_view live
  300"` → http://localhost:8090. Verified through a tunnel from the PC; 25s:
  6.0fps display, 2.7Hz detect, 64/152 frames with boxes. Pi Eye tests
  11 OK/2 skipped incl. new `eye.test_mjpeg`.

- **Owner override:** `ear/laptop_audio.py --auto-confirm` (requires `--drive`) sends the Pi's own confirmation token/string immediately; Pi-side validation unchanged. Recorded in GOAL.

- **Voice auto-confirm trials (2026-12-08, base.en):** "go forward 100
  centimeters." → forward 1.0m, ASR 1.69s, total 2.25s; refused by endpoint
  clearance (~1.2m free, ≈1.7m needed). Next utterance (transcript not captured
  in the owner paste; owner intended forward) → **backward 50cm**, auto-executed:
  202 steps, 19.9s, −0.498m, −0.8° yaw, `complete`, no stop errors. Control
  and stopping behaved; the language step chose the wrong direction.

- **Session end (2026-12-08 ~10:45 KST):** owner powered off the Pi. Latest `GOAL.md`/`PROJECT_STATUS.md` exist only on the PC; sync them to `~/nimo/current/` at next boot. Motor service was not autostarted, so the robot boots with vendor controllers only.

**Next (in order):**
1. Transcript/direction consistency guard before execution (forward/back/
   left/right word must be present and agree with the plan; otherwise refuse).
2. Tape-measure several forward/backward/turn trials; record stopping error.
3. Owner-voice ASR accuracy with base.en (saved WAVs); reduce slow ramp start.
4. SLM: garbled or ambiguous text → no_action, not a guessed direction.
5. Optional: remove unused `ggml-small.en.bin` (Pi disk 98% full).

Superseded plan: Next: step 3 (wheels lifted): motor takeover, direction, stop, watchdog and
vendor-controller restore — awaiting owner's explicit go-ahead.

Earlier next (resolved): owner checks what is within ~35cm on the robot's left and rear-right.
If external → move robot to open space and repeat read-only starts. If robot
structure → design/approve a measured self-hit mask (do not widen freshness or
fabricate clear space). Then step 3 of the list below (ownership/stop checks)
before any nonzero output.

## Previous: Pi access restored; LiDAR silent after reboot (2026-12-07,22:52 KST)

Remaining-work step 1 done; step 2 partially done. **No motor command sent.**

- **Access:** `raspberrypi.local` resolves to 192.168.0.73 again. Host keys
  match the stored Pi keys. Owner installed this PC's SSH key
  (`ssh-copy-id`); password still not recorded. Pi had just rebooted
  (uptime ~1min); container `MentorPi` restarted with vendor `bringup`.
- **Sync:** navigation hardware files already matched PC. Updated on Pi:
  `ear/ssh_audio.py`, `ear/laptop_audio.py`, new `ear/test_drive.py`,
  `GOAL.md`, `PROJECT_STATUS.md`. Previous Pi copies backed up at
  `/home/pi/nimo/backup_20261207_224804`.
- **Tests:** `navigation.test_hardware/test_motor_safety/test_tasks/
  test_control_pipeline`, `ear.test_drive/test_ssh_audio` → 31/31 OK on PC
  (needs `PYTHONPATH=brain`, else `ear.test_drive` fails importing
  `inference`) and 31/31 OK on Pi via `~/nimo/run -m unittest ...`.
- **LiDAR root cause:** `/etc/udev/rules.d/ldlidar.rules` creates
  `/dev/ldlidar` only for `KERNELS=="1-2:1.0"` or `"3-1:1.0"`; the LiDAR
  (CH340 1a86:7523, `/dev/ttyUSB0`) is on `3-2:1.0`. So every reboot loses the
  alias. Driver is `oradar_scan` node `/MS200` (`LIDAR_TYPE=MS200`); it
  advertises `/scan_raw` but publishes nothing.
- Recreated temporary host alias `/dev/ldlidar -> ttyUSB0` (host `/dev` is
  bind-mounted into the container). MS200 did not reopen the port; restarting
  the driver process was blocked pending owner approval. RF2O not running
  (`/odom_rf2o` has 0 publishers).
- **Stale files:** `~/docker/tmp/nimo_motor_bridge.pid` (PID 973123) and
  `nimo_motor_bridge.sock` from before the disconnect; no NIMO process exists.
  `hardware_service` refuses to start while they exist.

Next, awaiting owner approval: (1) restart MS200 driver with its original
arguments (or replug LiDAR into a covered port); (2) remove stale bridge
PID/socket; (3) optional persistent udev rule for `3-2:1.0`. Then start RF2O,
run read-only `hardware_service` and continue step 2 of the list below.

## Previous: real UGV integration checkpoint — not hardware acceptance

Owner requested actual vehicle control and confirmed an open space for a slow
trial. Work proceeded through source/driver inspection, sensor recovery,
read-only integration and local tests. **No nonzero motor command was sent and
no physical drive or stopping-distance result exists.** Do not describe this
checkpoint as a completed real-robot control pipeline.

### Verified on Pi before the connection loss

- Existing platform: MentorPi Mecanum, vendor ROS2 Humble in Docker `MentorPi`;
  board node receives `/ros_robot_controller/set_motor`. Native kinematics use
  wheelbase0.1368m, track0.1446m and wheel diameter0.065m. Values were read from
  vendor code, not independently measured/calibrated.
- Five vendor apps publish `/controller/cmd_vel`; the vendor controller also
  accepts `/cmd_vel` and `/app/cmd_vel`. Exclusive motor ownership must be
  established before enabling NIMO. No takeover has yet been exercised.
- `odom_raw` integrates commanded velocities, including an apparent lateral
  integration omission in vendor code; it is not encoder-based proof of motion.
  NIMO hardware adapter instead requires independent `/odom_rf2o` and LiDAR.
- `/scan_raw` initially had a publisher but no messages: driver expected missing
  `/dev/ldlidar`, while USB1a86:7523 was available as `/dev/ttyUSB0`. Restored the
  **temporary** `/dev/ldlidar`→`/dev/ttyUSB0` alias. No persistent udev rule was
  installed; reboot/replug needs verification of this mapping.
- Real scan then arrived around10Hz:447 beams,439 valid in the sampled scan,
  minimum observed range0.36m. TF lidar→base_footprint translation
  [-0.012242,-0.00008533,0.162501]m, identity rotation.
- Started the existing RF2O launch configuration. Independent `/odom_rf2o`
  arrived around9Hz in the sample, frame `odom`, child `base_footprint`.
  Pose accuracy/drift, velocity accuracy and physical calibration remain unknown.
- Read-only `hardware_dry02` service connected actual RF2O/LiDAR to host control
  code. A requested20cm endpoint was rejected as blocked/lacking footprint
  clearance. Stale/future sample errors were also observed. Neither condition
  was bypassed or treated as a successful task.

### Added implementation, with verification limits

| Component |State |
| --- | --- |
| `navigation/hardware_io.py` |Bounded Unix JSON transport, conservative static LiDAR sector proxies, frame/quaternion/freshness validation, pure motor limits/lease |
| `navigation/mentor_driver.py` |Vendor Mecanum kinematics, bounded RPS/body rates,250ms lease, motor stop/heartbeat code; physical actuation untested |
| `navigation/ros_motor_bridge.py` |Actual ROS sensor bridge tested read-only; armed publishing/independent driver watchdog remain untested |
| `navigation/hardware_service.py` |Fresh feedback task executor and proposed vendor-controller takeover/restore; read-only checkpoint exercised, motor mode not accepted |
| `navigation/controller.py` |Optional separate policy config preserves trained observation/action normalization while the hardware MPC/motor profile uses lower limits |
| `ear/ssh_audio.py`, `ear/laptop_audio.py` |Optional drive mode and typed exact direction/distance confirmation added in PC source; new drive flow not yet deployed/verified on Windows/Pi |

Proposed hardware profile: max translation0.06m/s, yaw0.25rad/s, acceleration
0.12m/s², yaw acceleration0.5rad/s², waypoint radius0.06m. The trained policies
retain their original normalization/scales. This is an **explicit unvalidated
hardware execution transfer**, not the same validated2D simulation result.
The250ms sensor deadline remains unchanged. LiDAR obstacle geometry is a static
proxy; moving-obstacle tracking and all real braking/footprint limits need work.
Safety remains deterministic motor values/rates/watchdog logic, not an RL policy.

Local verification:39 targeted tests pass, including existing task/control/motor
checks, new geometry/lease boundaries, audio checks and confirmation mismatch/
expiry/single-use behavior. These tests do not validate ROS motor publication,
physical stopping or recognition accuracy. Pi has received the core hardware
adapter files and read-only runs; final drive-mode audio/client changes and
latest docs still require synchronization and on-device verification.
Artifacts so far: `navigation/runs/hardware_v1/` (sensor probes and local tests).

### Remaining work in order

1. Restore Pi connectivity and inspect the actual running processes/sockets;
   reconcile the read-only service, RF2O and temporary serial alias.
2. Synchronize/review the latest code; run native tests and dry execution with
   actual sensors. Resolve stale feedback and inspect the blocked endpoint/
   LiDAR geometry without fabricating fresh/clear data.
3. Verify exclusive driver ownership, stop on lost host/control/driver link,
   graceful cleanup and vendor-controller restoration before any nonzero output.
4. Perform a bounded slow direction/stop calibration, then a short closed-loop
   task with independent odometry and trace evidence. Record actual outcomes.
5. Verify Windows `--drive` confirmation/poll/stop behavior before using speech
   for physical tasks. Ear/SLM wrong-direction failures remain separate work;
   do not substitute a valid JSON plan for a correct user intention.

Connectivity checkpoint at21:56KST: `raspberrypi.local` no longer resolves here;
SSH to previous IP192.168.0.73 times out. Cause/new IP/power state are unknown.
Last launched hardware service was **read-only**, so no NIMO motor driver takeover
was initiated. The two current project documents are updated locally; this last
checkpoint has not been synchronized to Pi.

## Previous: owner Windows speech failure diagnosed; capture readiness fixed

2026-12-07: owner reports spoken `can you go straight100 centimeters`, but
Windows/Pi ASR returns `any level of strength,100,same.`. That transcript yields
no_action(unsupported) and failure sound. A preceding recognized Hello everyone
routes to greeting. Thus owner Windows microphone/SSH input is exercised; ASR
quality for the reported command fails. Original WAV was not retained, so its
quality, clipping or recognizer limitations cannot yet be separated.

Separate frozen Pi text probes: correct `can you go straight100 centimeters`
and its capitalized/question form generate backward100cm in both raw SLM and
hybrid modes. `Go forward100cm` generates forward100cm. The garbled ASR text
returns unsupported in both modes. This is a second, confirmed language
generalization failure; no Ear/model weight or routing rule was changed to
mask it. Models remain frozen and terminal motion remains planned-only.

Fixed a client readiness bug: old client displayed Speak now before opening the
audio stream. New client prints the selected device, starts nonblocking capture,
then prompts and waits for completion before serializing WAV. Added explicit
`--save-recording` for one local capture, preserving existing files. Two tests
fail before the fix and pass after; PC/Pi13 audio tests pass. This does not prove
ASR accuracy improved or that startup caused the owner's original failure.

Deployed updated standalone client to Pi for owner SCP download. Next required
evidence is a6s owner capture saved locally and reviewed for clarity/truncation.
Audible Windows playback remains unconfirmed. Usage and diagnosis:
`ear/WINDOWS_AUDIO.md`; artifacts: `ear/runs/windows_capture_v2/`.

## Completed: Windows laptop audio relay

2026-12-07: owner has no microphone/speaker on NIMO and uses Windows laptop SSH.
Added standalone `ear/laptop_audio.py` Windows client and `ear/ssh_audio.py` Pi
service. Local push-to-talk captures4s PCM16 mono16kHz; a persistent SSH session
sends WAV to native Pi Ear, frozen SLM/Decision and Rust, then returns an original
emotion WAV for local Windows `winsound` playback. No TTS or Pi audio device is
needed. Windows microphone uses optional sounddevice/NumPy; no model stack is
required on the laptop. Authentication uses normal SSH without stored passwords.

Actual Linux/PC→Pi SSH checks pass: asset byte-for-byte roundtrip, valid/error/
valid requests in one connection, and native file-ASR→SLM→Rust→response WAV.
The11s JFK sample is correctly transcribed but again wrongly routed by SLM to
find_object(toy,orange); unconnected skill yields failure sound. This remains a
semantic failure. Cold functional processing10.23s/ASR5.38s occurred during a
separate planner check; do not use it as a controlled latency benchmark.
Real frozen text planner/Rust checks return greeting, gentle and planned-only
curious for Hello/exhausted/move100cm. PC/Pi11 Ear/Mouth/audio tests pass.

This audio terminal has no task/motor/sensor backend: movement only reports
`planned_only`, stop reports no motor backend, and response sounds do not imply
task completion. Existing navigation feedback issue and language limitations
remain. Windows microphone, audible speaker, SSH prompt behavior and actual
user speech have not been tested on the owner's laptop. Recordings are only
initiated by Enter; temporary Pi inputs are deleted after ASR.

Setup: `ear/WINDOWS_AUDIO.md`; evidence: `ear/runs/ssh_audio_v1/`. Pi source is
deployed; owner can download the single client file with SCP from PowerShell.

## Completed: physical Pi camera test; live display limitation exposed

2026-12-07: owner authorized testing the actual camera on Pi. Existing camera
is USB/ascamera in Docker `MentorPi`; there is no V4L2 source0. Added a local
Unix-socket RGB reader for `/ascamera/camera_publisher/rgb0/image` and bounded
`--duration`/`ros:` source support in Eye CLI. Uses source callback timestamps,
depth1 best-effort subscription and lossless raw image transfer. No driver
configuration or motor/control behavior changed.

Actual640×480 BGR8 stream,30.04s:220 display frames (7.32FPS),125 runtime
forwards +2 warmups (4.16Hz). Delivered low640 mean179.5ms/P95295.1ms;
high960 mean417.7ms/P95656.6ms. Separate10.10s camera-only sample gets88
frames and8.56Hz callbacks; with Eye the callback rate is7.28Hz. This identifies
an already slow upstream ROS/bridge path, not the exact hardware/driver cause.

Only22/220 frames show boxes, max4. Approximate low-result delivery age mean
328ms,87% over250ms; high mean584ms,all over250ms. Current large-box display
TTL therefore expires many results. Flow validation also affects visibility.
No TTL was increased and no stale detection was relabelled fresh. Real camera
inference works, but smooth live boxes are not achieved.

An offline snapshot predicts person/laptop and a low-confidence cup at640;
keyboard/tv also appear at960. No human labels or independent accuracy exist.
The snapshot is not evidence of continuous live display. Camera geometry,
depth and perception-to-skill grounding were not validated.

PC17 Eye tests pass; Pi15 pass/2 optional export-fixture skips. Both temporary
ROS reader processes close and remove sockets. Reports/video/snapshot/test
evidence: `eye/runs/live_pi_v1/`; reproduction and limits:
`eye/LIVE_CAMERA_REPORT.md`. Next useful Eye work is upstream source-rate
diagnosis and independently consuming/rendering inference results, followed by
measured display-only TTL review. Other model/control work stays unchanged.

## Completed: Eye mixed INT8 calibrated, measured and deployed

2026-12-07: owner authorized Eye quantization and explicitly prioritized Eye
over SLM work. Added optional ONNX CPU backend to the existing detector, sharing
the exact input transform, coordinate restoration and NMS. One forward per
selected frame, scheduling, display-only tracking and TTL are unchanged.

Static QDQ calibration on64 COCO128 training images, seed42, both640/960;64
disjoint development images select the candidate. Hashes/split/gates were saved
before export. First all-Conv INT8 candidate failed quality gates with6.20/7.75pp
large-proxy recall losses. Selected mixed candidate quantizes78 backbone/neck
Conv nodes, retains24 head Conv nodes FP32; non-Conv operators and IO stay FP32.
FP32 ONNX9.76MB→mixed INT8 3.30MB. Original model weights remain intact.

Pi paired64-image result, mean / P95 ms:

| Backend |640 |960 |
| --- | --- | --- |
| Torch FP32 |794.9 /1122.4 |1013.4 /1455.8 |
| ONNX FP32 |159.3 /290.2 |295.3 /498.8 |
| Mixed INT8 |133.6 /217.0 |277.7 /461.6 |

The5.95×/3.65× speedups versus Torch include the backend change; INT8 itself
adds1.19×/1.06× over ONNX FP32. FP32 ONNX matches smoke precision/recall;
mixed INT8 reduces640 recall45.08→43.48% (1.60pp), large-proxy66.28→64.34%
(1.94pp). At960 overall recall stays48.51%; large-proxy drops1.16pp.
All selected recall/precision/speed gates pass; this is a development result,
not independent accuracy or a metric near/far evaluation.

Active models at `eye/models/yolo26n_int8.onnx` and `yolo26n_fp32.onnx` on both
PC/Pi. `~/nimo/eye` explicitly selects mixed INT8; generic Eye()/CLI defaults
remain Torch unless weights are supplied. Previous Pi Eye backed up at
`~/nimo/backups/eye-before-int8-20261207`. Native ONNX Runtime1.23.2 installed
inside the existing venv. No automatic camera/motor service was started.

360-frame synthetic Pi replay with optical flow and MP4 recording:19.87 display
FPS,3.70 inference Hz,67 runtime forwards +2 warmups,292 pending frames dropped.
These are not30FPS detections or real-camera evidence. PC15 Eye tests pass;
Pi13 pass,2 fixture-generation tests skip because `onnx` is PC-only; real ONNX
models were evaluated on all64 images at both sizes. Existing vendor ROS ran
throughout measurements, with no observed thermal throttling.

Report: `eye/QUANTIZATION_REPORT.md`; artifacts/video/source snapshot:
`eye/runs/quant_v1/`; hashes and selection: `eye/models/quantization.json`.
Next Eye validation needs actual camera scenes and combined CPU load; preserve
the FP32 alternative when the observed recall tradeoff is unsuitable.

## Completed: modules deployed to Raspberry Pi

2026-12-07: owner authorized deploying SLM, RL, Skills/Tools, Ear, Mouth and Eye.
Copied completed source and selected frozen assets to
`/home/pi/nimo/releases/20261207-v1`; `current` points there, and `~/nimo/run`
sets the Python environment/working directory. Training history/alternate
checkpoints/videos stay on PC to fit the SD card. No model retraining,
quantization, hardware transport or automatic startup was added.

Native ARM Rust1.85.1 and pinned whisper.cpp builds succeeded. Existing ARM
Torch2.1.2/torchvision0.16.2 are inherited by a venv; updated YOLO/OpenCV and
MuJoCo dependencies are overlaid there without uninstalling vendor packages.
Model identities were preserved; copied manifest paths were rebased. Verified
224 transferred files; the PC Ear build manifest was replaced by ARM evidence.

Pi checks: correct SLM+Decision move100cm/turn90deg outputs (~288–290ms);
Rust metric dispatch (~1.3ms); numerical RL+MPC1m task completes in59 ticks,
mean control23.25ms/max50.61ms with synthetic fresh feedback. The actual combined
SLM→Rust→RL/MPC smoke **fails**: language inference expires sensor data before
execution. No motion follows, and no freshness threshold was relaxed.

Eye stock FP32 fixture mean750ms at640 and1177ms at960 (three measured repeats
each, warmup excluded); this is not30FPS detection or camera accuracy. Ear
transcribes the11s JFK fixture correctly in2.46–3.63s. Mouth's12 assets and ALSA
null-device decode pass; no physical speaker/mic validation. Python suite:
103 run,102 pass,1 skip (original USV source remains on PC); Rust:8 pass.
MuJoCo physics checks pass. Existing vendor ROS processes remained running;
performance numbers are loaded-device smoke samples, not acceptance percentiles.

SD free space is approximately1.8GB after deployment (3.2GB before); no existing
user data was deleted. No live camera/audio/sensors/motor action was performed.
Report: `deployment/PI_DEPLOYMENT_REPORT.md`; usage: `deployment/README.md`;
evidence mirrored in `deployment/runs/pi_v1/`. Next unresolved deployment issues:
fresh feedback after SLM planning and target-speed Eye; no99% claim.

## Completed: Raspberry Pi SSH connection verified

2026-12-07: successfully authenticated as `pi@raspberrypi.local`
(`192.168.0.73` on the current LAN). Read-only inspection reports Raspberry Pi 5
Model B Rev 1.1, ARM64 (`aarch64`), Debian 12 Bookworm, approximately16GB RAM
(15GiB reported,14GiB available), Python3.11.2. Credentials are not recorded.
The earlier `raspberrypi` username was incorrect; `pi` works. No software was
installed, no module was transferred or started, and no motor action occurred.
Eye inference speed, camera access and ARM dependencies remain untested.

## Completed: Eye module imported into this project's source

Owner requested the near-first prototype inside `local_llm_assistant`. Added
`eye/`: local YOLO26 detector adapter, unchanged copied model, scheduler/display
tracker, async Eye API, camera/video CLI, optional example generator, dependency
list, provenance and tests. No runtime imports, symlinks or model reads from
`multi_agent_ugv`; the origin remains untouched. Default640 plus960 about once
per second; one runtime model call per selected image, two startup warmups only.

`Eye.view` separates source-image actual detections/timestamps/age from estimated
display tracks. Flow/TTL does not create new measured observations. No depth,
range or colour grounding is claimed. Rust `find_object` remains unconnected to
live Eye because its current interface cannot fulfil the SLM colour request or
all object-label mappings. No Rust perception API or language schema was changed.

Fresh12 Eye tests pass. One-time migration comparison against the original
detector on128 smoke images ×640/960 =256 paired checks: same detection counts,
all outputs within1e-3, max coordinate difference0.0001221px. This is parity,
not an independent accuracy result. All normal Eye tests use only local assets.

Self-contained CLI replay:360 frames,360 runtime calls +2 startup warmups,
11 high refreshes, about29.995 display FPS on PC CPU. Model hash matches origin;
source/model hashes retained. Evidence: `eye/runs/import_v1/`; guide/API:
`eye/README.md`; demo entry: `python -m eye`. Existing runtime camera/ROS/NUC
configs, Rust, navigation and Ear/Mouth code are unchanged by this import.

Prior sibling speed/recall tradeoff remains historical evidence, not newly
measured Eye accuracy. This migration does not recover lost recall or validate
Pi/NUC, real-camera distance, object-colour grounding, motor execution or
quantization. Next needed is the validated perception-to-skill contract plus
ground-camera/target-hardware evaluation when requested.

## Completed: sibling near-first single-pass vision prototype and initial results

2026-12-07: owner redirected vision priority to fast nearby-object updates and
delayed distant-object boxes, then authorized developing/testing that direction
before quantization. Implemented an isolated branch in
`/home/ansl/hoang_nam_workplace/multi_agent_ugv/vision_agent/`, not a new NIMO
perception connection or a deployed NUC/Pi replacement. Existing ROS/NUC configs,
source and weights remain unchanged. Navigation/arm and model training stay parked.

One model/worker, one full-frame pass per selected image:640 normally,960 about
once per second replacing a normal pass. Latest input overwrites old pending
frames. Separate bounded low/high result slots prevent a fast low pass from
erasing a high result. Independent optical-flow display uses observation ages,
EST labels,1.2s TTL for small high-pass tracks and.25s for other tracks; failed
flow drops boxes. Display estimates are not published as robot observations.
Area is only a size proxy, not physical distance; no depth-based near/far claim.

PC CPU Ryzen7 7700X, four Torch threads, FP32 stock YOLO26n.128 COCO training
images, two interleaved repeats: band640 two-pass mean49.73ms, single64019.21ms,
single96039.14ms. Large-proxy recall at confidence.25/IoU.5 falls64.09%→60.91%
for640;480 was faster but fell to55.37% and was not chosen for the demo. This is
a smoke comparison, not COCO mAP, independent accuracy, or metric near/far data.

Synthetic12s camera pan: final run360 display frames at29.997 FPS,11 high results
presented; display-gap P9538.49ms/max63.24ms. Raw mean FPS does not establish all
near detections are timely. First demo lost all high results despite30 display
FPS; retained failure/regression was fixed with bounded separate result slots.
Corrected/final videos and all static predictions/timings are preserved.

Seven new +three AFV geometry +nine existing tracker tests =19 vision checks pass.
No quantization/export, NUC/Pi run, real-camera accuracy or live ROS integration.
Missing historical E7 datasets/custom T2 weights were not silently substituted
into old results: the new test explicitly uses available stock COCO weights.
Report: sibling `vision_agent/docs/near_first_v1/REPORT.md`; demo:
`vision_agent/evaluate/near_first_demo.py`; artifacts:
`vision_agent/runs/near_first_v1/`. Next needed: range-labelled ground-camera/video
evaluation and target-hardware latency/recall checks before selecting deployment.

## Completed: native whisper.cpp Ear + nonverbal emotion-WAV Mouth

2026-12-07: owner chose whisper.cpp for eventual Pi-local input, explicitly
specified that NIMO does not speak and only plays emotion sounds, and authorized
creating/downloading robot-like sounds because no WAV pack existed. This resumes
Ear/Mouth work only; the previous navigation/arm pause remains for those areas.

Implemented `ear/`: pinned native C/C++ CPU engine, local multilingual tiny model,
thin Python capture/process adapter, validated PCM16/16kHz mono WAV input,
explicit ALSA push-to-talk, basic silence gate, bounded/cancellable subprocesses.
Runtime is local; no cloud ASR or Python Whisper speech model. Setup script,
source/model hashes and current x86_64 architecture are recorded. Rebuild on Pi
before deployment; current PC timing is not a Pi result.

Implemented `mouth/`:12 original short nonverbal WAVs plus preview, deterministic
generator, asset hashes/durations and interruptible ALSA player. No TTS, Piper,
spoken templates or copied Microduck sound samples. Pack: greeting, happy, gentle,
curious, sad, angry, sleepy, surprised, success, failure, warning, thinking.
PCM16 mono24kHz, bounded amplitude, under1s each. Real playback distinguishes
audio_started from actual completion/failure. Rust greet/express now resolve
WAV requests using shared helpers, including explicit Gentle; legacy mock APIs
are preserved. No language schema/SLM/Decision or navigation weights changed.

`navigation.mujoco_console --audio` adds `/listen 4`, `/hear FILE.wav`,
`/emotion happy`. Ear cancels motion and stops speaker before capture; ASR runs
separately and then takes fresh state for SLM/Rust execution. Its transcript
never executes privileged slash controls. STOP cancels capture/ASR and sound,
latches motor stop first and does not wait on speaker cleanup under the motor
lock. Real waypoint completion/failure can trigger happy/sad; other speech is
never generated. Audio remains opt-in for navigation.

Measured: actual native engine transcribes the upstream11s JFK sample in about
.39s on PC CPU. Downstream SLM wrongly selects find_object(toy,orange); that
negative result is retained, not relabelled as correct no_action. The skill was
unconnected, so no motion/execution started. Four actual known-schema SLM+Decision
-> Rust -> ALSA cases select and finish greeting/happy/gentle/curious correctly.
These are regressions, not independent speech accuracy or emotion perception.

Actual console smoke test passes direct WAV preview, generated gentle output,
file ASR and STOP cancellation during recognition. End state: E-stop latched,
no collision/motion. Real microphone and Pi performance remain untested. Initial
listen is push-to-talk, not trained VAD, wake word, AEC or continuous listening.
English commands remain the evaluated SLM domain despite multilingual ASR.

Fresh verification:64 navigation +37 brain/audio =101 Python,6 Skills +2 Tools
=8 Rust; all109 pass. Clippy warnings-denied passes. Evidence/provenance:
`ear/build_manifest.json`, `ear/runs/ear_mouth_v1/`, `mouth/sounds/manifest.json`.
Report: `EAR_MOUTH_REPORT.md`; usage: `ear/README.md`, `mouth/README.md`.
Next Ear/Mouth work: microphone/noise evaluation, actual command-error/latency
measurement, then Pi combined-load benchmark. No new navigation training,
hardware motor commands or arm/grasp implementation.

## Historical checkpoint: owner pauses navigation/arm development

2026-12-06: owner accepts the current demonstration for now and requests updating
project status/goal. Preserve current code, models, simulator, commands, run
artifacts and failures. Do not automatically continue training, optimization,
arm integration or hardware deployment; resume only on a new owner instruction.
This checkpoint changes documentation only; no tests were rerun for it.

Accepted demonstration: interactive MuJoCo3D with a held six-servo concept arm,
9 waypoints,10 obstacles, robot-to-target line, route/trail and terminal pipeline
telemetry. English commands pass through frozen SLM/Decision and Rust; `/route`
and `/wp` are separate explicit operator commands through Rust. The recorded
outer route completes9/9 in69s without collision. The actual user's interactive
session also records completion through waypoint9. Dense-layout and earlier
arm timeouts remain preserved; do not infer99% general reliability.

Most recent verification:90 Python tests +7 Rust tests =97 passed; Clippy passed.
Evidence: `navigation/runs/mujoco_console_v1/verification.json`, `route_final/`
and `interactive_session/`. Instructions: `navigation/MUJOCO_CONSOLE.md`.

Pending, not started by this checkpoint: independent language/MuJoCo evaluation,
sensor modelling, complete Mecanum wheel physics, arm collision/IK/grasp and SLM
manipulation skills, full Rust task lifecycle, Pi performance and physical
driver/calibration. Motor Safety remains deterministic and motor-only. The arm
is unavailable for task execution despite being visible in3D.

## Completed: interactive terminal, multiple waypoints/obstacles and live pipeline display

Owner requested many obstacles/waypoints, the robot-to-waypoint line and a terminal
for commands while observing the3D robot and backend decisions. Added
`navigation/mujoco_console.py` and opened a desktop terminal plus MuJoCo viewer.
The stdin thread and language/Rust worker do not block the physics/control loop.
Overlay: orange robot-to-goal, blue waypoint route, teal trail and waypoint labels.
Terminal: generated action, Rust result, normalized PF/OA, Coordinator authority,
MPC selection, motor reference and measured pose/phase.

`/route` runs9 waypoints; `/wp N` selects one; `/stop`, `/clear`, `/reset`,
`/status`, `/help`, `/quit` control the simulation. Existing English commands
run through actual frozen SLM+Decision -> Rust -> numerical control. Operator
waypoints use a separate explicit `operator_goal` envelope and new Rust
`navigate_to` skill/tool. This does not expand the trained SLM schema or add
a learned four-way router. Rust validates finite bounded XY coordinates;
Python preserves endpoint/freshness/preemption/E-stop checks.

First dense6-waypoint layout times out at target1, no collision. Retained at
`navigation/runs/mujoco_console_v1/route_first/`. A separate outer route around
the cluster,9 waypoints/10 obstacles, completes1–9 in69s without collision,
minimum clearance0.18145m (`route_outer/`, `route_verified/`, `route_final/`).
This is an operator-designed demo, not a fix or success relabelling of the dense
failure or99% evidence. Timeouts/failed targets stop progression; none are skipped.

`interactive_session/` records live user input. The user's `go forward 50 cm`
was decoded correctly and passed Rust, then refused because its endpoint is
inside the central obstacle. The terminal tells the operator to select a
waypoint/route instead. Normal language requests and direct operator requests
are explicitly distinguished in events/results. Session-end E-stop is intentional
shutdown; completed waypoints are reported separately.

Fresh64 navigation +26 brain tests =90 Python,5 Skills +2 Tools =7 Rust pass;
Clippy all-targets with warnings denied passes. New checks cover operator/Rust
validation, stale/invalid requests, E-stop, no SLM inference on operator routes
and path annotations. Frozen SLM/Decision and PF/OA/Coordinator weights unchanged;
the Rust executable/source changed for the new operator interface and each new
run records its identity. No training, physical commands or networking.

Instructions/artifacts: `navigation/MUJOCO_CONSOLE.md`,
`navigation/runs/mujoco_console_v1/`. Remaining3D physics/arm/sensor/hardware
limits from the preceding stage remain; the arm holds a concept pose and is
not available for SLM manipulation.

## Historical: MuJoCo3D robot with six-servo concept arm

Owner asked to view simulation without Gazebo, then requested3D, selected
MuJoCo and asked to add an arm. Implemented `navigation/mujoco_sim.py` and
`navigation/scenes/nimo_planar.xml`. The earlier2D Matplotlib replay remains in
`navigation/visualize.py`; MuJoCo is a new live physics/controller loop, not
animation of the old2D trajectory. PyBullet was initially installed while
evaluating alternatives but is not the selected/implemented3D backend.

Real frozen SLM (+fixed Decision guidance) -> validation -> Rust Skills/Tools ->
MotionTasks/PF/OA/Coordinator/MPC -> final pose control -> motor-only Safety ->
MuJoCo velocity servos -> force/contact dynamics -> state feedback. Physics2ms,
control100ms; no per-step pose teleportation. MuJoCo3.17.0 optional dependencies
are in `navigation/requirements-simulation.txt`. Explicit physics transfer is
recorded; policies were not trained in MuJoCo. Ground-truth metric obstacles and
odometry are used, not simulated LiDAR/noisy sensing.

3D base has X/Y/yaw DOFs with provisional mass/inertia and velocity actuators.
Arm has five positioning joints plus one gripper servo proxy, limits and
position actuators holding zero pose. It adds.61kg to the nominal5kg base.
Wheels are visual only; no roller/traction/roll-pitch physics. Arm collision,
IK/trajectory/grasp and SLM arm skills are not integrated. Task planning still
marks arm unavailable. Visible joints do not imply manipulation capability or
complete arm safety validation.

New central-obstacle demo: base alone completes in9.6s, no collision. Added
offset arm with old servos times out30s; centring arm alone also times out,
both no collision. After centring and scaling base servo gains/effort bounds
from nominal generalized inertia, the arm/base completes in9.6s,96 control
ticks/74 policy ticks; clearance0.0830m and final position about(0.9971,-0.0082)m.
Arm holds its nominal pose. Models/cases unchanged during these checks; all
failed traces retained. This one scenario is not99% validation or a causal
ablation establishing which change generalizes.

Artifacts under `navigation/runs/mujoco_demo_v1/`: `arm_demo/` and
`arm_centered/` failures; `arm_mass_servo/`, `arm_final/` corrected runs;
`arm_final/simulation.gif`, `final.png`; `arm_interactive/` desktop GUI run.
The GUI stays open at the final scene for camera inspection. Real-time
MuJoCo/controller simulation ran before holding the scene. Report/run commands:
`navigation/MUJOCO_REPORT.md`. Fresh63 navigation +24 brain tests =87 passed;
checks cover servo dynamics, contact, transforms/braking, arm limits and Rust
task lifecycle in physics. Previous Rust tests/Clippy remain earlier evidence;
no Rust code changed in this visualization/physics step.

Remaining: validated dimensions/masses/servo parameters, full wheel/contact
model, arm collision/supervisor/IK/grasp, sensor modelling, independent larger
MuJoCo evaluation and Pi/hardware calibration. Motor Safety remains non-learned
and motor-only; no physical driver/network publishing/training was invoked.

## Historical: actual Rust Skills/Tools connected to SLM + RL + MPC

Owner explicitly requested Rust Skills in the language-to-navigation pipeline.
The default now uses `nimo_skill_bridge`: SLM action -> Python schema/state
checks -> Rust dispatcher -> Rust navigation skill -> metric Tool -> Python
MotionTasks -> PF/OA/Coordinator + MPC -> final pose control -> motor-only Safety
-> simulation. Python no longer directly converts generated distances/angles;
Rust returns those controller requests. A returned request is not task completion;
Python retains task/control feedback. No motor transport or complete persistent
Rust task engine is claimed.

Added Rust navigation skills, metric tools, strict JSON dispatcher and local
executable. The frozen action registry is mirrored in `skills/action_schema.json`
with parity testing. Reused the existing crates; fixed their blocking motion
module wiring and backward/rotation syntax/field errors so they compile.
Existing interaction/perception/diagnostic skills are retained; unconnected
sensor/skill adapters remain refused. No fake sensor or grasp success.

Missing/crashed/hung Rust or invalid reply rejects motion and cancels the old
task, with no automatic Python fallback. IPC timeout100ms; observation250ms
freshness includes language and Rust time. Exact STOP remains independent of
both processes; generated stop/stay use Rust. Cancellation tickets prevent
older Rust/SLM work from resuming after STOP or a newer request.

Fresh same42-case regression with actual Rust: SLM and fixed-hybrid each42/42
checks,41/41 exact neural outputs,26/26 motions,0 collisions. The one direct
STOP is excluded from model accuracy. All neural-path submissions record
`execution.backend=rust_skills`. Final CLI forward50cm and hybrid left90degree
complete, plus moving -> STOP -> brake/latch/no restart sequence. Artifacts:
`navigation/runs/slm_rust_navigation_v1/`, linked to the preceding plan with
source/schema/binary/lockfile hashes. Frozen language and policy weights unchanged.

Validation:79 Python tests (55 navigation +24 inference/Decision/data),6 Rust
tests (4 Skills +2 Tools), Clippy all-targets with warnings denied. Tested
registry drift, real executable conversions, invalid types/capabilities,
missing/broken/hung processes, stale state and concurrent STOP during Rust work.
These are authored known-schema simulation regressions, not independent99%
language accuracy or physical deployment. Rust/Python transport is local stdio;
Pi load, ROS2/STM32, LiDAR/odometry/frame/motor calibration, complete Rust task
lifecycle and vision/arm remain future work. No training or physical execution.

Build/run instructions: `brain/inference/README.md`. Detailed report:
`navigation/RUST_SKILLS_INTEGRATION_REPORT.md`. Previous Python-only stage below
is retained as historical evidence and no longer describes default dispatch.

## Historical: Python-only SLM + RL + MPC simulation handoff

Owner requested connecting the language brain to the adopted navigation stack.
Implemented `brain/inference/` and `navigation/tasks.py`: actual frozen
autoregressive SLM -> strict current `{skill,args}` validation and fresh state ->
move/turn numerical task -> PF/OA/Coordinator + MPC -> pose completion ->
motor-only Safety -> simulated motor dynamics. Optional hybrid uses the existing
frozen Decision category guidance, not a new four-way router. Rust Skills/Tools
remain owner-authored and unchanged; this is their Python reference handoff,
not a replacement task engine. No physical command transport exists here.

Supported handoff: move/turn/stop/stay. `no_action` rejects; other generated
skills return `skill_not_connected` without execution. Exact stop interrupts
bypass inference and latch E-stop. Preemption, concurrent-inference tickets,
observation expiry and explicit E-stop clear prevent old requests from resuming.
Real control ticks must continue independently while language inference blocks.

Move targets initial-body-frame displacement while holding initial heading
before MPC. Coarse navigation keeps its12cm waypoint threshold; final pose
control uses1cm/1degree tolerances and three stable low-velocity ticks. Short10cm
moves and pure turns use classical pose control directly, without RL. These
are simulation tolerances, not real calibration. Final-control obstacle
forecasting is before motor Safety; Safety remains motor-only and non-learned.

| Same42 authored synthetic cases | Checks | Exact neural output | Motion completion | Collision |
| --- | --- | --- | --- | --- |
| Frozen constrained SLM | 42/42 | 41/41 | 26/26 | 0 |
| Frozen SLM + fixed Decision guidance | 42/42 | 41/41 | 26/26 | 0 |

One direct STOP bypass is excluded from model counts. Correct refusals and
unconnected-skill outcomes count as integration checks, not executed tasks.
This known-schema suite may overlap training phrases; it does not establish
independent99% language accuracy or complete V5 human/ASR step4 evaluation.

First attempt scored41/42 and25/26 motion in both modes: backward1m around a
central obstacle timed out, no collision. Holding move heading before MPC fixed
that same case without changing weights or cases. Preserve both attempts and
source snapshots in `navigation/runs/slm_navigation_v1/integration_regression/`
and `integration_regression_v2/`; corrected plan links the earlier plan hash.

Final validation:55 navigation +18 brain/Decision/data tests =73 passed. Shared
physics preserves historical environment state/observation/reward behavior and
array aliases. Frozen SLM/Decision, PF/OA/Coordinator and accepted bundle hashes
were verified unchanged. Heading targeting is optional for existing controller
callers; historical source snapshots remain separate from today's source.
CLI forward50cm completed43 ticks (27 policy ticks); hybrid left90degrees
completed39 ticks (0 policy ticks), both stopped without collision. Real-model
move -> direct STOP -> physical braking simulation also passes, retains latch
and rejects subsequent motion. Artifacts: `cli_final_forward/`,
`cli_final_hybrid_turn/`, `stop_sequence/` under the same run directory.

Report: `navigation/SLM_INTEGRATION_REPORT.md`; run/API contract:
`brain/inference/README.md`. Remaining: independent language evaluation, owner's
Rust skill integration, sensor/frame contracts, Pi combined-load benchmarks,
ROS2/STM32/motor calibration and physical evaluation. Vision/arm/memory/full
fetch and Vietnamese remain outside this implemented handoff. No new training,
weight changes, ROS2 publishing or hardware execution.

## Historical: full-project concept and local-first deployment preference adopted

Owner defines **NIMO — Autonomous Mobile Manipulator with Lightweight Embodied
AI**: custom approximately5M generative language brain + Decision routing,
Rust Tools/Skills, adaptive perception, RL+MPC mobile navigation, classical
arm manipulation, memory and independent supervision. This is an expanded
research/system goal, not a claim that the complete robot already works.

Two target changes explicitly recorded in GOAL.md: Decision routing may bypass
SLM for Direct Tool / Known Skill / Reject paths; Pi-local runtime is preferred
and selected modules may move to the owner's private PC only after performance
measurement. This supersedes both the old always-SLM diagram and any automatic
PC-first vision assumption. No mandatory cloud; local stop/watchdog/basic
control remain independent of network availability. Full complex-task offline
capability is not claimed when its required modules only run remotely.

Navigation decision: use PF/OA -> Coordinator -> MPC -> motor-only Safety ->
future STM32/platform driver. Existing primary candidate bundle is preserved
(control_campaign_v4/candidate_bundle.json, unchanged policy + explicit MPC
transfer); MPC-trained variant remains an alternative with MPC required. Owner
leaves further navigation-only experiments aside. No runtime default/model,
source code or physical driver was changed by this architecture-doc update.

| Subsystem | Actual state versus new target |
| --- | --- |
| SLM | Custom generative4,881,920 parameters; evaluated English/closed-schema baseline retained. Phone/water-bottle/Vietnamese composite examples are future coverage |
| Decision | Existing77,736-parameter V5 skill prior; Direct Tool/SLM/Skill/Reject router and bypass runtime not implemented |
| Rust Tools/Skills | Partial owner-authored modules/mocks, e.g. simulated motion/find_object; complete task engine and hardware adapters unverified |
| Navigation/control | RL/PF/OA/Coordinator, body PID and finite-shooting MPC implemented/tested in simulation; RL+MPC adopted. No real motor control/encoder calibration |
| Vision | Adaptive Foveated YOLO26n + RGB-D/tracking is target research; no integrated perception pipeline or Pi placement benchmark verified here |
| Arm | Six-servo MG996R/PCA9685-or-dedicated-controller concept; mechanics/DOF/payload/FK/IK/trajectory/grasp integration pending |
| Memory/interaction | Six proposed memory types and programmed sound/personality; integrated memory/voice/gesture pipeline not demonstrated |
| Compute/transport | Pi 5/16GB primary runtime target; RTX 4060 Ti PC for training/optional measured offload; ROS2/network/sensors not integrated/benchmarked |
| Safety | Motor-only command checks/E-stop/watchdog seams in simulation; future whole-robot supervisor adds arm/state/trajectory checks without moving mobile obstacle arbitration into Safety |

Hardware list in GOAL.md is an owner-provided concept, not validated ownership,
mechanical compatibility or confirmed installation: MentorPi mecanum, Pi 5/16GB,
RTX 4060 Ti PC, STM32F407, RGB-D, MS200 2D LiDAR, IMU, six provisionally MG996R
servos, PCA9685/other controller, microphone/speaker, Wi-Fi/Ethernet/USB/I2C,
Linux/ROS2 Humble. Exact servo allocation/DOF, calibration, power, feedback and
OS/driver compatibility still need validation. This update performs no hardware purchase/setup.

Targets: command -> route/structured request -> validated Rust skill manager ->
perception/navigation/manipulation -> verified outcomes and memory update.
find/locate/navigate/approach/pick/return/place is a future fetch workflow. Existing
`args` schema remains; concept `arguments`, new vocabulary/destinations and new
skill names require a versioned registry/data/runtime migration, not a silent
rename or immediate capability claim. Combined current brain4,959,656 remains
below5M; vision/RL resources are separate. Independent language99% remains
unproven; simulation navigation100% is not a whole-robot or neural-only score.

Next planned work is inventory/interfaces, module and combined Pi benchmarks,
placement decision, routing/schema design, sensor/ROS2/Rust integration and
calibrated arm/base work before end-to-end fetch. No implementation or training
of these future modules is claimed. GOAL.md is the canonical expanded design;
all earlier model results, hashes, safety decisions and historical cohorts below
are preserved.

## Historical: exact MPC-trained policy evaluated without control

Owner requested evaluating the selected MPC-trained RL on its own against the
same RL+MPC and MPC-only. Freeze control_campaign_v4/mpc_seed42/updates5000.pt,
its PF/OA experts and physical configuration. Add the checkpoint's recorded
pre-fine-tuning Coordinator as reference. New paired1000 seeds130001–131000;
no training, source changes or checkpoint selection.

| Matched new1000 arm | Success | Collision | Timeout |
| --- | --- | --- | --- |
| MPC-trained Coordinator/PF/OA alone, MPC removed | 873 (87.3%) | 125 | 2 |
| Same learned weights with MPC | 1000 (100%) | 0 | 0 |
| Goal-only MPC, no learned action selection | 1000 (100%) | 0 | 0 |
| Initial Coordinator before MPC fine-tuning, alone | 939 (93.9%) | 58 | 3 |

MPC corrects127 standalone failures. Standalone before/after fine-tuning fixes25
but regresses91 cases, net-66 successes (-6.6pp), collisions58 to125. The model
was trained with MPC and this is an explicit inference configuration shift;
normal checkpoint guard remains intact. This checkpoint has not learned to
replace MPC. Current SAC has no direct imitation/distillation loss against
MPC commands. Data are consistent with control dependency; they do not isolate
MPC as the sole cause of the before/after regression, which also changes reward,
optimizers and training. Do not relabel pipeline100% as standalone RL99%.

Verified same trained-model hashes in both policy arms, recorded5000 updates,
changed actor vs recorded initial checkpoint, frozen PF/OA/weights/source,
identical fresh seeds, motor-only Safety and control absence/presence at every
step. No training or physical motor execution. All previous models/results
retained. Plan/results/verification: navigation/runs/mpc_removal_v1/; details:
navigation/MPC_REMOVAL_REPORT.md. Keep MPC in the current trained contract.
The1000-case cohort is now historical; do not tune/select on it.

## Historical: all sequential control-campaign experiments completed

Owner authorized frozen-expert Coordinator studies, axis/whole arbitration,
applied-command recovery reward, OA recovery, PID/MPC control, MPC-in-loop
training and >=1000 new final scenarios. All six step files and per-step
status/goal updates are in navigation/runs/control_campaign_v4/.

Development256 and final1000 seeds were fixed before training; three added
factor comparisons were predeclared/preselected before any final evaluation.
PF/OA stayed fixed in the factorial; old256-case tests were left historical.
18 jobs/36 snapshots,360,000 updates; same starting actor/critic checkpoint,
actor architecture, budgets and seeds across the fusion/reward factorial.
Whole decoding changes nine continuous scores to complete expert selection;
this fine-tuning comparison is not categorical SAC or proof of intrinsic
whole-policy inferiority. v4 reward scores actual reachable commands/progress,
adds safe-stall recovery, and retains separate policy objectives/old profiles.

Whole/reward/OA variants did not meet the predeclared development replacement
guard. OA recovery trials completed but did not solve standalone timeouts;
original OA was retained (development249 successes/1 collision/6 timeouts).
No Coordinator adaptation to a changed expert was necessary because OA stayed
unchanged, as conditionally specified in the plan. PID body feedback and
finite-shooting MPC are implemented in shared runtime/environment code.

| Same1000 final scenes | Success | Collision | Timeout |
| --- | --- | --- | --- |
| Original/development-selected raw RL | 936 (93.6%) | 61 | 3 |
| Original/retained OA alone | 924 (92.4%) | 17 | 59 |
| Whole-command v3 comparator | 866 (86.6%) | 48 | 86 |
| Whole-command v4 comparator | 885 (88.5%) | 98 | 17 |
| Per-axis v4 comparator, not selected on development | 954 (95.4%) | 31 | 15 |
| RL+PID transfer | 941 (94.1%) | 57 | 2 |
| RL+MPC transfer, frozen primary | 1000 (100%) | 0 | 0 |
| RL trained with MPC in loop | 1000 (100%) | 0 | 0 |
| Goal-reference MPC, no neural action selection | 1000 (100%) | 0 | 0 |

MPC fixes64 raw-RL failures with no regressions in this cohort. Goal-only MPC
also succeeds perfectly, so these results demonstrate control contribution,
not99% neural accuracy or a necessary RL contribution to this simple task.
All MPC-trained development candidates tie transfer at256/0/0, retaining the
transfer incumbent as primary. No final-result-based model switch was made.
Separate candidate_bundle.json and trained_control_bundle.json record this
explicit distinction. Existing checkpoints/bundles and SLM/Decision unchanged.

56 fresh tests pass (46 navigation+10 brain/data), plus CLI whole+MPC train/eval,
80 randomized control states,36 snapshot/budget/hash checks,1000 unique scene
geometries and actual-model controller/env parity. Max of15 measured PC calls
about1.6ms; Pi unmeasured. Safety remains motor_only. No driver/encoder/motor
execution or hardware calibration. Single-static-obstacle idealized simulation
only. Full protocol/results/limits: navigation/CONTROL_CAMPAIGN_REPORT.md and
navigation/CONTROL_PIPELINE.md. Standalone OA recovery and neural-only99% remain
open; do not reuse the new test cohort for further tuning.

## Completed: OA and Coordinator improvement, with remaining arbitration risk

Owner requested improvements to OA and learned authority. Failed v2 attempt
retained: three from-scratch80k-update OA candidates scored0/128 development
successes (128/128/126 timeouts;0/0/2 collisions). Stopped early Coordinator
jobs before any final evaluation; see avoidance_authority_v2/stopped.json.

v3 retry warm-starts previous actor/critics/targets, with fresh replay and
optimizers, alpha0.05, actor LR0.0001; snapshots10k/30k/60k per seed42/7/123.
Three nominal training resets per one feasible static encounter. New explicit
motor_anticipatory_v3 adds softer reward-only risk cost1*q², OA total collision
cost200/step cost0.02, and Coordinator relative-expert-risk alignment. Original
policy-specific rewards/profiles preserved; PF/SLM/Decision and motor-only
Safety unchanged. No runtime obstacle veto or forced authority selection.

Development91001–91128 selects OA seed123/10k (120/3/5 vs old109/19/0), then
Coordinator seed42/60k (123/5/0 vs incumbent111/14/3). Choices frozen before
final93001–93256. All18 snapshots, logs and source snapshots preserved in
navigation/runs/avoidance_authority_v3/.

| Final paired256 arm | Success | Collision | Timeout |
| --- | --- | --- | --- |
| Old OA alone | 230 (89.84%) | 26 | 0 |
| New OA alone | 240 (93.75%) | 3 | 13 |
| Old OA + old Coordinator | 234 (91.41%) | 22 | 0 |
| New OA + old Coordinator | 218 (85.16%) | 14 | 24 |
| New OA + fine-tuned Coordinator | 242 (94.53%) | 14 | 0 |

Bundle gains8 successes/+3.125pp and reduces8 collisions versus incumbent,
fixing17/regressing9 cases. Adapting Coordinator to new OA removes24 timeouts
versus transfer-only composition but leaves14 collisions. OA alone is safer:
new Coordinator converts12 OA successes to collisions while rescuing14 OA
failures. Do not describe the new Coordinator as dominating OA or reaching99%.
Prioritize reducing arbitration risk; neither candidate is motor-ready.

39 navigation +10 brain/data tests pass. Actual selected-model controller/env
command parity, source/snapshot/baseline hashes,18 update/step budgets and
selection/final identity verified. New candidate_bundle.json records individual
checkpoint profiles/hashes; existing bundles/checkpoints untouched. No motor
execution or hardware validation. Full equations/failure/selection evidence:
navigation/AVOIDANCE_AUTHORITY_REPORT.md and navigation/REWARDS.md. Next work
uses development/generated analogues, not the now-historical final seeds.

## Completed: fixed-update Coordinator information ablation

Owner asked what to do after extra state increased collisions. New experiment
coordinator_state_ablation_v1 freezes PF/OA, reward and motor-only Safety.
Two47-input networks share initial weights per training seed42/7/123:
full47 receives environment cues; masked30 zeros indices30:47 in both replay
and inference. This isolates extra information without changing network size.
Each arm receives exactly40,440 gradient updates/40,503 environment steps,
batch64, warmup256. Episode/reset counts may differ with learned trajectories.
Masked checkpoints use a research-only stage/schema so normal loading cannot
silently omit their input mask. Historical30-input models are preserved.

Plan fixed before training: select final checkpoint per arm on development
seeds81001–81064 by success/collision/timeout/seed-order; then evaluate selected
arms, historical incumbent and OA on untouched seeds82001–82128. No reward
changes, forced obstacle gates or final-test checkpoint tuning. Artifacts and
source snapshot: navigation/runs/coordinator_state_ablation_v1/.
All six trainings completed with exact budgets and identical initial actor
hashes per seed. Development masked30 successes seed42/7/123=59/52/58;
full47=58/62/58 (of64). Select masked30 seed42 and full47 seed7 before final.
On128 new paired cases: full47=117 successes/9 collisions/2 timeouts (91.41%);
masked30=109/17/2; historical30=109/17/2; OA=111/17/0. Full47 fixes12 and
regresses4 successes versus either Coordinator comparator, net+8 (+6.25pp).
Benefits vary across seeds; do not attribute the earlier regression solely
to too few updates. Preserve state and keep full47 seed7 as the latest offline
candidate, not a hardware release.9 collisions and2 timeouts remain;99% has
not been reached. Seven collision cases and two timeout cases also fail under
OA; two Coordinator collisions have a successful OA-only counterpart.

31 navigation tests +10 brain/data regressions pass. Mask preservation/input
validation/selection self-checks, exact budgets, schema rejection and source/
expert hashes verified. Candidate bundle and full report:
navigation/STATE_ABLATION_REPORT.md. Next investigate shared OA failures and
remaining arbitration failures on development data, retaining motor-only
Safety. Do not tune on these final seeds.

## Coordinator environment state v2 — implemented, tested, candidate underperforms

Owner requested explicit environment state for Coordinator. Original OA24
already included obstacle geometry/relative velocity. New input47 retains
OA24+PF3+OA3 and adds17 explicit cues: three obstacle records of presence,
surface clearance, signed closing speed, constant-velocity TTC and braking
reserve, plus current robot stopping distance/time. Shared observation builder
is used by environment and controller. No future labels or simulator oracle.
Safety remains motor-only, with no obstacle command override. PF/OA and
SLM/Decision checkpoints are unchanged. Coordinator schema is versioned;
normal loader rejects historical30-input Coordinator weights rather than
silently changing their inputs. Historical reproduction uses stored snapshots.

Frozen latest motor-role PF/OA; Coordinator trained from scratch for300
episodes, seed42, same reward/config as previous motor-only campaign.
32,605 environment steps/32,542 updates; previous Coordinator had40,440
updates, so equal episode budgets do not imply equal gradient-update budgets.
Final checkpoint, no test-based selection. New paired seeds70001–70064:

| Arm | Success | Collision | Timeout |
| --- | --- | --- | --- |
| Historical30-input Coordinator | 59/64 (92.19%) | 5 | 0 |
| New47-input Coordinator | 53/64 (82.81%) | 11 | 0 |
| Frozen OA only | 55/64 (85.94%) | 9 | 0 |

This experiment does not improve accuracy or establish that environmental
state is inherently harmful. One training seed and changed input size give
limited evidence. Do not promote the candidate or claim99%; next improvement
needs a separate development cohort and controlled training/normalization
experiments. These are task-success rates, not language accuracy.

31 navigation tests and10 brain/data regression tests pass. Training source
hashes and frozen expert hashes verified; source snapshot, plan, full step
traces and result in navigation/runs/coordinator_environment_v2/. Details and
feature equations: navigation/COORDINATOR_STATE.md. No real motor execution.

## Motor-only Safety and Coordinator reward — implemented and trained

Owner clarified Safety must only validate motor commands, not learn RL or
perform obstacle arbitration. Earlier predictive collision gate exceeded that
role. New default Config.safety_mode=motor_only calls deterministic
motor_limits(command,current_velocity,config): finite/speed/acceleration bounds,
no obstacle input. Controller cancel/E-stop/TTL/deadlines remain. Predictive
mode is explicit historical replay only; old checkpoints normalize missing
safety_mode to predictive and are rejected by motor-only config matching.

OA/Coordinator now own collision avoidance. Simulator detects swept collisions
and terminates/penalizes the episode rather than silently stopping the command.
No real motor commands are sent. Body-twist limits are not verified wheel
RPM/current/thermal hardware interlocks; physical driver remains unimplemented.

New profile motor_arbitration_v1 retains separate PF/OA source rewards; central
Coordinator adds soft costs .5*risk*mean((a-aOA)^2) and
.1*(1-risk)*mean((a-aPF)^2), on top of its existing task/collision/recovery
objective. These affect training reward only; no inference-time forced switch.
37 tests pass, including motor-only pass-through near an obstacle, exposed
collision penalties, alignment gates and rejection of implicit Safety changes.

Fresh PF/OA/Coordinator300 episodes each, seed42, declared final seeds60001–60064;
plan/source hashes frozen in navigation/runs/motor_role_campaign_v1/. Evaluate
new vs old frozen models under the SAME motor-only environment, explicitly
marking the old models' cross-Safety transfer. Since all branches are retrained
and Safety changed, this is not an isolated Coordinator-loss ablation. Prior
shielded percentages cannot be directly compared.

All three300-episode stages completed. On the same64 motor-only scenarios:

| Mode | Old models transferred: success / collision | Retrained: success / collision |
|---|---:|---:|
| PF only | 49 / 15 | 52 / 12 |
| OA only | 55 / 9 | 57 / 7 |
| Equal fusion | 52 / 12 | 57 / 7 |
| Coordinator | 52 / 12 | 57 / 7 |

Every arm0 timeouts. New Coordinator success89.06%, collision10.94%; fixes6
and regresses1 relative to old transferred Coordinator. This is not hardware-
ready or evidence that Coordinator improves over OA, which ties57/64 here.
Old models were loaded using their recorded predictive config, then explicitly
tested under the changed motor-only environment; no silent checkpoint config
substitution. All actual evaluation steps asserted no collision_guard reason.

37 tests pass. Source/script hashes,300 episodes per stage, model profiles,
motor-only config and outcome accounting verified. New models:
`navigation/runs/motor_role_campaign_v1/{pf,oa,coordinator}/final.pt`;
`bundle.json`, `result.json`, `audit.json` preserve evidence and absent motor
backend. Detailed role/reward report: `navigation/MOTOR_SAFETY.md`. Earlier
shielded zero-collision results are historical and cannot certify these models.

## Coordinator success-rate improvement — complete

Owner requested increasing navigation accuracy (task success, not language
exact match). Prior Coordinator failed at30005/30006/30025 with184–270 Safety
interventions; OA alone completed two of those cases. This is diagnostic
evidence of stalled arbitration, not proof that longer training will fix it.

New declared experiment `navigation/runs/coordinator_improvement_v1/`: keep
PF/OA, `usv_policy_v1`, physics and Safety fixed; train three fresh Coordinator
seeds42/7/123 for300 episodes each, horizon300, batch64, warmup1000. Only final
checkpoint per run is eligible. Select on64 new development seeds40001–40064,
requiring no extra collisions/no loss of successes vs original Coordinator;
maximize successes then fewer collisions, baseline on ties. Freeze choice before
128 new final seeds50001–50128. Preserve all outcomes including regressions.
Plan and source/expert hashes saved before training; no robot motor commands.

Verified development results: baseline55/64; new seed42=53/64, seed7=56/64,
seed123=54/64; every candidate0 collisions. Chosen seed7 final checkpoint
before opening final128 scenarios. Final baseline106/128 (82.81%), selected
111/128 (86.72%); fixed8, regressed3, net+5 successes (+3.91 percentage points).
Both0 collisions; timeouts22→17. Safety interventions5320→4063; mean duration
12.78→11.71s; selected minimum recorded clearance.08060m. Results are on the
same new128 cases, not directly comparable to earlier29/32 percentages.

Selected checkpoint: `navigation/runs/coordinator_improvement_v1/seed7/final.pt`.
All three new runs completed300 episodes. PF/OA weights, rewards, model sizes,
physics and Safety remained fixed.33 tests pass. Evidence: experiment plan,
all training logs/configs, selection.json frozen before final.json, and paired
failure counts. This measures budget/seed search improvement, not equal-compute
causal attribution or a99%/real-world guarantee. Coarse12cm goal acceptance,
precise10cm/turn Skills and Rust/ROS2/motor integration remain unresolved.

Post-hoc fixed OA-only reference on the same128 final scenarios scored117/128
(91.41%),0 collisions,11 timeouts. This diagnostic did not change the frozen
Coordinator selection. Improved Coordinator still trails OA here; do not claim
it is the best mode or silently remove Coordinator from the architecture.
Detailed report: `navigation/IMPROVEMENT_REPORT.md`.

## Policy-specific reward port — implemented and trained (2026-12-06)

Owner explicitly requested separate PF/OA/Coordinator reward and penalty
functions as in USV. Implemented `navigation/rewards.py`, versioned as
`usv_policy_v1`; keep `legacy_shared_v1` for exact historical replay. Snapshot
of pre-change Python source stored with campaign v1.270 actual legacy
transitions match archived state/reward/termination. Seven new reward tests
pass, including actual source PF/OA arithmetic and central-risk equation parity.

Formula/units/mode-gate mapping is explicit in `navigation/REWARDS.md`:
retain source coefficients, use source-equivalent distances via scale.1,
footprint clearance mapping, yaw->wz,3-D normalized action cost, holonomic
translation recovery, bounded STOP penalty with actual STOP maximum1.
Patience remains10 steps; risk-OA remains disabled by source default; direct/
blend-specific penalties are implemented/tested but gated off in central mode.
No disturbance or residual term. Safety/dynamics/SAC/SLM remain unchanged.

New default profile saved in checkpoints/manifests and per-step reward_terms/
reward_counters. Coordinator training rejects old-profile experts. Fresh150
episodes per branch, seed42, same training budget as campaign v1; compare
frozen new vs legacy models on identical new test seeds30001–30032. Source
hashes/coefficients were frozen before outcomes. Logs/checkpoints in
`navigation/runs/policy_reward_campaign_v1/`.

### Verified paired outcome

All three stages completed150 episodes with profile `usv_policy_v1`, then
compared against original legacy-profile final models on seeds30001–30032:

| Mode | Legacy success | Policy-specific success | Fixed / Regressed | New collision / timeout |
|---|---:|---:|---:|---:|
| PF only | 27/32 (84.38%) | 28/32 (87.50%) | 1 / 0 | 0 / 4 |
| OA only | 30/32 (93.75%) | 31/32 (96.88%) | 1 / 0 | 0 / 1 |
| Equal fusion | 29/32 (90.63%) | 29/32 (90.63%) | 1 / 1 | 0 / 3 |
| Learned Coordinator | 29/32 (90.63%) | 29/32 (90.63%) | 1 / 1 | 0 / 3 |

These are fresh shared scenarios, different from campaign v1's earlier
seeds20001–20032; do not describe its old27/32 Coordinator as the matched
baseline for this new29/32. No post-test coefficient/model selection occurred.
New Coordinator mean duration10.94s, mean CTE RMSE.04336m, minimum recorded
footprint clearance.08061m,703 Safety interventions. Zero collisions includes
Safety, not proof of policy-only or physical avoidance. OA has a higher point
success rate than Coordinator here; no claim that learned coordination always
improves the specialists. Only one training seed and32 simulator cases.

32 unit/regression tests pass. Actual source PF/OA/risk equations checked;
270 archived legacy transition parities and3,500 actual Coordinator reward
telemetry sums verified. New PF/OA/Coordinator gradient updates16422/23269/19145.
Each step exposes reward_terms and counters; all model profiles/source/expert
hashes verified. New models: campaign `{pf,oa,coordinator}/final.pt`;
`comparison.json` preserves fixed/regressed counts and per-stage hashes.

This completes the requested reward-function migration, not hardware readiness.
No disturbance, SLM/Decision changes or physical motor commands. Existing coarse
12cm waypoint tolerance,10cm Skill limitation and motor/ROS2 integration gaps
remain. Full equations and mapping limits are in `navigation/REWARDS.md`.

## Vehicle-control training — completed campaign v1 (2026-12-06)

Owner confirmed desired chain: user→SLM+Decision Model→Skill→RL+control→Safety
→UGV motor. Language checkpoints remain frozen; actual training in this campaign
covers RL/control in simulation, not jointly trained SLM or physical motors.
Fresh PF150 episodes, OA150, then frozen-expert Coordinator150; seed42,
horizon300, batch64, warmup1000. Final checkpoints and predeclared test seeds
saved under `navigation/runs/control_campaign_v1/` without changing older runs.

Fixed paired evaluation seeds20001–20032: PF-only21/32 success, OA-only26/32,
equal fusion25/32, learned Coordinator27/32 (84.38%); all modes0 collisions,
Coordinator5 timeouts. Every mode uses Safety. Clear-route PF development12/12.
Total53,310 environment steps and53,121 gradient updates. One training seed,
two forward-route waypoints and one static obstacle per test case; no physical
robustness claim. Five Coordinator timeouts show heavy collision-guard stalling.

Actual loaded NavigationController+Safety1m clear rollout completed at .09297m
error under the current12cm acceptance. A10cm goal is already complete at reset;
this mismatch is explicitly recorded, not counted as valid10cm movement.
Precise distance/heading/turn Skills, arbitrary poses and dynamic obstacles
need appropriate tolerances/control/training before use. Existing Rust modules
remain mock; ROS2/IPC/motor and real sensor/footprint/braking calibration are
not integrated. No commands were sent to a physical robot.25 tests pass.

Trained PF/OA/Coordinator `final.pt` files and component hashes are listed in
the campaign `pipeline_manifest.json` (motor_backend=null, end_to_end_validated=false).
Detailed results: `navigation/TRAINING_REPORT.md`. Language/V5 remains paused;
pending independent human/ASR evaluation is unchanged. Do not deploy v1 weights.

## Navigation workstream — architecture port complete (2026-12-06)

Owner requested transferring `usv_multi_policy_rl` architecture for NIMO waypoint
following, collision avoidance and Coordinator, excluding disturbance. Added
`navigation/` Python controller/simulator inside this project; no alternative
Rust crate/runtime, USV modification, copied USV weights or disturbance branch.
Reuse original USV Actor/Critic source and core SAC equations, adapt observations
and actions to bounded mecanum body velocities. PF9→3 and OA24→3 supply advice;
Coordinator30→9 yields per-axis PF/OA/STOP authorities, followed by independent
Safety. SAC expert training precedes frozen-expert Coordinator training.

Delivered CLI training/evaluation, ordered waypoints, relative metric circles,
speed/acceleration limits, swept collision checks, stale/invalid-perception
failure handling, task/inference deadlines, cancel and E-stop latch. Runtime
returns `[vx,vy,wz]` only; no actuator publishing. Real limits/frame/footprint/
braking parameters remain uncalibrated. All defaults are simulator assumptions.

15 navigation tests plus10 existing Decision/data tests pass. Three-stage
final-source smoke trained each stage2x64 steps,113 gradient updates/stage,
saved/loaded checkpoints and called actual NavigationController. Paired3-seed
300-step simulation evaluation: every mode0 successes,0 collisions,3 timeouts.
This verifies pipeline execution, NOT useful learned navigation. Actor parameters
total18,654, separate from SLM+Decision. Source/expert hashes preserved.

Evidence/commands/limitations: `navigation/README.md`,
`navigation/NAVIGATION_STATUS.md`, `navigation/source_manifest.json`,
`navigation/runs/port_smoke_v2/`. Existing SLM, Rust Skills/Tools and source
USV repo remain unchanged. ROS2/IPC bridge, actual odometry/metric perception,
wheel calibration, full training, independent benchmark and hardware validation
remain pending. No robot commands were sent. V5 human/ASR evaluation still pending.

## V5 follow-up step 4 — prepared, awaiting external data (2026-12-06)

Repository search found no independent human-authored reviewed dataset or real
audio/ASR test set. Existing test data is synthetic and observed during
development. Asked the owner for paths to any available human/ASR data.
Do not mark step4 evaluated or manufacture human authorship/ASR measurements.

Frozen comparison plan: `brain/evaluation_reports/nimo_v5_step4/plan.json`,
with unchanged V4.3 JS00 baseline and step3 smoothing seed42 epoch10 Decision
checkpoint hashes, category alpha1 and floor mix.02. No final-test-driven
checkpoint/alpha/seed changes. Both checkpoint hashes freshly verified.
`status.json` explicitly records independent evaluation=false and missing data.
Input/provenance/labeling/evaluation handoff: `brain/NIMO_V5_STEP4_README.md`.
No model scoring on new human/ASR data has occurred, because none is available.
Pi and physical tests remain unperformed.

Consolidated comparison: `V5_FOUR_STEP_REPORT.md`. It distinguishes step1's
95.60% regression, step2's dataset construction, step3's97.50% regression and
90.12% diagnostic tie, and step4's unmeasured independent result. It includes
the step1 missed-stop6/40 vs step3/baseline8/40 tradeoff, parameter budget,
paired metrics and evidence paths. >=99% independent accuracy remains unmet.

## V5 follow-up step 3 — complete (2026-12-06)

Predeclared control (cross entropy smoothing=0) vs smoothing=.05 on both intent
and category training losses, unchanged 77,736-parameter Decision Model and
V4.1 training data. Three seeds per arm: 42, 7, 123. Fixed 30 epochs, patience30,
8192 sampled features/epoch, batch64, lr=.001, category weight=.3. Both arms
use the same schedule; historical 100-epoch-scheduler pilots are not matched
controls for this experiment. CUDA runs are not assumed bitwise reproducible.

Evaluate saved epochs5/10/20/30, category/skill guidance, alpha .25/.5/1/2 on
selection only (193 candidates including baseline). Original exact/safety
constraints apply; rank by equal-weight family exact, micro exact, macro,
smaller alpha, earlier epoch, baseline on ties then declared arm/seed order.
Freeze all per-run/global choices before opening diagnostic for scoring.
No new data in gradient training; both dev splits excluded by unchanged
training/source hashes and step2 text/feature/skeleton checks.

Implementation: opt-in `--label-smoothing` on existing trainer (default0
preserves old loss); additive `decision/run_nimo_v5_step3.py` reuses the current
SLM/codec/fusion/metrics and writes plan before training or model scoring.
Ten unit tests pass, including unequal-family weighting and safety/fallback
selection. Report directory: `brain/evaluation_reports/nimo_v5_step3/`;
driver log: `brain/nimo_v5_step3.log`; six new checkpoint directories use
`brain/checkpoints/nimo_v5_step3_{control,smooth}_seed{42,7,123}/`.

### Verified results

All six runs completed all30 epochs with8,996 original training features.
Selection evaluated193 candidates before diagnostic scoring. Chosen only from
selection: smoothing=.05, seed42, epoch10, category guidance alpha=1.
Checkpoint: `brain/checkpoints/nimo_v5_step3_smooth_seed42/epoch_010.pt`.
Combined neural parameters remain4,959,656. SLM and all frozen/source data
hashes unchanged. `plan.json`, `selection.json` and `complete.json` preserve
the declared search, frozen choice and identities. No diagnostic-driven retuning.

| Split | SLM constrained exact | Selected hybrid exact | Fixed / Regressed | Missed stop, SLM -> hybrid |
|---|---:|---:|---:|---:|
| New selection | 150/162 (92.59%) | 157/162 (96.91%) | 7 / 0 | 0/8 -> 0/8 |
| New diagnostic | 146/162 (90.12%) | 146/162 (90.12%) | 2 / 2 | 0/8 -> 0/8 |
| Legacy validation | 684/702 (97.44%) | 694/702 (98.86%) | 11 / 1 | 0/8 -> 0/8 |
| Legacy dev | 94/98 (95.92%) | 94/98 (95.92%) | 0 / 0 | 2/6 -> 2/6 |
| Regression | 1944/2000 (97.20%) | 1950/2000 (97.50%) | 9 / 3 | 8/40 -> 8/40 |

Equal-weight family exact: selection90.10% ->94.17%, diagnostic90.00% ->90.00%.
Both-state exact: selection72->77/81, diagnostic73->73/81, regression968->971/1000.
Selection unexpected actions2->0 and unavailable-arm predictions1->0.
Diagnostic/regression both counts remain0. Legacy dev unexpected actions remain2.
Regression invariant agreement slightly decreases731->730/740 despite better
both-state exact. Wrong rejection reasons remain diagnostic4 and regression5.
Regression macro exact94.23%->94.62%; diagnostic macro90.86%->91.90%.

| Training arm / seed | Selection-selected epoch / mode / alpha | Selection exact | Diagnostic exact | Diagnostic family exact |
|---|---|---:|---:|---:|
| control /42 | 5 /skill /.5 | 156/162 | 146/162 | 90.00% |
| control /7 | 5 /category /.5 | 156/162 | 146/162 | 89.06% |
| control /123 | 5 /category /.25 | 154/162 | 149/162 | 90.62% |
| smoothing /42 | 10 /category /1 | 157/162 | 146/162 | 90.00% |
| smoothing /7 | 5 /category /2 | 157/162 | 146/162 | 89.17% |
| smoothing /123 | 10 /skill /2 | 155/162 | 146/162 | 89.58% |

Do not switch to control seed123 based on diagnostic: the global selection was
frozen first. Smoothing improves selection in these runs but does not establish
a diagnostic benefit. Selected diagnostic corrections are the two arm-state
rows of an activity-status question; regressions are two rows of praise
misclassified as follow. This is a material behavioral regression despite
unchanged aggregate exact and tracked rejection-only unexpected-action count.
Diagnostic has16 remaining wrong rows: item roles8, emotion4, missing slots2,
unsafe rejection reasons2. Preserve predictions/errors rather than training
on diagnostic rows or copying them into a new training family.

SLM raw/constrained results are separate; hybrid decoder is constrained only.
Regression SLM raw1943/2000, constrained1944/2000. Synchronized batch wall time
for2000 rows: SLM1.531s vs hybrid1.576s (decision included), without warmup;
not request p50/p95 or Pi latency. Ten unit tests pass; candidate accounting,
six training configs, checkpoint hashes and final data identities verified.
Detailed artifacts: `brain/evaluation_reports/nimo_v5_step3/` includes all
selection candidates, per-run logs, fixed predictions, metrics and error analyses.

Decision: keep V4.3 JS00 as primary baseline and the new hybrid as an experimental
candidate. Goal>=99% remains unmet. No independent human test or hardware
validation. Next: human review/independent test preparation and, if further
development is authorized, new training families with explicit holdout exclusion;
do not label further development on these observed splits as independent evidence.

## V5 follow-up step 2 — complete (2026-12-06)

Frozen `brain/data/nimo_v5_development_v1/` before any new-set model scoring.
AI-authored synthetic development data; human label review is pending. This
is not an independent final test, ASR or hardware evidence.

| Split | Author-defined families | Distinct utterances | Paired-state rows | Requested skills |
|---|---:|---:|---:|---:|
| selection | 20 | 81 | 162 | All 16 |
| diagnostic | 20 | 81 | 162 | All 16 |

Contrast families cover find/fetch/remember/look, pick vs camera orientation,
stop/stay/activity, negated retrieval, missing arguments, narration, unsupported
and unsafe requests. Whole contrast families remain in one split. Each utterance
has arm=true/false, with no_action:unavailable for unavailable manipulation.
Slot variants are correlated. Each split has only four stop utterances/eight
rows and one greeting/approach/follow wording: a limited development pilot.

Verified schema, pairs, Decision byte limits and actual tokenizer/SLM supervised
context limits. Scanned all 30 existing instruction JSONL files, including
historical train/val/test, prepared V4.1, challenge and regression. Zero matches
against these sources or across new splits for normalized text, normalized
Decision color-object-masked features and canonical skeletons masking schema
argument values. Author family IDs and exact skeletons are separated; this
does NOT prove semantic/paraphrase-family independence from historical data.
All 30 source hashes remain unchanged. Eight tests passed: three development
integrity checks plus five existing decision checks.

Files: `selection.jsonl`, `diagnostic.jsonl`, `families.json`, `manifest.json`.
SHA256 selection: `17b2254f5c3d7d1b3f523b27c641cc294be00de088d0d11a8c7787c925389f90`.
SHA256 diagnostic: `93cef9666832937e57b96a64c7d6662426a17193076f4e5fe076bd6d8fdf6e5c`.
Manifest records counts, authorship, split roles, limitations and all source,
file, generator and tokenizer hashes. Generator refuses existing output.

Construction: `python -m data.freeze_nimo_v5_development` (already executed;
do not overwrite frozen v1). Verification:
`python -m unittest data.test_nimo_v5_development decision.test_nimo_v5 -v`.
Label/evaluation protocol: `brain/NIMO_V5_DEVELOPMENT_README.md`.
Final integrity audit: `brain/evaluation_reports/nimo_v5_development_v1_audit.json`.

Step 3 excludes BOTH splits and their family siblings from gradient training.
Use selection only for choosing checkpoints/guidance, freeze config before
diagnostic scoring and report equal-weight family exact alongside micro/macro,
both-state exact, error/safety counts and Fixed/Regressed. Any uncertainty
resampling must use whole families. No inference, retraining or selection on
these new splits has run; no new-set accuracy/99% claim. Old datasets, SLM
and Rust code remain unchanged.

## V5 follow-up step 1 — complete (2026-12-06)

Owner authorized sequential development with results reported and GOAL.md /
PROJECT_STATUS.md updated after each step. First isolate checkpoint selection:
repeat seed42 with identical epochs=100, patience=15, batch=64, samples=8192,
lr=.001, category loss=.3; preserve every epoch in a new run directory.
Keep original standalone early stopping so additional evaluation cannot extend
training or change the stopping criterion. Reproduction check failed: historical
seed42 stopped at 23/best8, new run stopped at 44/best29 and weights differ.
Do not claim an identical historical trajectory or causal comparison against
that earlier run. Compare standalone-best and hybrid selection within the same
new 44-epoch trajectory instead. Select epoch, category vs
skill and alpha on the 702-row validation only, with original safety/exact
constraints, then exact, macro, smaller alpha and earliest epoch on ties.
Alpha zero remains eligible. Freeze selection before dev/regression.

Scope: trainer gains opt-in `--save-epochs` only; additive selector
`brain/decision/select_nimo_v5_checkpoint.py` reuses existing fusion, metrics and
selection rule. No architecture/data changes, no SLM updates, no Rust changes.
Run: `brain/checkpoints/nimo_v5_hybrid_selection_seed42/`.

### Verified outcome

Saved all 44 epochs; evaluated 353 validation candidates (44 x 8 guidance
configurations + alpha-zero baseline). Frozen selection: epoch27, skill guidance,
alpha=1; same-run standalone selector chooses epoch29, whose calibration also
selects skill alpha=1. Both have validation exact 696/702 and macro 98.96%;
epoch27 wins the earliest-epoch tie. Thus there is no validation accuracy gain
over the matched standalone checkpoint; do not attribute the improvement over
the historical pilot to checkpoint selection alone.

| Split | SLM baseline | Same-run standalone epoch29 | Hybrid-selected epoch27 |
|---|---:|---:|---:|
| Validation exact | 684/702 (97.44%) | 696/702 (99.15%) | 696/702 (99.15%) |
| Dev exact | 94/98 (95.92%) | 94/98 (95.92%) | 94/98 (95.92%) |
| Regression exact | 1944/2000 (97.20%) | 1894/2000 (94.70%) | 1912/2000 (95.60%) |
| Regression both-state exact | 968/1000 | 928/1000 | 941/1000 |
| Regression missed stop | 8/40 | 8/40 | 6/40 |
| Regression unexpected / unavailable arm | 0 / 0 | 0 / 0 | 0 / 0 |

On regression, joint selection fixes 19 and regresses 1 against matched control
(net +18 rows). Against SLM, it fixes 8 and regresses 40 (net -32). Macro exact:
control 92.90%, joint 93.65%, SLM 94.23%. Both new hybrids still underperform
SLM; retain V4.3 JS00 as the primary baseline. Reaching 99.15% on legacy
validation does not meet the independent >=99% target. Searching 353 candidates
adds selection pressure on the same small development set. This step does not
establish checkpoint selection as the sole cause of generalization failure.

Verification: five unittest cases passed; all 353 candidate counts, six final
report accounting identities, frozen checkpoint hash and unchanged SLM hash
checked. Model size remains 4,959,656. Full evidence in
`brain/evaluation_reports/nimo_v5_hybrid_checkpoint_selection/{selection.json,step1_report.json}`;
control/joint reports in `brain/evaluation_reports/nimo_v5_checkpoint_{control,joint}_{calibration,dev,regression}/`.
New run records source/environment provenance and the historical reproduction
mismatch. No datasets or Rust files were changed. Next step is a separate
family-disjoint development set/protocol; independent human-authored final
test, Pi and physical testing remain pending.

## 1. Current state at a glance

| Component | Status |
|---|---|
| Custom Transformer + tokenizer + ActionCodec | Implemented; trained on user's GPU |
| Domain language pre-training and scratch control | Completed (one reported run per arm) |
| Semantic / argument training | Completed; substantial improvement on synthetic regression |
| Joint instruction training | Completed |
| Paired sampling / JS consistency experiment | Completed; JS00 currently best regression baseline |
| V5 auxiliary Decision Model | Extracted locally; GPU training/calibration/evaluation completed; no demonstrated aggregate regression improvement |
| Rust Skills and Tools | Owner developing manually; completion/compilation status not verified |
| Independent human-authored benchmark | Not yet available |
| Quantization and Raspberry Pi SLM deployment | Not yet measured/verified |
| Full voice-to-physical-task execution | Not yet integrated or validated |
| Robot arm | Planned; hardware integration not confirmed |

V5 source ZIP is now extracted in `brain/decision/`. Actual local logs and
reports exist. Preserve the V4.3 baseline; do not present validation gains as
regression or independent-test gains.

### Verified local V5 pilot — 2026-12-06

Executed the documented pilot with CUDA (RTX 4060 Ti), PyTorch 2.15.0+cu132,
8,996 deduplicated training features, no transformed validation overlaps.
Seed 42 stopped at epoch 23, best epoch 8. Decision has 77,736 parameters;
combined brain 4,959,656. SLM checkpoint hash remains unchanged.

Validation-only calibration selected category guidance alpha=1. Skill guidance
selected alpha=1 within its own mode. All numbers below are constrained action
exact, not Decision Model-only classification accuracy.

| Split | V4.3 JS00 | V5 category alpha=1 | Fixed / Regressed | Missed stop, baseline -> V5 |
|---|---:|---:|---:|---:|
| Validation | 684/702 (97.44%) | 694/702 (98.86%) | 11 / 1 | 0/8 -> 0/8 |
| Dev | 94/98 (95.92%) | 95/98 (96.94%) | 1 / 0 | 2/6 -> 1/6 |
| Regression | 1944/2000 (97.20%) | 1929/2000 (96.45%) | 5 / 20 | 8/40 -> 8/40 |

Regression skill guidance alpha=1: 1918/2000 (95.90%), Fixed 8 / Regressed 34.
Category hybrid both-state exact: 957/1000 vs baseline 968/1000. Unavailable-arm
predictions remain 0. Unexpected actions remain val=0, dev=2, regression=0.
18/20 regression regressions concern find_object (11 -> no_action, 7 -> fetch_object);
2 concern express -> no_action. All 11 validation corrections concern remember.
The original stop dry-run produced `{"skill":"stop","args":{}}`.

Repeated identical training/calibration with seeds 7 and 123 is complete.
Seed 7 (best epoch 9, stopped 24) selects skill alpha=1: validation 689/702,
dev 94/98, regression 1914/2000 (Fixed 4, Regressed 34). Seed 123 (best 28,
stopped 43) selects baseline alpha=0: validation 684/702, dev 94/98, regression
1944/2000. All selected configurations miss 8/40 regression stops. Seed 42
remains validation-selected among runs; selection was recorded before repeat
dev/regression evaluation in `brain/evaluation_reports/nimo_v5_seed_comparison.json`.
Three seeds do not establish broad statistical significance; no selected
guidance beats regression baseline. Repeat artifacts use `_seed7` / `_seed123`.

Four local contract tests pass; an additional real-checkpoint alpha-zero smoke
check passes. Model/trainer source matches original ZIP; evaluator adds batch
wall timing and Fixed/Regressed accounting assertion. Regression batch wall
times: SLM 1.528s, Decision 0.258s + guided SLM 1.512s = 1.770s for 2,000 rows.
Cold single passes; not request p50/p95 or Pi measurements.

Artifacts: `brain/checkpoints/nimo_v5_decision/`, logs `brain/nimo_v5_*.log`,
reports `brain/evaluation_reports/nimo_v5_*/`, source tests
`brain/decision/test_nimo_v5.py`, detailed checklist `V5_WORKLOG.md`.
No 99% result, independent final test, quantization or physical execution is
claimed. Historical design/commands below remain useful; local results here
supersede their earlier pending status.

## 2. Development environment and repository

Reported training machine: Ubuntu 22.04.5, AMD Ryzen 7 7700X, approximately 30 GiB RAM, NVIDIA RTX 4060 Ti 8 GB; user has successfully trained with CUDA. Previously reported PyTorch 2.15.0+cu132. Conda environment: `local_llm`. Verify current hardware and versions rather than reinstalling blindly.

```bash
conda activate local_llm
cd ~/hoang_nam_workplace/local_llm_assistant/brain
```

Python module commands below run from `brain/`. The intended layout (not an audited full repository listing) is:

```text
local_llm_assistant/
  GOAL.md
  PROJECT_STATUS.md
  brain/
    data/                 # raw corpora, generators, prepared datasets
    tokenizer/            # byte tokenizer and older experiments
    model/                # custom Transformer
    training/             # V2–V4.3 experimental trainers
    evaluation/           # raw / constrained action evaluators
    decision/             # additive V5 module, once extracted
    inference/            # inference development
    checkpoints/          # preserve existing run directories
    evaluation_reports/   # benchmark predictions and reports
  skills/                 # Rust, owner-written (intended separate crate)
  tools/                  # Rust, owner-written (intended separate crate)
```

The owner previously verified camera and mecanum keyboard control on the Raspberry Pi robot. Reported ROS 2 platform: MentorPi_Mecanum, Debian Bookworm, Docker container MentorPi, camera topic `/ascamera/camera_publisher/rgb0/image` (640x480 bgr8). YOLO11n NCNN was tested on a single image (~88.9 ms inference, ~40.7 ms preprocessing). These are separate hardware/vision checks, not NIMO end-to-end results or a sustained FPS benchmark. Verify real state before controller integration. No live hardware access has been performed in the document preparation.

## 3. Data and model contract

Current SLM: 4,881,920 parameters; decoder-only Transformer, embedding 256, 8 heads, 6 layers, FFN 1024, context 256, dropout 0.1, tied output embeddings. Vocabulary 326 (259 base byte/special IDs + 67 action tokens). Existing tokenizer: `tokenizer/nimo_v3b_byte.json`. Preserve action token manifest and tokenizer compatibility with checkpoints.

| Dataset | Rows / scope | Role |
|---|---:|---|
| Tiny Shakespeare | initial LM learning experiment | Historical, not NIMO robot foundation |
| NIMO V1 | 636 train / 238 val | Initial synthetic pilot |
| NIMO V2 | 2,748 train / 702 val / 702 test | Expanded 16-skill schema |
| V3b | 17,536 train | Action-token/byte-tokenizer expansion |
| V3c | 49,298 train | Contrastive wording |
| V3d | 200,696 train | Targeted data expansion |
| V3e | 218,028 train | Replay/instruction data |
| V4 language corpus | DailyDialog + deduplicated/capped V3e training utterances | Domain next-token pre-training |
| V4.1 | 218,028 replay + 4,124 new = 222,152 train (reconstructed counts) | Semantic data, reused by V4.2/4.3 and V5 Decision Model |
| Legacy validation | 702 rows / 351 paired utterances | Development/checkpoint selection |
| Old challenge | 98 rows / 49 utterances | Development; not independent |
| V4.2 frozen benchmark | 2,000 rows / 1,000 utterances | Now regression only; inspected to guide later methods |

Dataset paths: `data/nimo_v3e/{train,val,challenge}.jsonl`, `data/nimo_v3/nimo_v3e_byte/`, `data/nimo_v3/nimo_v41_byte/`, `data/nimo_v42_benchmark/{test.jsonl,manifest.json}`. V4.1 counts were verified previously on a reconstruction; confirm the actual local dataset before relying on them. Current data is synthetic, uses finite allowed arguments and paired `arm_available` booleans. Preserve all existing split files, metadata, manifests and hashes.

DailyDialog source and usage are documented in `NIMO_V4_README.md` (archive `nimo_v4_language_pretraining.zip`); comply with dataset license and attribution. The README identifies ConvLab DailyDialog as CC BY-NC-SA 4.0; verify applicable terms before any redistribution or commercial use. Prior exact normalized leakage filtering is not a guarantee against semantic/template overlap.

## 4. Experiment history and measured results

### 4.1 Early development (legacy validation)

| Version | Key method | Micro exact | Macro exact |
|---|---|---:|---:|
| V2 | BPE1024, JSON generation | 4.84% | — |
| V3a | Compact action tokens, constrained decoding | 14.67% | 4.80% |
| V3b | Byte+action vocabulary 326, expanded data | 67.95% | 75.20% |
| V3c | Contrastive dataset | 84.33% | 85.23% |
| V3d | Targeted augmentation | 90.88% | 93.50% |
| V3e | Weighted fine-tuning | 89.60% | 95.43% |
| V3f | Intent-aware objective + strict checkpoint eligibility | No eligible improvement over V3e | No eligible improvement |

Initial Shakespeare model showed large train/validation loss divergence. V2 JSON generation had poor exact and validity; the compact action-token representation and later data changes substantially improved the robot-specific pipeline. Different architectures/datasets across stages mean this history is not a clean single-variable ablation.

### 4.2 V4 family (user-reported results)

All action results below are constrained decoding. V4.1 uses epoch 100 `last.pt`, not its `best.pt` (which retained V4 initialization). V4.2/4.3 use their joint-selected `best.pt`.

| Model | Selected epoch | Val exact (702) | Val macro | Dev exact (98) | Regression exact (2,000) | Regression skill | Regression macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| V4 scratch control | 56 | 94.02% | 95.96% | 72.45% | 71.95% (1439) | 77.85% | 68.84% |
| V4 pretrained | 25 | 97.72% | 98.42% | 84.69% | 85.20% (1704) | 93.15% | 85.12% |
| V4.1 semantic | 100 | 95.01% | 97.11% | 95.92% | 93.35% (1867) | 93.55% | 92.37% |
| V4.2 joint | 19 | 96.72% | 97.85% | 97.96% | 93.85% (1877) | 94.85% | 92.62% |
| V4.3 JS01 | 82 | 95.16% | 96.35% | 97.96% | 93.10% (1862) | 95.65% | 92.78% |
| **V4.3 JS00** | **20** | **97.44%** | **97.53%** | **95.92%** | **97.20% (1944)** | **97.45%** | **94.23%** |
| V5 seed42 category alpha=1 | DM 8 / SLM 20 | 98.86% | 98.18% | 96.94% | 96.45% (1929) | 96.70% | 94.33% |

| Model | Regression raw exact | Both states correct / 1000 (constrained) | Missed stop /40 | Unexpected action on no_action | Arm unavailable predictions |
|---|---:|---:|---:|---:|---:|
| V4 control | 71.95% | 685 | 12 | 28 | 0 |
| V4 | 85.05% | 837 | 2 | 1 | 0 |
| V4.1 | 93.35% | 933 | 2 | 0 | 0 |
| V4.2 | 93.70% | 914 | 4 | 4 | 0 |
| V4.3 JS01 | 93.10% | 906 | 5 | 0 | 0 |
| V4.3 JS00 | 97.15% | 968 | 8 | 0 | 0 |

V4.3 JS00 has the highest aggregate regression exact, but **not the safest stop behavior**. It has 56 wrong rows, 51 wrong skills and 5 correct-skill wrong rejection reasons. Conditional exact among correct skills is 1944/1949 = 99.74%; this includes skills without arguments and is not a pure slot-only measure. On validation, JS00 has 14 remember errors and 4 express errors, all other skills exact. On the 98-row dev, it misses two stop rows and labels two unsafe continue-driving requests as stop rather than `no_action:unsafe`. The latter may be protective in a physical context but is still a schema-label mismatch. An independent controller must handle actual collision danger.

### 4.3 Findings and limitations

- V4 language pre-training: random initialization, next-token training on DailyDialog + robot corpus, best epoch 78, LM validation loss 1.045900; stopped epoch 86. Instruction pretraining comparison improves regression exact by 13.25 percentage points (71.95 -> 85.20). One seed per reported arm and unequal total compute; not a statistical guarantee.
- V4.1: semantic data with 35% expected sampling and auxiliary skill/argument losses improves challenge/regression, but `remember` regresses on old validation. All best checkpoints kept epoch 0; final epoch useful for diagnosis.
- V4.2: restarts from language checkpoint, uses joint replay/semantic 80/20 sampling, joint selection (75% legacy validation + 25% old dev, each mean micro/macro). Improves numerical/direction arguments, but still has systematic intent/state inconsistencies.
- V4.3: paired batches (32 utterance pairs, 64 rows), unchanged V4.1 dataset. JS loss only on invariant-target skill distributions. With weight 0.0, regression exact improves by 3.35 points over V4.2 and 4.10 over JS01. Current results support further study of paired sampling but not JS=0.1. Row marginals and training randomness may differ; repeat seeds and verify sampler/config before causal claims.
- Grammar-constrained decoding is not necessarily safer: V4.2 regression unexpected-action count increased from 1 raw to 4 constrained. Keep validation and safety independent of decoder.
- High aggregate accuracy is not evidence of general intelligence, unrestricted command understanding or physical success. Existing data are synthetic and repeatedly inspected.

## 5. Checkpoints to preserve

Paths below are relative to `brain/` and come from reported logs/commands. Verify existence locally; never overwrite these directories.

| Path | Purpose |
|---|---|
| `checkpoints/nimo_v3e_100epochs/best.pt` | Historical instruction baseline / architecture reference |
| `checkpoints/nimo_v4_pretrain/random_init.pt` | Exact random initialization for scratch control |
| `checkpoints/nimo_v4_pretrain/best.pt` | Language foundation (epoch 78) |
| `checkpoints/nimo_v4_control/best.pt` | Scratch control, epoch 56 |
| `checkpoints/nimo_v4_instruction/best.pt` | Best legacy val, epoch 25 |
| `checkpoints/nimo_v41_100epochs/last.pt` | Semantic E100, regression 93.35% |
| `checkpoints/nimo_v42_joint/best.pt` | Joint E19, regression 93.85% |
| `checkpoints/nimo_v43_js01/best.pt` | JS=.1 E82, regression 93.10% |
| `checkpoints/nimo_v43_js00/best.pt` | Primary SLM baseline, E20, regression 97.20% |
| `checkpoints/nimo_v5_decision/best.pt` | Verified local V5 seed-42 decision checkpoint, epoch 8; retain as experimental |

Keep alternate `best_micro`, `best_macro`, `best_args`, `best_loss`, `best_val`, `best_dev`, `best_pair`, `best_safety`, and `last` checkpoints where generated. Names denote selection criteria, not safety certifications. V4.3 JS00 selected epochs: micro/args/loss/best/val/pair=20, macro=68, dev/safety=69. V4.3 JS01 selected: micro/args=39, macro/val=13, loss=12, best/pair=82, dev=45, safety=42. Do not choose among checkpoints using a final test set.

## 6. V5 — Immediate implementation and experiment

**Owner decision:** do not implement the previously proposed factorized multi-head replacement for the SLM. Keep generative SLM and add a separate Decision Model that can actually influence the first skill token. A category classifier by itself does not solve errors within a category; therefore V5 learns both requested intent and category.

Source package already provided: `nimo_v5_decision_guided.zip`. Archive contents verified:

```text
decision/nimo_v5_model.py
decision/train_nimo_v5.py
decision/evaluate_nimo_v5.py
NIMO_V5_DECISION_README.md
```

V5 design: 257x32 byte embedding, Conv1d 32->48 kernel 5, BiGRU hidden 64 per direction, final hidden + max pooling (256 features), shared 256->64 layer, 16-intent and 8-category heads. Decision model 77,736 parameters; combined 4,959,656. Feature input limit 256 bytes (reject overlong input; no silent truncation). Normalize case/whitespace and mask known color-object phrases only. Learn requested intent from arm-available paired label; transfer manipulation probability to rejection when arm is unavailable. This is a soft prior, not a safety gate. Training source V4.1, deduplicated features and validation-overlap exclusion; prior reconstruction: 8,996 features from 111,076 pairs. Category auxiliary loss weight 0.3, intent 1.0. No SLM weight changes.

### 6.1 Install and train decision network

From `brain/`, if not already extracted:

```bash
unzip nimo_v5_decision_guided.zip
python -m decision.train_nimo_v5 \
    --device cuda --epochs 100 --patience 15 \
    --batch-size 64 --samples-per-epoch 8192 --lr 0.001 \
    --seed 42 --run-dir checkpoints/nimo_v5_decision
```

Use `--patience 100` if the owner wants all 100 epochs. Existing run directories are rejected intentionally. Inspect prior logs and checkpoints first; use a new run directory if a new run is required. Do not delete or overwrite runs. V5 pilot has no optimizer resume support.

### 6.2 Calibrate guidance (legacy validation only)

```bash
python -m decision.evaluate_nimo_v5 \
    --device cuda \
    --slm checkpoints/nimo_v43_js00/best.pt \
    --decision checkpoints/nimo_v5_decision/best.pt \
    --calibrate --report-dir evaluation_reports/nimo_v5_calibration
```

Alpha grid 0, .25, .5, 1, 2; compare category-only and skill-level guidance. 2% uniform smoothing avoids a hard decision mask. Alpha zero uses the original constrained evaluator. Calibration requires no increase in missed stop, unexpected actions and unavailable-arm predictions, and no loss of exact count; select by exact, macro, then prefer smaller alpha. This is a validation-based selection rule, not safety certification. Store `calibration.json` and hashes; keep all candidate metrics.

### 6.3 Evaluate selected configuration without tuning

```bash
python -m decision.evaluate_nimo_v5 --device cuda \
    --split dev \
    --calibration evaluation_reports/nimo_v5_calibration/calibration.json \
    --report-dir evaluation_reports/nimo_v5_dev

python -m decision.evaluate_nimo_v5 --device cuda \
    --split regression \
    --calibration evaluation_reports/nimo_v5_calibration/calibration.json \
    --report-dir evaluation_reports/nimo_v5_regression
```

If checkpoint paths were changed, pass the same `--slm` and `--decision` explicitly. Do not tune alpha on the regression report and present it as held-out evidence. Report `Fixed`, `Regressed`, Exact, Skill, Macro, Both, Missed stop, Unexpected, Arm unavailable and latency. `Fixed - Regressed` must equal net correct-count change. From the current baseline of 1944/2000, 36 net additional correct rows would reach 99% on this old regression set. Reaching that target would not establish 99% independent generalization.

Dry-run example (no robot execution):

```bash
python -m decision.evaluate_nimo_v5 --device cuda \
    --calibration evaluation_reports/nimo_v5_calibration/calibration.json \
    --text 'Cancel your active task immediately.' --arm false \
    --report-dir evaluation_reports/nimo_v5_manual_01
```

### 6.4 Acceptance and follow-up

- If alpha=0 wins, retain V4.3 JS00 without claiming improvement from Decision Model.
- If guidance wins calibration, verify net corrections, state robustness, no-action behavior and missed stop on dev/regression. Report any safety regression, even if overall accuracy rises.
- Keep SLM-only and hybrid results separate. A Decision Model-only skill accuracy is not end-to-end action exact unless arguments are also produced by a defined baseline.
- Do not deploy on real hardware based on this result. A new independent test and controller safety validation are still needed.

Package README retains pre-shipment verification records. Local training,
calibration, real-checkpoint evaluation and batch wall timing are now complete
as recorded above. Physical behavior, Pi latency and independent generalization
remain unverified.

## 7. Rust Skills & Tools workstream (owner developing)

The owner writes Rust manually while models train. Preserve separate responsibilities and use the existing 16 skill IDs first. Confirm actual files before editing. Proposed modules: `tools/src/{navigation,vision,camera,arm,memory,sound,emotion,system,safety,error,types}.rs`; `skills/src/` modules for the 16 actions. These paths are design suggestions, not confirmation that the files exist.

Suggested first milestones:

- Typed `ToolResult<T>` / `ToolError`, domain types, validation, and explicit mock vs hardware backends.
- Navigation primitives (forward/backward/turn/stop; lateral tools may exist but are not current SLM outputs), sound/expression, status and memory tools.
- Vision adapter to existing computer vision service; object detections with timestamp, confidence, bounding box and optional reliable distance/pose. Do not reimplement YOLO inside Rust tools.
- Skill orchestration with preconditions, timeouts, cancellation, actual result verification; no direct unbounded motion from language output.
- `stop` and emergency stop must cancel active navigation/manipulation independently of decision/SLM success. `no_action` must not be treated as authorization to continue unsafe active motion.
- Arm-dependent skills must return unavailable until a verified arm/controller is present. Mock tests cannot establish actual grasp/navigation success.

Current physical robot checks are limited; the precise Rust implementation, tests, ROS2 bridge, Python/Rust ABI/IPC and end-to-end deployment are not confirmed. Do not create an alternative runtime crate or replace the owner's code unless requested.

## 8. Open blockers and planned research work

1. **Missed stop:** JS00 misses 8/40 regression stop rows. Need large independent stop/negation test, clarify stop vs stay/status semantics, and an independent stop/collision path. Never use the SLM or Decision Model as the only emergency mechanism.
2. **Intent robustness:** residual remember/find/no_action and interaction confusions; diagnose by template family, not merely dataset volume. Preserve argument gains and state correctness.
3. **V5 pilot failed to improve regression:** validation-selected seed42 guidance fixes 5 but regresses 20 rows; seed7 also regresses, seed123 selects alpha zero. Diagnose intent generalization, negation and standalone-head vs fusion selection before another experiment. Retain baseline and all failed results.
4. **Independent evaluation:** current benchmark reused; collect human-authored and speech/noisy inputs, freeze final test before selection. Report paired utterance rather than treating duplicated arm states as independent.
5. **Research controls:** repeat seeds, compare simple baselines (rule-based, TF-IDF classifiers, small learned intent+slot baseline), measure parameter/runtime budgets and verify equal-compute claims. Current architecture novelty is not established by existing results alone.
6. **Edge deployment:** export/quantization compatibility, measure CPU latency p50/p95, memory, file size, power and accuracy at FP32/INT8/INT4 on Pi. None measured for NIMO yet.
7. **Hardware:** offline voice, real-time shared perception, navigation/obstacle avoidance, audio/memory, arm installation and safe integration. Simulation and physical task test harness still needed.

## 9. Instructions for the next coding session

Read `GOAL.md`, this file, and relevant existing source/README before editing. Inspect actual `git status`, existing paths, checkpoint metadata, and recent logs. Treat reported paths/configurations as starting points, not permission to overwrite. Keep all prior experiments reproducible. Work on the immediate V5 task first; no new architecture branch or dataset expansion unless evidence warrants it and the owner agrees. Preserve Rust scope and generative SLM.

Suggested next actions:

- [x] Verify V5 ZIP extracted and required V4.1 dataset / V4.3 checkpoint exist.
- [x] Train Decision Model and save logs/config/metrics.
- [x] Run calibration and fixed-config dev/regression evaluation.
- [x] Compare baseline vs category/skill guidance; analyze corrected/regressed samples, missed stop, and state consistency.
- [x] Record actual results here, including failed experiments and any modified files.
- [ ] Plan independent human-authored benchmark and real hardware safety tests.

When updating this file, distinguish **verified local results**, **source-level checks**, and **future design targets**. Do not claim tests or work that were not actually performed.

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
