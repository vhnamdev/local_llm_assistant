# Ear + frozen SLM + live-camera CV — 2026-12-12

**Verdict:** the connected Pi5/16GB can keep all three models resident without
swapping. Continuously saturating all three compute stages misses the speech
latency goal and halves CV throughput. Use Ear then SLM for each request while
CV continues at640; defer960 passes during the voice job. Publish the final
ASR transcript before waiting for the SLM action. No additional CV quantization.

This meets the measured **transcript**1–3s target; the complete SLM/action reply
still exceeds3s on some long reading sentences. Camera observation freshness
also remains insufficient for the unchanged250ms physical-perception gate.
It is not autonomous-motion acceptance.

## Real hardware and workload

Actual `/proc/device-tree/model`: Raspberry Pi5 Model B Rev1.1,16219MiB RAM,
not Pi4. Existing vendor ROS nodes remain running. The physical camera is the
existing Docker `MentorPi` RGB topic,640×480 BGR8. Only read-only subscriptions
and temporary Unix-socket bridges were added; no driver parameters, motor
commands, startup services or physical sensor limits were changed.

Ear uses the previously selected streaming Zipformer mixed INT8, unchanged
190,180,941-byte assets, native beam4/1s EOF, CPU1. The custom SLM+Decision stays
frozen at its existing <5M budget, Torch CPU1; checkpoint identities are checked
by `LanguagePlanner`. CV uses unchanged YOLO mixed INT8,3,295,259 bytes,
640/960 scheduling and optical-flow view, Torch/ORT/OpenCV budgets1. BLAS/OMP
are bounded to1 in the benchmark environment. No GPU/cloud inference.

Each timed profile uses92 requests: two passes over the same40 frozen3–10s
clean-reading WAVs plus six diagnostic owner clips. No request is dropped;
all transcripts exactly match standalone hypotheses, and both passes retain
forward50cm/backward50cm while refusing the four negation/conditional/correction/
history examples. Every request is plan-only with `motor_backend=None`.
Input is recorded WAV already available; microphone capture/endpointing is
excluded. SSH delivery is checked separately below.

The CV-only baseline is the actual headless Eye CLI, including annotation;
load profiles use the public Eye capture/submit/view APIs without GUI/encoding.
Scene contents and existing vendor activity are uncontrolled. These are
practical observations, not an isolated architecture/renderer ablation.

## Measured schedules

| Profile | ASR p95 | Transcript emitted p95 / max | Full plan p95 / max | CV inference Hz |
| --- | ---: | ---: | ---: | ---: |
| CV only | — | — | — |3.98 |
| Three continuously busy stages |3.52s | waits for final reply |4.54s /5.24s |2.04 |
| Ear→SLM, full640/960 CV separate |2.56s | waits for final reply |3.38s /4.06s |2.67 |
| Selected coordination + early text |2.43s |**2.44s /2.72s** |3.30s /3.73s |**3.90** |

The saturated case has exactly one ASR model, one SLM and one CV model in
separate processes. The SLM continuously predicts harmless canonical command
texts between real ASR jobs, creating genuine simultaneous compute pressure;
those background predictions are never dispatched.343 background neural calls
plus the real request plans were measured. It represents an aggressive upper
load, not the natural dependencies of one utterance.

The selected schedule keeps CV inference continuous at640 and uses an optional
`Eye(high_allowed=...)` callback to defer only new960 passes while a voice job
is active. An already running high pass may finish. Low passes keep their
actual `low/640` metadata; no640 result is relabeled as960. Two actual960 passes
resume after the final voice job. All capture stamps, measured ages and display
TTLs remain unchanged. Weights, classes, box coordinates and score/NMS settings
are unchanged; small/far detections may wait longer for the deferred high pass.

The final selected run was isolated from other checks, after tests completed.
An earlier exploratory adaptive run overlaps test startup and is retained as
`adaptive.json`; the recommendation uses **`adaptive_clean.json`** only.

## CPU and memory

| Profile | Host CPU mean / p95 | Sampled tracked-process peak PSS |
| --- | ---: | ---: |
| Three busy stages |93.2% /100% |995MiB |
| Ear→SLM, full CV |85.3% |897MiB |
| Selected coordination |81.9% /95.1% |898MiB |

CPU percentages refer to the whole four-core host, including vendor services
and camera bridge work. PSS counts the tracked AI processes with shared pages
apportioned; it excludes untracked vendor/bridge processes. It is a sampled
peak, not a guaranteed exact instantaneous maximum. RSS and detailed per-process
CPU/PSS samples remain in raw JSON. Selected-run host available RAM stays above
12.51GiB; swap use stays0. Recorded firmware checks report `throttled=0x0`.
The problem here is processing contention, not lack of RAM. Loading/unloading
models per utterance would add startup delay and is unnecessary.

## Transcript delivery and SLM timing

The existing SSH API held the transcript until SLM planning completed. The
updated server advertises `transcript_events` in its ready capabilities. A new
client requests it and displays one final ASR event immediately, then waits for
the normal guarded action/sound reply. Old clients keep receiving one reply;
new clients omit the flag when an older server has no capability.

There is at most one transcript event per request, with a shared90s read
deadline across both replies. Malformed, duplicate or unexpected events fail;
an event cannot carry a motion-confirmation status/token. The ASR observer gets
a copy so it cannot rewrite the text passed to planning. A final planning error
remains an error even after text is displayed. No action is accepted/executed
from a transcript event; existing validation and confirmation remain intact.

SLM weights are prepared before the Zipformer SSH server announces ready,
without predicting or dispatching a command. In the selected load run, the
first request after readiness emits text in0.94s and finishes its plan in1.42s.
The92 warm requests emit text at median1.49s/p952.44s/max2.72s; all92 are under3s.
Full plans have median2.02s/p953.30s/max3.73s, with16/92 over3s. The12 owner
diagnostic requests, including planning, all finish within1.64s. These subsets
must not be substituted for the full request distribution.

An actual SSH wire check uses the production client reply helper while the
same live CV process is verified alive both before and after the test. All
six negotiated owner requests display transcript in0.87–1.40s; final replies
take0.88–2.01s. A new client against the pre-event server and a legacy request
against the new server both pass. No microphone or motor test is implied.
`ssh_protocol_live.json` and the120s camera report retain that evidence.

## Remaining CV freshness limitation

Selected-run low inference p95 is284ms; the two returned idle960 passes are
about440ms. Actual observation age p95 is580ms;702/714 delivered observations
exceed250ms. These original timestamps are preserved. Inference Hz is not
fresh-observation rate, and display frame rate is not detector throughput.
This finding prevents physical-perception acceptance under the existing250ms
gate, even though transcript timing and resource residency pass. No TTL or
sensor timestamp was extended/renewed to make this look acceptable. The
read-only test does not feed these detections to a moving robot.

## Verification, failures and scope

56 Ear/brain tests and14 Eye tests pass in the appropriate existing PC
environments.27 affected tests also pass in the actual Pi environment. They
cover deferred-high resumption, original timestamps/resolution metadata,
language preparation without commands, early-event ordering/copy isolation,
legacy replies, malformed/flooded events and confirmation separation, plus
existing motion guards. No dependency was installed.

Preserved setup failures are not model or load passes: the first sequential
attempt received no initial camera frame within3s, before any timed requests.
The benchmark bridge now waits for a first image during bounded startup before
exposing its socket; connected-frame3s waits and physical250ms limits stay
unchanged. The first wire-test attempt connected before that socket existed;
its log is retained, and the successful retry explicitly synchronizes startup
and checks camera-process liveness. PC's ASR environment lacked OpenCV, and
the first Pi test staging lacked the client module. Tests were then run in the
existing CV environment and complete Pi staging, with successful logs retained.

`summary.json`, plans, source snapshots, scripts, passing/failing logs and raw
profiles are in this directory. Production source/services/defaults were not
replaced. Temporary Pi model/SDK/source staging disappears on reboot. Camera
captures stay in memory; no room video/images were saved in this pass.
