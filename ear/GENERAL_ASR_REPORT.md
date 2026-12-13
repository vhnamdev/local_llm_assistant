# General-English Ear investigation — 2026-12-11

The target is general English including long conversations, faster than the
owner's larger Whisper baseline, more accurate than small, with low resource
use while Eye runs. The actual SSH target identifies as **Raspberry Pi 5 Model B
Rev 1.1**, not Pi 4. No Whisper large model is installed; this report compares
existing small.en and base.en, and makes no measured large-v3 or Pi 4 claim.

## Current decision

Keep production Whisper available. The best tested replacement candidate is
**Moonshine Medium Streaming, native quantized_26_11_02**, using a pinned,
locally patched ARM runtime with two intra-op threads per ORT session and idle
spinning disabled. It is explicitly selectable through the existing SSH/laptop
audio interface; it is not automatically deployed or made the default.

Medium artifacts total **269,306,511 bytes** versus Whisper small.en's
**487,614,201 bytes** (~45% less model storage). These are model files, not RAM
or complete package size. Medium is 245M parameters, outside the unchanged
<5M custom SLM+Decision budget; it is not a tiny custom Ear. The retained vision
model is YOLO mixed INT8 (~3.30 MB), with bounding boxes.

## Paired accuracy and latency

Frozen initial sample: LibriSpeech test-clean, 24 clips / 24 distinct speakers,
8 clips each at 3–5 / 5–10 / 10–15 seconds, 187.29 seconds total, 506 normalized
reference words. Both systems use the same Whisper English normalizer.
Subsequent model/runtime selection reused these clips, so they are now
**development evidence**, not an independent final evaluation. The original
`accuracy_plan.json` describes the initial Small comparison only.

| Candidate on Pi 5 | WER | CER | Exact sentences | p50 s | p95 s | Total RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper small.en, 2 threads | 2.174% | 0.676% | 70.83% | 12.34 | 26.73 | 1.863 |
| Moonshine Small, original runtime | 2.569% | 1.428% | 66.67% | see raw | 12.43 | 0.877 |
| Moonshine Medium, original runtime | 1.779% | 1.240% | 75.00% | 6.35 | 11.93 | 0.840 |
| Moonshine Medium, patched budget 2 | **1.779%** | **1.278%** | **75.00%** | **5.20** | **9.87** | **0.700** |

RTF = file processing time / audio duration; below 1 means compute faster than
playback for that fixture, not measured streaming endpoint latency. All final
24 clips produced text without backend errors. The final candidate makes 9
word edits versus Whisper's 11: a two-edit advantage, not robust proof of
superior accuracy. Its **character error rate is worse**, and small numerical
transcript differences across runtime builds are preserved. Report p95 speedup
is ~2.71x and aggregate compute speedup ~2.66x against this Whisper deployment.
Whisper reloads its CLI model per request; Moonshine stays resident. Loading
behavior is part of this practical comparison, not an isolated model ablation.
Capture time is excluded. Benchmarks ran sequentially, with vendor ROS/RF2O on.

Evidence: `runs/general_20261211/{general_24_budget2.json,budget2_scores.json}`;
original baselines, hashes, logs and rejected attempts remain in the same folder.
The final run reuses only the completed identical Whisper baseline, guarded by
host, model, manifest, audio hashes and ordered sample IDs.

## Continuous speech with simultaneous vision

A 112.005s fixture concatenates 14 contiguous book-reading utterances with 0.4s
pauses. It is a useful long-stream regression, **not natural conversation**.
The detector process continuously runs YOLO mixed INT8 at 640 on four frames,
with one Eye thread. No camera, rendering, 960 pass, or motors are included.

| Medium runtime | Long file alone s / RTF | Long file + Eye s / RTF | Eye Hz | Eye inference p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Original published wheel | 91.80 / 0.820 | 127.97 / 1.143 | 3.36 | 428.7 |
| Rebuilt single-thread | 103.69 / 0.926 | 125.87 / 1.124 | 5.08 | 233.6 |
| Patched budget 2, spin off | **76.51 / 0.683** | **117.13 / 1.046** | **4.17** | **290.5** |

The final stream emits 24 completed segments in both conditions without
truncation; short-clip shared times are 3.97, 2.96 and 3.77s. **Continuous
simultaneous realtime is still not achieved**: the long file takes ~5.1s longer
than its duration. The two-thread configuration favors ASR throughput; the
single-thread configuration gives better vision latency. No claim of universally
best scheduling follows. A fresh independent conversation/noise benchmark and
full camera+960 workload remain required. Do not relax sensor freshness or
pretend estimated display boxes are new detections to hide this gap.

Raw evidence: `../eye/runs/shared_20261211/shared_medium_{long,bounded,budget2}.json`.
The final shared worker peak RSS is ~1.09 GiB (includes Python/Torch/ORT and
vision); model file size does not establish a low-RAM application. Audio-process
peak RSS is 811,280KiB (~792MiB) in the paired report, not inferred from quantization.

## Fixes and rejected experiments

- Completed the existing scratch CTC file/manifest training/evaluation path,
  fixed stride phase across arbitrary streaming chunks, and verified frontend
  parity. Its early validation WER was 108.1%; it is not a usable replacement.
  Training is deliberately paused after three completed epochs; resumable
  last/best checkpoints remain. No test-set checkpoint selection was used.
- PyTorch dynamic INT8 on scratch GRU was slower on Pi. ONNX export does not
  quantize that GRU; operator coverage is reported, not called full INT8.
- Moonshine Small failed the requested better-than-small criterion here.
- Disabling native partial decoding lost two real transcripts and worsened WER
  to 7.71%; rejected. Final partial decoding stays on, updates every 2 seconds,
  forces a last update, and returns only completed lines.
- Explicit CPU affinity was slower; rejected. Native published SDK created 22
  process threads at model load. The patched budget-2 probe creates 6 total
  process threads, not 2 total: the setting applies to each ORT session.
- A TTS-disabled native build failed ABI linking. The full library is rebuilt;
  NIMO adds no TTS behavior, voices or model downloads. Only ASR is called.

The optional runtime source pin, patch, build commands, binary hashes, upstream
licenses and native validation are in `native_build/`. Valid budgets 1/2/8 load
C API 30000; 0/9/x/empty reject model loading. This is an experimental runtime,
not a validation of the complete upstream SDK or all its optional features.

## Integration and verification

`ear.moonshine` accepts local PCM16 mono 16kHz WAV, processes 100ms chunks, keeps
long-file state, rejects malformed/truncated input, deduplicates completed lines,
and releases the session on native failures. Cancellation waits for a native
call to return; use process isolation before imposing a hard interrupt deadline.

`ear.ssh_audio` and `ear.laptop_audio` expose `--asr-backend moonshine
--asr-model <Pi model directory> --asr-arch medium --threads 2`; the default is
still Whisper. Update both ends together, stage the patched package in an
isolated environment, and use the matching model architecture. The wheel alone
may silently ignore the native thread environment knob.

24 Ear tests and 20 Eye tests pass. Native seven-case budget validation passes.
The real Pi ASR → frozen SLM → Rust **plan-only** smoke returns no_action for
non-command prose; no motor backend is attached. The selected runtime is staged
under `/tmp/nimo_shared_20261211`, not installed into current production.

Remaining acceptance: freeze this candidate, evaluate previously unseen owner
and conversational/noisy audio, measure missing/extra speech and end latency,
then measure camera+960+sensor deadlines concurrently before changing the robot
runtime. No general-English superiority, <250ms responsiveness, Pi 4 result,
physical-motion acceptance, or V5 independent command accuracy is established.
