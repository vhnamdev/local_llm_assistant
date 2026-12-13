# Native Whisper build, larger-model quantization and context fix — 2026-12-12

The owner proposed using more pretrained parameters then quantizing. Medium
has769M parameters versus Small244M. Verified Medium FP16 was locally converted
to GGML Q4_0:1,533,774,781→444,506,557 bytes, SHA256
`a552c6beb1bb9cfa6747a4ca128c5693bc582520d383750511dc7e99b1328fbe`.
This is weight quantization of an existing trained model, not local ASR training
or an increase to the frozen <5M language brain. Q5 weights were tested in the
[earlier investigation](../quant_accuracy_20261211/REPORT.md).

## Two distinct fixes

1. Earlier setup explicitly disabled `GGML_NATIVE`. The isolated Pi5 build
   enables Cortex-A76 dot-product and FP16 vector arithmetic. The native probe
   `ggml_cpu_has_dotprod` changes0→1; I8MM remains0 as expected on this CPU.
   Setup now enables native compilation on the actual target. Rebuild on each
   CPU: these are Pi5-specific artifacts, not Pi4 or PC binaries. Production
   binaries/services were not replaced. Pinned upstream source is unchanged.
2. The adapter applied a short encoder context to every Whisper architecture.
   Native Medium Q4 repeated two utterances, producing28 word/138 character
   edits over24 clips (WER6.02%/CER5.67%). The favorable first12 result
   (2 word/4 character edits) would have hidden this regression. Full1500
   context removes the repeated sentence on both diagnosed clips, with the
   same weights, binary and threads; the clean control also remains correct.
   The adapter now identifies compact GGML architectures from their actual
   header and keeps the tested trimmed-context optimization for Tiny/Base/Small.
   Medium/Large and unknown metadata use full context. Renaming a model cannot
   accidentally re-enable the optimization. No transcript deduplication,
   quantity correction or fabricated reference was applied.

The targeted diagnostic is development evidence, not an independent test.
The full-context correction costs substantial compute: the3.8s Socrates clip
takes23.88s versus4.91s with unsafe short context; the second failed clip
takes34.94s versus10.97s. Recognition correctness cannot be claimed by silently
truncating context or deleting legitimate repeated words.

## Corrected comparison

Full results are recorded in `fixed01.json` and `fixed_scores.json`: identical
24 frozen references, same native binary/CPU2, normalizer and input hashes.
All24 have now been used for development/diagnosis; the earlier confirmation
split is no longer an independent final test. Small and Medium load through
the CLI per request; streaming backends stay resident. Storage is model files,
not total robot RAM. Exact counts and wall times accompany percentage scores.

The original generic-build Small FP16 reference and native Small Q5 provide
distinct baselines. Old generic-build owner times must not be labeled native
performance. No physical camera, shared Eye or motion acceptance is established
by this standalone build/accuracy comparison.

| Model/configuration | Model MB |24-clip WER |24-clip CER | Processing RTF |
| --- | ---: | ---: | ---: | ---: |
| Small FP16, earlier generic build |487.61 |1.94% |0.66% |1.844 |
| Small Q5, native build/compact context |190.10 |1.94% |0.62% |1.010 |
| Medium Q4, native build/full context |444.51 |1.51% |0.29% |4.403 |

The24 clips contain162.260s audio and465 normalized words. Medium has7 word/
7 character edits versus native Small9/15; there are no failed ASR requests.
Medium is about4.36x slower than native Small in this per-request workload.
On the original12 split it has4 word/5 character edits versus Small7/12;
on the remaining12 it has3/2 versus Small2/3: **Medium's WER is worse on that
subset**, despite better aggregate WER/CER. Two fewer word edits on this reused
small reading set do not establish general-English superiority or significance.

The full-context fix reduces the original bad Q4 result28/138 edits to7/7;
this compares context settings within Q4, not a proof that Q4 is lossless against
FP16 Medium. No full-context FP16 Medium24-clip ablation was run. The standalone
RTF4.403 fails realtime before adding Eye; no concurrent Medium claim is made.
The streaming alternative achieves RTF~0.136 on the same24 but has11/17 edits.

Passive1Hz child-process sampling records Medium VmHWM at least1,054,960KiB
(~1.01GiB) and Small at least547,392KiB (~535MiB). Those are observed lower
bounds, not guaranteed exact peaks; Small sampling starts during the owner run.
Model file size cannot be substituted for process RAM. No throttling was
reported at the recorded telemetry checks (`0x0`).

## Owner recording and collection failure

The original82.901s resampled owner file remains SHA256
`c4e6d50f89f62362b53612964389d8fea57be20c0019c87858193c4ec1e0f6dd`.
Medium Q4 whole-file decoding succeeds using full1500 context. Its raw native
JSON is retained. The initial collector used `Path.with_suffix` on an output
basename containing dots and therefore tried the wrong JSON filename after
successful decoding. That run is explicitly incomplete; its unpersisted owner
wall time is **not reported or guessed from file timestamps**. The collector
now appends `.json`, preserving the complete filename. The successful ASR
hypothesis is preserved independently of the timing failure.

The failed timing collection was repeated separately with the same binary,
weights, CPU2 and full context: **164.762s**, RTF1.987, exit0, peak native
RSS1,121,664KiB (~1.07GiB). The hypothesis exactly matches the first successful
decode. `owner_retry.json` records the measured wall time and process RSS;
no time was inferred from the failed collector. Native Small Q5 takes95.792s.
Medium Q4 is therefore~1.72x slower than native Small Q5 on the owner file,
while~3.29x faster than the earlier generic-build Medium FP16 observation
(541.37s). The latter comparison changes precision, compiler and timing session;
it is not a quantization-only ablation or p95. Reading-clip timing has24 model
loads/full contexts, so its speed ratio differs from this long-file ratio.

There is no verified owner transcript, so **no owner WER/CER**, no claim that
model agreement is truth, and no accuracy score inferred from robot actions.
The long file is diagnostic ASR input, not an accepted SSH command packet.
Raw owner hypotheses are in `TRANSCRIPTS.md`.

## Reproduction and checks

`plan.json` records input/output model hashes and conversion command;
`quantize_medium_q4.log` preserves actual conversion. `build_manifest.json`
records clean pinned source status, compiler, CMake cache and binary/library
hashes. Configure/build logs, scripts, raw failures and native results are
retained. The archived binary with matching libraries and MIT license is under
`artifacts_aarch64_pi5/`; its README gives the build command and portability limits.
The corrected adapter hash is
`aa660f860e788e6c77923b4bc2ca412359d198de55199a9d42ea40511859561e`.

51 relevant automated checks pass, including the new architecture/context
regression, malformed/renamed metadata, existing format/timeout/cancellation,
stream EOF and motion consistency. Actual Pi acoustic diagnostics verify the
two repetition failures are removed; automated mocks alone do not establish
recognition quality. No vendor code patch, Git commit, scratch training or
production deployment was performed. The scratch CTC checkpoint stays paused.

Cleanup removed only session-owned unused Medium Q5 staging, rejected offline
model assets and installer wheels after SHA256/size matching their retained PC
copies (`cleanup.json`). Selected Medium Q4/Small Q5, streaming model/SDK and
the native build remain isolated in Pi `/dev/shm` or `/tmp`, not production;
RAM staging disappears on reboot. Verified PC weights/artifacts are retained.

The streaming INT8 alternative is much faster but slightly less accurate than
Small across24 references; see [its report](../zipformer_streaming_20261212/REPORT.md).
A general-English model meeting better-than-Small accuracy, small storage and
fast concurrent vision together is not established by these development runs.
Fresh owner/noisy/conversational labels, live microphone/transport and physical
sensor/motion acceptance remain unverified. Correctly parsed but misheard
directions, quantities or negation still require the existing confirmation.
