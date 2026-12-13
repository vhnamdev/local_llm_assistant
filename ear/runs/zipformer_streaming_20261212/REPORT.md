# Streaming INT8 Ear prototype — 2026-12-12

Published streaming Zipformer LibriSpeech+GigaSpeech English, greedy decoding,
SDK2.0.4, four local model assets190,180,941 bytes. This is an optional speed
alternative, **not an accuracy upgrade over Whisper Small**. No training or
new learned parameters were added to the frozen SLM. Production is unchanged.

## Actual Pi results

The SSH-connected board identifies as Raspberry Pi5 Model B Rev1.1. Owner
recording82.901s, no verified reference: CPU1 processing10.580s; CPU2 9.410s.
Long reading112.005s: CPU1 14.330s; CPU2 13.516s. Long files are diagnostic
ASR input, not commands or accepted SSH500KB packets. No owner WER/CER.

| Reference evaluation | Zipformer WER / CER | Small FP16 WER / CER |
| --- | ---: | ---: |
| Development12, used during selection | 2.99% /0.72% | 2.99% /0.96% |
| Confirmation12, new utterances from same speakers | 1.73% /0.68% | 0.87% /0.34% |
| Combined24,465 normalized words | 2.37% /0.70% | 1.94% /0.66% |

Combined word/character edits: Zipformer11/17, Small9/16, original
Moonshine10/24. The combined comparison is descriptive development evidence;
the speakers and clean reading domain do not establish general conversation.
All compared models use the same English normalizer and references. Failures
are preserved. Raw text and per-clip timings are in the JSON files here.

Eye1+ASR1 continuous640 image-fixture workload: owner17.141s, chapter23.505s,
chapter RTF0.210. Eye212 calls/40.791s=5.20Hz, inference p95217.3ms. ASR uses
about0.98 CPU cores on average; peak RSS344,368KiB plus the separate Eye
process473,632KiB. This does not test camera capture, rendering,960 inference,
SLM concurrency, physical sensor deadlines or motion.

Six actual `AudioSession.handle` calls use diagnostic owner cuts: complete
forward50cm and backward50cm requests yield those actions, while negation,
condition, correction and history examples refuse. First2.512s includes SLM
initialization; subsequent backward0.850s. No motor backend or pending stale
confirmation. These cuts are not independently labeled ASR accuracy samples.

## Implementation and reproduction

`ear.zipformer` consumes every PCM16 mono16k input frame in100ms chunks,
disables endpoint resets and drains EOF with the SDK0.5s tail. Whole requests
produce one transcript, never independent VAD motion commands. The existing
complete-intent movement guard remains active. Both SSH server and laptop
client explicitly accept `--asr-backend zipformer`; the default stays Whisper.

Model revisions/hashes and the fixed confirmation selection are recorded in
the manifests/plans. Scripts and complete/incomplete records are retained.
Optional packages and lifecycle/format limitations are described in
[ZIPFORMER.md](../../ZIPFORMER.md).50 relevant automated checks passed.
The tested Pi dependencies/models remain session-local under `/tmp` and
`/dev/shm`; they disappear on reboot and are not production installation.

Offline models were rejected: LibriSpeech Large did not improve WER; the
offline GigaSpeech graph failed on the83s input; a bounded VAD workaround on
PC lost a quantity and did not beat Small across24 clips. Those findings are
in [the quantization investigation](../quant_accuracy_20261211/REPORT.md).
No speculative model-name correction, beam tuning after confirmation or
reference transcription from model agreement was introduced.

Not checked: owner reference accuracy, noisy/overlapping conversation, live
microphone, multi-hour use and physical robot acceptance. Native cancellation
is cooperative and cannot hard-interrupt an in-progress SDK decode.

Only the cancellation-limit comment was clarified after these runs; runtime behavior is unchanged. Raw source hashes identify the version actually measured.
