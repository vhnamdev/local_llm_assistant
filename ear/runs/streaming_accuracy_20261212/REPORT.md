# Streaming accuracy correction — 2026-12-12

The fast Ear now finishes the request with1.0s of zero padding and uses native
modified beam search with at most4 active paths. The former greedy/0.5s route
lost the last subword of `republic` in a diagnosed recording. The correction
feeds the same original audio frames, preserves every decoded word and does
not replace names, quantities, negation or repeated phrases after recognition.
No new model, training, hotword bias, language-model download or neural weights.
The four selected assets remain190,180,941 bytes; CPU budget stays1.

The exact model type is explicitly `zipformer`, verified from its ONNX metadata.
The pinned SDK notes that unspecified model types can cause an extra model
load for detection. This is a loader optimization, not an acoustic correction.
Native SDK2.0.4 and the same model hashes are retained. No package dependency
or public constructor/CLI option was added. The SSH/laptop callers keep their
existing explicit backend choice. Robot command guards and confirmation stay
unchanged; this pass never connects a motor backend.

## Bounded diagnosis and selection

Only four configurations were screened on the already-used24 development
clips, with identical references/normalizer and no reference-based text edits:

| Decoder / final padding / joiner | Word edits | Character edits |
| --- | ---: | ---: |
| Greedy /0.5s /INT8 baseline |11 |17 |
| Greedy /1.0s /INT8 |10 |15 |
| Greedy /1.0s /FP32 |10 |15 |
| Beam4 /1.0s /INT8 selected |9 |13 |

The FP32 joiner was downloaded from the **same pinned model revision**, verified
against the published hash, then rejected: it added storage/compute without
improving beyond the final-padding fix. It is not used by the runtime. PC
screening times are not Raspberry Pi timings. `screen24.json` preserves all
hypotheses, failures and settings; `joiner_manifest.json` preserves provenance.

Selection, candidate source hash and promotion conditions were fixed before
fresh-set results. The runtime change is confined to `ear.zipformer`; its
existing EOF/format/cancellation/native-failure tests now check the new tail and
bounded decoder contract.51 affected automated tests pass (`tests.log`).

## Fresh recording comparison

`fresh40_manifest.jsonl` was frozen before any outputs:40 LibriSpeech dev-clean
utterances,20 seeded speakers, one3–6s and one6–10s recording per speaker,
243.320s total. Their speakers are disjoint from the earlier test-clean tuning
set. This is new for our decoder comparison, **not owner/noisy/conversational
acceptance or guaranteed unseen publisher training data**. The same dev-clean
corpus was also used by the unrelated paused scratch CTC validation.

Both streaming versions use CPU1 on the actual Raspberry Pi5. The corrected
source is frozen at SHA256
`c7759e6d340968bba70340f3cf99ced6b7034b4c915597e4069155281dcbfc5f`.
Native Small Q5 uses CPU2 and the previously verified optimized Whisper binary.
The three runs are sequential with the existing vendor services left running;
failed ASR requests are retained as empty hypotheses, never dropped.
Reference scoring uses the same whisper-normalizer1.0.1 and WER/CER definitions.

Streaming comparison on714 normalized reference words: original9 word/18
character edits (WER1.26%/CER0.50%), corrected8/17 (1.12%/0.47%). This is a
**small one-word/one-character improvement**, not a large accuracy breakthrough.
The selected source/configuration was not changed after seeing these results.
The fresh improvement is a different final-word truncation: clip
`8842-302196-0011` ended in `AUTOBIOGRAPH` before the correction and
`AUTOBIOGRAPHY` afterward, matching the reference. The development diagnosis
used `republic`; this example was not chosen for tuning and no word-specific
repair is in the code. All other normalized fresh hypotheses remain unchanged.
Complete Small comparison and paired bootstrap uncertainty are in
`fresh40_scores.json`; no claim is made from a favorable subset alone.

| Actual Pi5, fresh40 | WER | CER | Word/character edits | Total processing |
| --- | ---: | ---: | ---: | ---: |
| Original streaming greedy/0.5s |1.26% |0.50% |9/18 |32.43s |
| Corrected streaming beam4/1.0s |**1.12%** |**0.47%** |8/17 |36.83s |
| Native Small Q5, compact context |2.24% |0.83% |16/30 |248.66s |
| Native Small FP16, compact context |2.24% |0.74% |16/27 |488.05s |

Candidate p95 request1.324s versus Small Q5 9.092s; fresh-set total~6.75x faster
than Small Q5, with no failed requests. Small FP16 p9517.663s, total~13.25x
slower than candidate. The FP16 control was added after candidate freeze,
without changing any candidate setting, and confirms the word-score gap is
not solely a Q5 artifact. Both Whisper baselines retain the existing adapter's
compact context; maximum possible Small accuracy under different context,
prompt/decoder settings is not established. Relative to original streaming, processing
is~14% slower. Both WER and CER improve and the fixed latency/owner/zero-failure
promotion criteria pass. This promotes the correction over the old streaming
configuration, **not an unconditional switch of the production Whisper route**.

Only one fresh utterance improves versus old streaming and none worsen.
Paired utterance bootstrap10000 resamples includes0 at the upper95% bound for
both error differences; the incremental improvement is not established as
statistically robust. Original streaming already beats Small on this fresh
set, so the entire gap to Small must not be attributed to this code change.
Earlier24 favored Small over the old streaming configuration; these results
demonstrate domain/sample variation rather than universal conversational rank.

## Owner and resource behavior

The same82.901s owner recording is processed in10.431s by the original route
and11.315s by the correction, without Eye. No owner reference exists, so these
are speed/hypothesis observations, **not owner WER/CER**. Full raw hypotheses
are retained in the reports. The model is kept resident; loading is separate.

Observed cold load2.222→1.312s is a single observation, not a p95 or isolated
causal experiment. Native parent peak RSS331.95→340.53MiB: beam search adds
some working memory although weights stay unchanged. On fresh40, RTF0.1333
versus0.1514. The extra1.0s input is synthetic zero padding processed at native
speed, not a one-second sleep or a claim about live endpoint latency.
Small Q5 native subprocess peaks~428.3MiB, Small FP16~712.1MiB on these
recordings. Scoring preserves parent and child RSS separately; for Whisper,
the small Python benchmark parent's RSS is not the native ASR memory figure.

## Concurrent Eye and actual request path

CPU1 ASR plus CPU1 Eye, warmed640 image fixtures in separate processes:
owner82.901s in18.381s (RTF0.222), chapter112.005s in23.982s (RTF0.214).
Eye218 detections/42.497s=5.13Hz, inference p95221.0ms. ASR averages0.983
active CPU cores; process RSS peaks347.8MiB ASR and472.5MiB Eye separately.
The owner hypothesis exactly matches standalone output. These exclude camera
capture, rendering,960 inference, concurrent SLM and physical deadline checks.

Six actual `AudioSession.handle` voice requests traverse ASR→command compaction
→frozen SLM→Rust dispatch, **plan-only with no motor backend or pending motion**.
Complete first/backward excerpts plan forward50cm/backward50cm. Negation,
conditional, correction and historical-story excerpts all return `no_action`.
First2.466s includes SLM initialization; subsequent backward0.991s. Diagnostic
cuts are reused from the owner file, not independently labeled ASR accuracy
samples. `ptt01.json`, `shared01.json` and `integration.log` retain full evidence.

## Evidence and limits

Plans, hashes, source snapshots, preparation/benchmark/scoring scripts and
complete raw JSON remain in this directory. Fresh measurements must be used
with their own configuration; the old greedy10.58s/old shared benchmark in
earlier reports remains historical. Do not mix its timings with the new source.

No scratch training or SLM/Decision/Rust/vision-weight change. Defaults for the
production Whisper route are unchanged. Tested source/model/SDK staging on Pi
is temporary under `/tmp` and `/dev/shm`; it is not a production installation.
Verified PC assets are retained. Native cancellation remains cooperative.
Clean reading improvements do not establish long/noisy/overlapping conversation
or reliable recognition of the owner's accent/name. Physical microphone,
camera/control deadlines and motor acceptance remain outside these fixtures.

Sources: [published model and artifact layout](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#csukuangfj-sherpa-onnx-streaming-zipformer-en-2023-06-21-english),
[SDK streaming interface](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/python/sherpa_onnx/online_recognizer.py).
