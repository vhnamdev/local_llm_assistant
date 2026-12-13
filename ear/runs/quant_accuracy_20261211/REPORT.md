# English ASR accuracy, capacity and quantization — 2026-12-11/12 KST

**Historical generic-build measurements.** These Whisper runs use the existing
`GGML_NATIVE=OFF` build. A subsequent isolated Pi5 native/dot-product build and
local Medium Q4 conversion are evaluated in
[the native follow-up](../whisper_native_20261212/REPORT.md). Do not treat this
table as the maximum performance of this hardware or mix the two builds.

The owner proposed improving accuracy by using more parameters and then
quantizing. This pass tests published pretrained models and prequantized
weights; **no scratch training, fine-tuning, new checkpoint or local conversion
is claimed**. The existing scratch CTC run remains paused after epoch3.
The frozen SLM+Decision and Rust/motor/sensor contracts are unchanged.

## Result

More-capable pretrained Whisper Medium retains its measured12-clip accuracy
at Q5 while shrinking1.53GB→539MB. With this generic build it is too slow for sustained
realtime on this CPU. Small Q5 shrinks488MB→190MB and retains the measured
accuracy, but is also slower than audio playback on the owner recording.
A new streaming Zipformer prototype is much faster/lighter than the original
Ear, but **does not meet the more-accurate-than-Small target** in confirmation.
It is an opt-in speed option; default/production were not replaced.

Whisper Medium has769M parameters, Small244M according to
[OpenAI's model table](https://github.com/openai/whisper#available-models-and-languages).
Moonshine Medium has245M according to its
[model catalog](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md).
Quantization changes weight precision/storage, not the number of learned
parameters or all required computation. The actual runtime improvements below
are much smaller than the file-size reductions. Published GGML sources and
SHA256s are frozen in `plan.json`; source files are from
[whisper.cpp model assets](https://huggingface.co/ggerganov/whisper.cpp/tree/main).

## Same development12 reference clips

12 clips /12 speakers /84.195s /234 normalized words, same Whisper English
normalizer for all. This reused data has now selected multiple candidates and
must be treated as **development evidence**, not a final independent test.
The table mixes two explicitly separated measurements: owner82.901s file
processing time, and WER/CER on the development12 with verified references.
There is **no owner WER/CER** without a verified owner transcript.

| Model | Model files MB | Owner file ASR s | Development WER | Development CER |
| --- | ---: | ---: | ---: | ---: |
| Original Ear / Moonshine Medium | 269.31 | 32.64 | 2.99% | 1.60% |
| Whisper small.en FP16 | 487.61 | 151.82 | 2.99% | 0.96% |
| Whisper small.en Q5_1 | 190.10 | 110.06 | 2.99% | 0.96% |
| Whisper medium.en FP16 | 1533.77 | 541.37 | 1.71% | 0.32% |
| Whisper medium.en Q5_0 | 539.23 | 341.63 | 1.71% | 0.32% |
| Streaming Zipformer INT8 (CPU1) | 190.18 | 10.58 | 2.99% | 0.72% |

All tests ran on actual Raspberry Pi5 Model B Rev1.1 (not Pi4), CPU only,
sequentially with existing vendor services and no Eye/motors in these standalone
runs. Whisper and original Ear use budget2; selected streaming prototype uses1
(and9.41s with2, identical12-clip text). Small/Moonshine/Medium FP16 owner
observations reuse the earlier complete identical-WAV runs; Q5 and Zipformer
ran later. Timing is one file observation, not a p95 or architecture-controlled
trial. File includes pauses; RTF is not end-of-speech latency. Whisper CLI loads
its model per call; native streaming models remain resident. Q5/Medium files
were staged temporarily in Pi RAM due insufficient SD space. Model file size
is not total process RAM.

The Q5 word/character edits equal the respective FP16 totals on development12:
Small7/12, Medium4/4. This does not prove quantization is lossless on all speech.
Small Q5 owner110.06s versus FP16151.82s (~1.38x); Medium Q5341.63s versus
FP16541.37s (~1.58x). Those timings are still slower than the82.90s input.

## Confirmation prevented a false accuracy claim

The streaming candidate then ran12 previously unused utterances, one more per
development speaker, fixed before reading outputs. These are utterance-disjoint
but **not speaker-independent**. No changes were made to the selected streaming
candidate after those outputs. Small made2 word/4 character edits there;
streaming Zipformer made4/8. Combined24 (465 normalized words):

| Model | Word edits / WER | Character edits / CER |
| --- | ---: | ---: |
| whisper_small | 9 / 1.94% | 16 / 0.66% |
| moonshine_medium_streaming | 10 / 2.15% | 24 / 0.99% |
| zipformer_streaming_int8 | 11 / 2.37% | 17 / 0.70% |

The new streaming candidate is faster and smaller, but has one more word edit
and fewer character edits than original Ear in this aggregate, and is slightly
worse than Small on both. It must not be called a general accuracy upgrade.
The aggregate is descriptive across selection/confirmation, not fresh final
acceptance. No owner labels were fabricated from model agreement.

## Joint CPU and actual voice-request checks

The prototype was integrated in `ear.zipformer` and explicitly selectable in
both `ear.ssh_audio` and `ear.laptop_audio`. Native streaming state handles
100ms chunks, drains at EOF and preserves the original transcript; whole-file
input is not silently truncated or turned into separate VAD motor commands.
The movement-consistency guard and confirmation remain active.

Eye1+Ear1 continuous640 fixture test:112.005s audio in23.50s, RTF0.210,
owner file in17.14s, Eye5.20Hz /inference p95217ms. ASR averages0.98 active CPU
cores. This is a warmed fixture benchmark, not real camera/optical flow/render,
960 high pass, SLM execution or sensor deadline acceptance. The historical
Moonshine shared long-file RTF1.046 was measured under a different harness;
these are practical comparisons, not an isolated ablation. No limits/timestamps
were relaxed. All measured device telemetry checks reported throttled0x0.

Six actual short-audio `AudioSession.handle` requests give forward50cm and
backward50cm for the two complete examples; negated/conditional/correction/story
examples refuse. First request2.51s includes first SLM initialization;
subsequent complete backward request0.85s. These ASR-derived diagnostic cuts
are not independently verified accuracy labels.50 relevant automated tests
also pass. See [streaming prototype report](../zipformer_streaming_20261212/REPORT.md)
and [runtime contract](../../ZIPFORMER.md).

## Rejected bounded experiments

- Offline LibriSpeech Zipformer Large INT8, greedy and stock beam4: PC screen
  8 word/11 character edits on development12. Not a better WER result than
  Small, and PC time is not Pi time.
- Offline GigaSpeech INT8 (~75MB): PC4 word/6 character edits; Pi short-file
  inference is fast, but the native graph fails on the83s file at an encoder
  Reshape. `giga01.json` remains incomplete and `giga01.log` preserves failure.
  It is not interchangeable with the streaming model and was not promoted.
- One bounded native-Silero-VAD adaptation (stock threshold/silence, minimum
  speech0.1s, maximum speech14s) avoids the offline graph length error on PC.
  Across the now-used24 development utterances it has10 word/20 character
  edits, versus Small9/16, and visibly drops a quantity in the unverified owner
  hypothesis. Rejected; no VAD workaround or text correction was deployed.
- Streaming greedy versus stock beam4 was fixed before scoring on PC; greedy
  had7 word/9 character edits, beam4 had8/10. Greedy was fixed for Pi/confirmation.
  This streaming selection stops here; later native Whisper measurements reuse
  development data and require fresh validation before general acceptance.

Scripts, plans, revisions, hashes, errors and raw text are preserved alongside
this report. No test failure was counted as a successful transcript.

## Remaining target

A tested model satisfying all three goals—strictly better general-English
accuracy than Small, light storage and realtime concurrent vision—is **not yet
established**. Increasing an untrained network's size is not sufficient.
The practical next accuracy work is supervised/domain adaptation or distillation
of an efficient pretrained recognizer, followed by quantization and a new
held-out conversational/noisy/owner evaluation. The existing83s recording has
no verified transcript and cannot establish that improvement by itself.
No additional training job was started or other GPU services stopped.
