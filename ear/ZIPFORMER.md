# Experimental CPU streaming Ear

`ear.zipformer.ZipformerEar` adds the published mixed-INT8
[streaming English LibriSpeech+GigaSpeech model](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#csukuangfj-sherpa-onnx-streaming-zipformer-en-2023-06-21-english)
as an explicit alternative. The current decoder uses modified beam search
(at most4 active paths) and1.0s EOF zero padding to preserve final subwords.
General conversational superiority over Whisper Small remains unverified.
No local ASR training or extra learned
parameters were added to the frozen <5M SLM+Decision. The default generic Whisper route remains available. The coordinated robot
launcher is documented in [WINDOWS_AUDIO.md](WINDOWS_AUDIO.md).

## Integrated resident runtime

`~/nimo/audio` is the Pi launcher for the same verified streaming weights,
persistent local SDK/model files and CPU1 budget. `ear/laptop_audio.py --robot`
selects it with supervised CV and early transcript delivery. A disposable2s silent ASR stream warms native inference before readiness; it
produces no command and its state is never reused for real speech. The frozen SLM is
loaded once before ready, remains resident while Ear waits/listens, and only
predicts after conservative command parsing. CV640 runs separately,960 waits
for a full second idle after a voice job. This also handles invalid audio and
cleans up the owned reader/worker at disconnect. No motor backend by default.
See [runtime verification](runs/runtime_integration_20261212/REPORT.md) and
[client instructions](WINDOWS_AUDIO.md). The original tests below are historical.

## Real-camera three-module load test

The newer [Ear+SLM+CV report](runs/triple_load_20261212/REPORT.md) includes
live camera, display flow and640/960 inference, unlike the older fixtures below.
Selected Ear→SLM plus continuous640 CV/deferred960 gives92/92 transcript
events within3s (p952.44s/max2.72s), full reply p953.30s/max3.73s and CV3.90Hz.
No weights changed. Full planning and250ms camera-freshness acceptance fail.
SLM preparation happens before streaming SSH readiness. Updated client/server
negotiate early transcript delivery; old peers retain their single-reply path.
Standalone CV/Ear CLIs need a shared coordinator for high-pass gating; the
benchmark supplies one. Production runtime has not been replaced.

## Previous correction and limits

Same190.18MB assets, SDK2.0.4, CPU1 on actual Pi5:40 fresh dev-clean recordings
(20 speakers,243.32s audio) take36.83s, WER1.12%/CER0.47% (8/17 edits).
Old greedy/0.5s route32.43s,1.26%/0.50% (9/18); native Small Q5 takes248.66s,
2.24%/0.83% (16/30). The additional native Small FP16 control gives
2.24%/0.74% in488.05s. The change versus old streaming is one word/character,
not a large accuracy breakthrough; clean reading is not general conversation.

Owner82.90s file11.31s standalone; no owner accuracy reference. Current parent
peak~340.5MiB. Ear1+Eye1 on640 fixtures:112.005s chapter23.98s, RTF0.214,
Eye5.13Hz/p95221ms. Six plan-only voice requests preserve the two complete
metric actions and refuse four negation/condition/correction/history examples.
No camera/render/960/physical deadline acceptance.51 relevant tests pass.
[Fresh evidence, raw hypotheses and uncertainty](runs/streaming_accuracy_20261212/REPORT.md).

## Historical original greedy measurements

Actual Pi5, model files190,180,941 bytes (~190MB), SDK2.0.4, greedy decoder:

- Owner82.90s file:10.58s with one configured inference thread,9.41s with two.
  No owner WER/CER: the owner has no verified transcript. Actual raw text is
  retained; name/address and other word errors remain visible.
- Same development12 clips: WER2.99%, CER0.72%, versus Small2.99%/0.96%.
  Confirmation12 new utterances:1.73%/0.68%, versus Small0.87%/0.34%.
  Combined24: Zipformer11 word edits/17 character edits, Small9/16.
  The confirmation utterances share speakers with development; this is not
  general conversational acceptance. Do not select from the favorable table
  alone or call a schema-valid action correct recognition.
- Eye1+Ear1, continuous640 fixture images:112.005s chapter file in23.50s,
  RTF0.210; Eye5.20Hz, inference p95~217ms. ASR averages~0.98 active CPU cores.
  These are warmed synthetic-frame workloads, not camera/render/960/SLM or
  physical sensor-deadline acceptance. Long audio is not executed as a command.
- Native ASR-only peak RSS~335MiB in the isolated test. Model file size is not
  complete robot RAM; the concurrent Eye process is separate.

Detailed raw records: `runs/zipformer_streaming_20261212/`. All known motion
consistency checks remain in `AudioSession.plan`; this backend does not repair
ASR words or missing negation. Explicit confirmation and physical acceptance
remain separate.

## Input and lifecycle

The model accepts PCM16 mono16kHz WAV. The adapter feeds every original frame in
100ms chunks, drains native ready states, then adds1.0s of zero padding
and marks end-of-input. Endpoint resets are disabled: the entire request becomes
one transcript; individual model/VAD fragments never dispatch motor commands.
Original input duration excludes artificial padding. Empty, wrong-format,
truncated, below-energy-floor or no-text requests fail; no silent truncation.

The class serializes requests, releases its lock on native errors, supports
cooperative cancellation between decode calls, and refuses close while busy.
Hard interruption still needs a subprocess. Long-file inference was tested to
112s; multi-hour operation, live microphone transport and noisy/overlapping
conversation are not validated. Existing SSH WAV packet bounds stay500KB.

## Reproduce or opt in

Use the pinned optional packages in a separate environment first:

```bash
python -m pip install -r ear/requirements-zipformer.txt
python -m ear.zipformer --model-path /path/to/zipformer_online_int8 --threads 1 --wav speech.wav
```

The model directory must contain the selected release's files:

```
encoder-epoch-99-avg-1.int8.onnx
decoder-epoch-99-avg-1.onnx
joiner-epoch-99-avg-1.int8.onnx
tokens.txt
```

Source revision and asset hashes are in
`runs/quant_accuracy_20261211/zipformer_online_plan.json` and
`runs/zipformer_streaming_20261212/model_manifest.json`. These are published
prequantized assets; no local quantization/export or scratch model build is
claimed. No model downloads happen during inference. The similarly named offline
model is not interchangeable: it failed on the83s file and is not this backend.

After syncing the matching server/client source and staging dependencies/model,
existing SSH/laptop options select it explicitly:

```
--asr-backend zipformer --asr-model /path/on/pi/zipformer_online_int8 --threads 1
```

One thread is the tested current profile when sharing with Eye. The older
two-thread speed observation above belongs to the original greedy decoder,
not a fresh measurement of beam4. The value is a per-session
inference budget, not the number of total OS threads. Current tested source,
SDK and model remain isolated on Pi under `/tmp/nimo_improve_20261211` and
`/dev/shm/nimo_zipformer_20261212`; RAM staging disappears on reboot. Both ends
must be updated before using the new backend flag. No motor service was started.
