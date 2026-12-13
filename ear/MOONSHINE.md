# Experimental general-English streaming Ear

The owner's target is general English, including long conversations, with less
compute/storage and better accuracy than the current Whisper small baseline.
The scratch CTC model is not accurate enough; do not substitute it for Whisper.
The repaired training branch is preserved at `asr/`, paused after epoch 3.

`moonshine.py` compares the native quantized Small (123M) and Medium (245M)
streaming backends, separate from the SLM budget. Small is the explicit CLI
default; use `--model-arch medium` with Medium artifacts. It loads a local model directory,
accepts PCM16 mono 16kHz WAV, and feeds 100ms chunks through native VAD/streaming
state. Long files are not truncated at the old command adapter's 15s limit.
Only completed text is returned. Audio copies are disabled, internal transcript
updates run every two seconds, and end-of-input forces a final update. Native
partial decoding stays enabled: disabling it lost two real transcripts in the
24-clip experiment and was rejected. Cancellation is cooperative between native calls;
this experimental file backend does not dispatch robot motion.

Install the optional pinned package in an isolated environment or the existing
runtime. The tested budget requires the patched native package, not just pip:

```bash
python -m pip install -r ear/requirements-moonshine.txt
python -m ear.moonshine --model-path /path/to/small-streaming-model --wav speech.wav
```

To stage the model on the PC (download is explicit; inference never downloads):

```python
from pathlib import Path
from moonshine_voice import get_model_for_language, ModelArch
path, architecture = get_model_for_language(
    'en', ModelArch.SMALL_STREAMING, cache_root=Path('ear/models/moonshine_cache'))
print(path, architecture)
```

The tested catalog selected `small-streaming-en/quantized_26_11_02`; hashes are
in the benchmark reports. Pin the actual artifacts, not just a mutable model
name. The SDK and model ran in `/tmp/nimo_shared_20261211` on Pi; the production
Whisper/Windows interface has not been replaced.

## Evidence and limits

- Model-factory/WAV boundary, >15s consumption, completed-line deduplication and
  cancellation checks: `python -m unittest ear.test_moonshine -v`.
- An actual 112s continuous read-speech file completes on PC; reference, output
  and normalized scores are in `asr/results/longform_20261211/`. It concatenates
  contiguous LibriSpeech chapter utterances, not natural dialogue.
- The paired Pi benchmark is in `runs/general_20261211/`; it freezes 24 clips,
  24 speakers and three duration bins before scoring. The first partial-decoding
  run and the later final-only CPU optimization are preserved separately.
  These are development comparisons, not an independent conversational test.
- The PC scorer uses the same Whisper English normalizer for both candidates:
  `pip install -r ear/requirements-benchmark.txt`, then
  `python -m ear.score_general --input raw.json --report scored.json`.
  Failures remain empty/error hypotheses; missing/unpaired rows reject scoring.
- Whisper is the existing per-request native CLI implementation, two threads;
  Moonshine retains its native model and creates a new stream per request.
  Timings include input handling/compute, exclude speech capture. Loading behavior
  is part of this deployment comparison, not an isolated architecture ablation.

A public clean read-speech result does not establish accuracy on noisy meetings,
accents, overlapping speakers or the owner's microphone. Keep separate final
conversational/owner audio, freeze the chosen model/options first, and measure
word errors, missed/extra speech and streaming end latency under simultaneous
Eye load. Transcribing general English does not expand the frozen SLM's finite
English action schema or make NIMO a general conversational language model.

## Selected experimental runtime

The current candidate is Medium with the patched ARM runtime and `--threads 2`:

```bash
MOONSHINE_ORT_NUM_THREADS=2 PYTHONPATH=/path/to/patched-package:/path/to/nimo python -m ear.moonshine --model-path /path/to/medium-streaming-model --model-arch medium --threads 2 --wav speech.wav
```

`--threads` sets a process environment value before initialization, so use one
budget per process. It controls each native ORT session, not total OS threads.
The published wheel tested here ignores the new setting; stage the binaries and
matching ORT from `native_build/artifacts_aarch64` in a separate pinned package.
See [rebuild/validation](native_build/README.md) and the
[measured comparison and limits](GENERAL_ASR_REPORT.md). Do not turn on robot
auto-confirm as part of trying a new ASR backend.
