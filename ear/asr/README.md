# Experimental NIMO CTC Ear

English log-mel -> causal Conv1d (stride 2) -> unidirectional GRU -> character CTC.
3,315,997 trainable parameters, separate from the SLM/Decision budget. This is
an experimental recognizer, not the deployed whisper.cpp Ear or a motor backend.
Partial transcripts are for display; never execute them as robot commands.

Run from the repository root using the existing `local_llm` environment:

```bash
# Only when the manifests do not exist (existing files are preserved):
python -m ear.asr.prepare_dataset
python -m unittest ear.asr.test_asr -v
python -m ear.asr.train --device cuda --run-dir ear/asr/checkpoints/my_run
python -m ear.asr.inference --checkpoint ear/asr/checkpoints/my_run/best.pt --wav command.wav --threads 1
python -m ear.asr.inference --checkpoint ear/asr/checkpoints/my_run/best.pt --wav command.wav --threads 1 --int8
```

The existing manifests are already prepared: 28,539 train, 2,703 validation,
2,620 test records. Training excludes clips longer than 20 seconds without
truncating their transcripts; validation/test keep complete clips. Train and
validation IDs and speakers must be disjoint. The loader verifies CTC alignment
including repeated characters. Labels use spoken words for numbers, not digits.
The fixed vocabulary supports English; Vietnamese is not supported.

The trainer writes a fresh run directory, manifest hashes, configuration, epoch
metrics, atomically replaced `last.pt` and validation-loss-selected `best.pt`.
It never reads the test split. Resume with the same configuration/manifests:

```bash
python -m ear.asr.train --device cuda --run-dir ear/asr/checkpoints/my_run --resume
```

Resume restores weights/optimizer/epoch/early stopping, not the exact previous
random-number stream. Use `--limit 64 --epochs 2 --workers 0` in a separate run
for a pipeline smoke test; its accuracy is not a trained-system result.

## Accuracy and speed gates

Freeze the selected checkpoint before final comparison. Evaluate whole utterances
with the actual streaming frontend/model, rather than only padded batches:

```bash
python -m ear.asr.evaluate --checkpoint frozen.pt --manifest ear/asr/data/manifests/test.jsonl --report new_result.json --threads 1
python -m ear.asr.evaluate --checkpoint frozen.pt --manifest ear/asr/data/manifests/test.jsonl --report new_int8_result.json --threads 1 --int8
python -m ear.asr.export_onnx --checkpoint frozen.pt --out ear/asr/exported/my_export
```

WER/CER, sentence exact, p50/p95 wall time and real-time factor are reported.
File inference includes read/resample/frontend/model/decode, excludes model load,
and evaluation excludes one startup warmup. Report thread counts and run on the
actual Pi, both alone and with Eye. `--int8` dynamically quantizes PyTorch GRU
and Linear; Conv remains FP32. Quality and Pi speed must be compared before use.
The ONNX export is whole-utterance only. ORT leaves this GRU FP32; that candidate
is only partially quantized and is not an ultra-small/full-INT8 model.

Pi PCM16 WAV inference uses NumPy/SciPy/PyTorch without loading librosa or
SoundFile. The HTK/Slaney mel matrix is checked against the original librosa
definition. SoundFile remains needed for LibriSpeech FLAC training; librosa is
used only by the PC reference test. Native Pi early-checkpoint measurements are
retained under `results/early_epoch_001/`: dynamic PyTorch INT8 was slower than
FP32 and is not selected for deployment.

The requested gates remain **unmet until measured**: lower WER than Whisper
small on the same frozen audio; lower p95 time than the owner's larger baseline;
acceptable command direction/distance/stop errors and concurrent Eye throughput.
The available Pi models are tiny, base.en and small.en. No large Whisper model
was found there. LibriSpeech clean speech does not establish owner-voice command
accuracy. Keep independent owner/noise recordings and intent labels for that test.

Microphone/VAD/command-recorder files remain placeholders. This change completes
the file/manifest training and inference path, not always-on speech capture.
The existing Windows/Whisper interface stays available during validation.

## Scratch baseline run (2026-12-11)

`checkpoints/librispeech_ctc_20261211/` completed three full epochs and is paused
with both last/best checkpoints preserved. The owner clarified a general-English
conversation target; compare pretrained streaming ASR before spending more compute
on this scratch baseline. Resume is explicit. Log: `ear/asr/train_20261211.log`.
`checkpoints/pilot_20261211/` is the 64-row/two-epoch smoke only.
`results/early_epoch_001/` is an explicitly early frozen checkpoint/diagnostic;
do not deploy it or label it a final accuracy result.
