# NIMO V3c — contrastive expansion

Run from brain/. Requires the existing V1/V2/V3a/V3b modules, V3b raw train/val JSONL, and tokenizer/nimo_v3b_byte.json. No original files are overwritten by extraction. New data is saved in data/nimo_v3c and data/nimo_v3/nimo_v3c_byte. Existing model/evaluation source and byte tokenizer are reused unchanged.

```bash
python -m data.generators.expand_nimo_v3c
python -m data.prepare_nimo_v3c --tokenizer byte
python -m training.train_nimo_v3c --device cuda --epochs 100 --batch-size 64 --lr 0.0003 --patience 8 --run-dir checkpoints/nimo_v3c_100epochs
python -m evaluation.evaluate_nimo_v3b --device cuda --split val --checkpoint checkpoints/nimo_v3c_100epochs/best.pt
python -m evaluation.analyze_nimo_errors --results checkpoints/nimo_v3c_100epochs/eval_val_constrained.jsonl
```

Optional prior error breakdown (read-only):
```
python -m evaluation.analyze_nimo_errors --results checkpoints/nimo_v3b_100epochs/eval_val_constrained.jsonl
```

Expected when starting from the original 17,536 V3b rows: 49,298 training rows, 24,649 distinct normalized training utterances, 702 unchanged validation rows; 180,664 supervised train tokens; max train sequence length 106; vocabulary 326. The previous test file is not accessed. Re-running data preparation overwrites only generated V3c data; never do so during a training run.

The primary change is data: shared request frames across object-related skills, statements/reported speech/prohibitions, extra daily interactions and stop/navigation commands. These are synthetic templates with combinations, not independent human utterances. Imbalance remains; inverse square-root sampling from V3b is retained, not exact balance. A 100-epoch maximum and patience 8 are proposed; run can stop early; use patience 100 for a full 100-epoch study. Number of optimizer steps and LR schedule change with dataset size; for causal attribution control for training budget and seed across experiments. Validation was already used to choose development direction; obtain a separately authored frozen holdout for final testing. No real-world safety guarantee; stop, context/wake word and hardware capability checks must be independent of model outputs.

Tests: generated all rows and tokenized with an API-compatible mock byte tokenizer, compared validation file byte-for-byte, verified schema, normalized train/val disjointness, action roundtrip, alignment; one CPU epoch on 256 train samples and all 702 validation rows using toy model; no real NIMO checkpoint or GPU training performed here. BPE optional path inherited but not tested. New evaluation uses existing V3b evaluator, which reads dataset identity from checkpoint.
