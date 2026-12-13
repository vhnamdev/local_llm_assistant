# NIMO V3a — compact action baseline (offline)

Requires the installed V2 generator modules, instruction_dataset.py, trained
V2 tokenizer, data/nimo_v2/{train,val}.jsonl, and existing model/config.py and
model/nimo.py (or --model module:class). Unzip from brain/. No V2 file is overwritten.

```
python -m data.prepare_nimo_v3
python -m training.train_nimo_v3 --device cuda --epochs 100 --batch-size 32 --lr 0.0003 --patience 8
python -m evaluation.evaluate_nimo_v3 --device cuda --split val
```

V3a reuses the V2 input BPE (1024 IDs) and adds a separate mapping of 67 typed
action IDs; these are NOT BPE merge rules or entries in the original tokenizer
JSON. Metadata and checkpoint record the mapping. Vocab = 1091, with fresh model
weights. Train/val samples remain unchanged, and test is not accessed. Only
schema-constrained exact match on validation selects best checkpoint (ties retain
earlier checkpoint); early stopping uses accuracy improvement. Raw and constrained
evaluation are reported separately. Grammar does not enforce arm state, so unsafe
arm predictions remain measurable. Neither output is safe for physical execution.

Expected preparation: 2748 train rows, 10070 supervised tokens; 702 val rows,
2576 supervised tokens. New outputs: data/nimo_v3/nimo_v2 and checkpoints/nimo_v3a.
Use a fresh --run-dir for another experiment, and --checkpoint for evaluation.

Tests in development: compile all modules; roundtrip all 678 action combinations;
prepare all train/val rows using mock byte encoder; one CPU epoch and both decoding
modes with a toy neural model. Not tested on user's real BPE, NIMO weights or CUDA.
No claimed accuracy from smoke-test model. V3a is not expanded or balanced yet.
