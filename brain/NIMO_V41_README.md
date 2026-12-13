# NIMO V4.1 — semantic and argument-aware fine-tuning

Extract into existing brain/ directory. Only new scripts; no changes to model/, tokenizer/, Rust skills/tools, previous datasets or checkpoints.

Requirements: existing V3e tokenized data in data/nimo_v3/nimo_v3e_byte, old challenge in data/nimo_v3e/challenge.jsonl, existing ActionCodec, evaluator V3b, and pretrained instruction checkpoint checkpoints/nimo_v4_instruction/best.pt. The checkpoint is loaded with strict state dict and tokenizer/action/validation hash checks. Do not regenerate tokenizer.

1. Diagnose V4 (old challenge is development data now):

```bash
python -m evaluation.diagnose_nimo_challenge --device cuda --checkpoint checkpoints/nimo_v4_instruction/best.pt
```

2. Prepare combined replay and semantic data:

```bash
python -m data.prepare_nimo_v41 --tokenizer byte
```

Expected on reconstructed V3e: 218028 replay + 4124 added = 222152 rows. Local counts may vary. New examples avoid normalized exact duplicates with existing train, val/challenge and original val/test template expansions. Not a guarantee of semantic independence. Preserves val.pt and val.jsonl byte-for-byte. If output already exists, inspect it or rename to a timestamped backup before rerunning. Do not delete old datasets.

3. Train:

```bash
python -m training.train_nimo_v41 --device cuda --epochs 100 --patience 100 --batch-size 64 --samples-per-epoch 32768 --lr 0.00001 --semantic-mix 0.35 --skill-weight 0.25 --arg-weight 0.5 --init-checkpoint checkpoints/nimo_v4_instruction/best.pt --run-dir checkpoints/nimo_v41_100epochs
```

Sampling probability: 65% V3e replay, 35% added examples in expectation, class/family weights within each pool, replacement. Action CE + .25 skill CE + .5 argument field CE; auxiliary label smoothing .01. No new output head. Cosine schedule after short warmup. 512 steps per epoch, full 100 epochs unless interrupted/error. Existing run directories are not overwritten. No optimizer resume support in this version; last.pt is a weights checkpoint.

Checkpoint candidates: best.pt = mean(micro, macro); best_micro.pt; best_macro.pt; best_args.pt = exact match on rows with arguments (requires correct skill); best_loss.pt; best_nonregression.pt = combined metric subject to baseline empirical gates; last.pt. All best candidates initially contain epoch 0 baseline. Equal primary scores use secondary metrics including loss. No physical safety certification. Choose research checkpoint on validation, not challenge.

4. Evaluate:

```bash
python -m evaluation.evaluate_nimo_v3b --device cuda --split val --checkpoint checkpoints/nimo_v41_100epochs/best.pt
python -m evaluation.analyze_nimo_errors --results checkpoints/nimo_v41_100epochs/eval_val_constrained.jsonl
python -m evaluation.diagnose_nimo_challenge --device cuda --checkpoint checkpoints/nimo_v41_100epochs/best.pt
```

Existing evaluator writes eval_val_*.jsonl to checkpoint parent directory; rerunning on another candidate in that directory overwrites those evaluation files. Copy them to descriptive names if comparing candidates. Challenge diagnostic outputs use checkpoint stem, and list wrong skills and fields. Challenge is no longer independent after repeated development; collect a larger fresh human-authored benchmark, including ASR and safety cases, before reporting final generalization. No changes to action schema: distances 10/20/30/50/100 cm, angles 15/30/45/90/180 deg. Does not implement open-ended numeric values or hardware execution.

Tested: generated full reconstructed V3e from provided source archives and validated augmentation counts; compiled all scripts; reduced fixture (256 replay + 4192 semantic, 702 val) using byte-compatible test tokenizer and 10758-parameter substitute model, CPU training one epoch/two optimizer steps, checkpoint saving and both evaluators succeeded. Actual V4 checkpoint/model/tokenizer from user's machine unavailable; full GPU training and full combined serialization not tested. No accuracy claims for V4.1.
