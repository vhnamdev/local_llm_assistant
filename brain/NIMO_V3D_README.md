# NIMO V3d — targeted contrastive expansion

Run from `brain/` after V3c is installed and prepared. No hardware access. Keep old checkpoints and source.

```bash
python -m data.generators.expand_nimo_v3d
python -m data.prepare_nimo_v3d --tokenizer byte
python -m training.train_nimo_v3d --device cuda --epochs 100 --batch-size 64 --lr 0.0003 --patience 8 --run-dir checkpoints/nimo_v3d_100epochs
python -m evaluation.evaluate_nimo_v3b --device cuda --split val --checkpoint checkpoints/nimo_v3d_100epochs/best.pt
python -m evaluation.analyze_nimo_errors --results checkpoints/nimo_v3d_100epochs/eval_val_constrained.jsonl
```

Expected generator output on reference V3c: 200696 train rows, 100348 normalized utterances, 702 unchanged validation rows. 112 inherited train rows (56 utterances) matching unsampled combinations of held-out validation templates are removed. 151510 new rows, 310 new core families with at least one accepted utterance. A core family is an authored template, not independent human language. All instantiations of V1/V2 validation templates under the V2 schema are blocked, as well as exact normalized validation utterances. This does not rule out semantic or near-duplicate leakage. Test split not read. Generation statistics saved in `data/nimo_v3d/generation_stats.json`.

Expected byte preparation: 326 total tokens (259 base + 67 actions), 766994 supervised train tokens, max sequence 116; val 2576 supervised tokens, max sequence 95. Source, tokenizer and model interfaces reuse V3c, training implementation is identical except dataset namespace. Early stopping uses macro exact; max epochs 100, patience 8; use patience 100 and a fresh run directory if intentionally running all 100. No resume across versions. Evaluation uses checkpoint metadata.

Validation has been consulted repeatedly and is a development set, not independent evidence. A new human-authored holdout is needed after freezing changes. Class imbalance remains: object classes have approximately 49k rows each, whereas greetings and status have 108 and 160; inverse-square-root sampling only partially corrects this. Synthetic labels are not independently human-reviewed. Do not connect this model to motors; independent safety gate required. Stop and ambiguous/unsupported commands need larger independent tests.

Verification performed: generator on reference V3c; schema/uniqueness/held-out family exclusion; byte tokenizer preparation using compatible test tokenizer; action roundtrip/label alignment on full dataset. CPU smoke attempt did not complete in available execution window. NIMO Transformer/GPU training not run here.
