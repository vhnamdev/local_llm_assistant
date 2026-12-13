# NIMO V3f — Intent-aware training

Unzip in existing `brain/`. No new package, no dataset regeneration, no edits to existing files. Requires V3e tokenized data in `data/nimo_v3/nimo_v3e_byte/`, existing V3b evaluator, and V3e checkpoint. The real 4.88M-parameter model is loaded via the checkpoint's existing class/config.

```bash
python -m training.train_nimo_v3f --device cuda --epochs 100 --batch-size 64 --lr 0.00002 --patience 8 --samples-per-epoch 32768 --init-checkpoint checkpoints/nimo_v3e_100epochs/best.pt --run-dir checkpoints/nimo_v3f_100epochs
python -m evaluation.evaluate_nimo_v3b --device cuda --split val --checkpoint checkpoints/nimo_v3f_100epochs/best.pt
python -m evaluation.evaluate_nimo_challenge --device cuda --checkpoint checkpoints/nimo_v3f_100epochs/best.pt
```

Objective = full-vocabulary action CE + skill-weight * first-token skill-only CE, with 0.02 smoothing on the auxiliary skill loss only. No new model weights. Sampling combines example-level and heuristic template-family-level weights, with mild priority for remember/find_object. All validation records and a deterministic sample of up to 1024 train records are checked against the codec; use `--full-alignment-check` for all train rows. No challenge data is loaded by the trainer. Checkpoint selection maximizes mean(micro, macro) subject to both being no worse than the initial validation result and non-regression in stop/move/turn exact counts and arm/no_action error counts. These are empirical validation gates only, not physical safety guarantees. The initialization is epoch 0 and is retained if no candidate qualifies. `last.pt` stores model weights for inspection, not optimizer resume state. To rerun choose another `--run-dir`; no overwrite. Existing V3e data and checkpoints are not modified.

Validation has been used for development. The 98-row challenge is also now a development diagnostic, not an untouched final benchmark. Compare V3d/V3e/V3f on a new independently authored held-out set before claiming generalization.

Tests: Python compilation, CPU one-epoch smoke with 256 V3e training rows, 702 validation rows, two optimizer updates, and a 10,758-parameter test stand-in model/tokenizer. Existing evaluator loads resulting checkpoint. Full dataset/GPU training and actual V3e checkpoint are not verified in this environment; full-data CPU attempt exceeded the available execution limit. No claim of accuracy improvement.
