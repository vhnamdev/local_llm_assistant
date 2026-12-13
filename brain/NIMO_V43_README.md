# NIMO V4.3 — Paired state-consistency experiment

Additive patch for existing brain/ project. No dataset, tokenizer, model, controller, or Rust file modifications. Requires the V4.1 tokenized dataset and V4.2 frozen benchmark manifest already used in the user's V4.2 training.

## Method

Same pretraining initialization, V4.1 replay/semantic dataset, 80/20 sampling mixture, action/skill/argument objectives, scheduler and primary checkpoint selection as V4.2. Instead of sampling independent rows, sample exact-text true/false arm-state pairs, with pair mass equal to the sum of the original row masses. This preserves total replay/semantic mass but can change the row-level label marginals. Both states must exist exactly once within each source; incompatible pairs fail fast. No data expansion in this experiment.

Batch 64 contains 32 pairs. Jensen–Shannon divergence between the two 16-skill probability vectors, using the logits at each row's first supervised action position, is averaged over invariant-target pairs only. The JS term is masked out for capability-dependent targets. Same-target full action labels continue to receive standard supervised action loss. No additional model weights. JS directly regularizes skill distribution, not argument distribution or physical safety.

## Run (from brain/)

Unzip this archive into brain/. Keep existing run directories.

```bash
python -m training.train_nimo_v43 --device cuda --epochs 100 --patience 100 --batch-size 64 --samples-per-epoch 65536 --lr 0.0001 --semantic-mix 0.20 --skill-weight 0.25 --arg-weight 0.5 --consistency-weight 0.1 --seed 42 --init-checkpoint checkpoints/nimo_v4_pretrain/best.pt --run-dir checkpoints/nimo_v43_js01
```

Paired sampler control (same settings, only consistency weight changes):

```bash
python -m training.train_nimo_v43 --device cuda --epochs 100 --patience 100 --batch-size 64 --samples-per-epoch 65536 --lr 0.0001 --semantic-mix 0.20 --skill-weight 0.25 --arg-weight 0.5 --consistency-weight 0 --seed 42 --init-checkpoint checkpoints/nimo_v4_pretrain/best.pt --run-dir checkpoints/nimo_v43_js00
```

Optional `--full-alignment-check` verifies every tokenized row instead of a deterministic 1024-row training sample plus all validation. No optimizer resume. Existing run directory is rejected.

`best.pt` uses the unchanged V4.2 score (75% validation, 25% old 98-row dev; each averages micro/macro). `best_pair.pt` maximizes weighted both-state exact, tie-breaking by joint score. `best_safety.pt` minimizes the sum of missed stop, unexpected action and arm-unavailable error counts across validation and dev, tie-breaking by joint score. These metrics use constrained decoding; safety checkpoint is only a diagnostic name, not safety certification. Other V4.2 checkpoints remain. CSV logs include JS, invariant agreement, both-state exact, and missed stop. No scoring of the 2000-row benchmark during training. It is now a historical regression dataset because errors have been inspected.

Evaluate the prespecified best.pt of both arms:

```bash
python -m evaluation.evaluate_nimo_v42_benchmark --device cuda --checkpoint checkpoints/nimo_v43_js00/best.pt checkpoints/nimo_v43_js01/best.pt --report-dir evaluation_reports/nimo_v43_regression
```

Use original 2000-row benchmark as regression only, not a new independent test. For final research evaluation collect and freeze a new human-authored set, including many independent stop/negation commands and paired states, with no tuning after evaluation. Compare paired sampling vs V4.2 with caution (row marginals change); compare JS00 vs JS01 to isolate added JS at fixed paired sampling and hyperparameters. Repeat seeds before statistical claims.

## Verification in temporary environment

Rebuilt V2 through V3e from archived generator source, V4.1 augmentation: 218028 replay + 4124 semantic, 111076 complete pairs, 95229 invariant pairs. Verified old report pair metrics on V4.1 and V4.2. Unit-tested JS gradient for invariant/dependent pairs, including all-dependent batch. Syntax and one-epoch CPU smoke run on subset of rebuilt data with 10758-parameter substitute model and byte-tokenizer stand-in passed. Actual NIMO GPU checkpoint and real tokenizer not available in this environment. No full training run or physical testing performed.
