# NIMO V5 — Decision-guided autoregressive generation

This experiment leaves the V4.3 JS00 SLM, tokenizer, action schema, and Rust tools/skills unchanged. The new Python decision module adds 77,736 trainable parameters (4,959,656 total with the 4,881,920-parameter SLM).

## Files
- `decision/nimo_v5_model.py`: independent byte-CNN-BiGRU classifier with 16 requested-intent and 8 category classes.
- `decision/train_nimo_v5.py`: train only the decision network from existing V4.1 data.
- `decision/evaluate_nimo_v5.py`: offline first-token soft fusion, validation-only calibration and regression evaluation. Also supports dry-run inference on a single sentence.

## Install and train
Extract the ZIP inside `brain/`. No existing files need to be overwritten. Requires the existing PyTorch environment, V4.1 prepared train/val JSONL, V4.2 frozen benchmark and V4.3 JS00 checkpoint. No new external dependencies. Do not regenerate the frozen benchmark.

```bash
python -m decision.train_nimo_v5 \
  --device cuda --epochs 100 --patience 15 \
  --batch-size 64 --samples-per-epoch 8192 --lr 0.001 \
  --seed 42 --run-dir checkpoints/nimo_v5_decision
```

Use a new run directory if it exists. `--patience 100` runs the full 100 epochs unless interrupted. No resume optimizer support in this pilot.

The decision classifier learns **requested intent** from the arm-available member of each labeled pair. It masks only known color+object phrases to `<item>` (the SLM still sees the original full sentence), deduplicates transformed training features, checks conflicting labels, removes any exact transformed validation overlap, and applies inverse square-root skill-frequency sampling. For the reconstructed V4.1 data this gives 8,996 unique training features from 111,076 paired utterances. It transfers manipulation probability to `no_action` and rejection-category mass when the arm is unavailable; this is a soft execution prior, not a hard controller safety gate. No benchmark labels enter training.

## Calibrate on legacy validation only

For the follow-up checkpoint-selection experiment, retain every epoch with
`--save-epochs` in a fresh training run directory. This only adds checkpoint
files; the default trainer, standalone best selection and early stopping are
unchanged. Then select epoch AND guidance by full hybrid validation actions:

```bash
python -m decision.select_nimo_v5_checkpoint --device cuda \
  --run-dir checkpoints/nimo_v5_hybrid_selection_seed42 \
  --report-dir evaluation_reports/nimo_v5_hybrid_checkpoint_selection
```

The selector evaluates the original two modes and four nonzero alpha values at
every saved epoch, plus the alpha-zero baseline. It reuses original validation
safety constraints and exact/macro/alpha ranking; earliest epoch wins remaining
ties. `selection.json` freezes the epoch/checkpoint hash and guidance before
dev/regression evaluation. Run the normal calibration command below with the
selected checkpoint path, verify it reproduces the frozen mode/alpha, then
evaluate fixed dev/regression. Calibrate/evaluate the same run's standalone
`best.pt` separately as a matched control. Historical runs may not reproduce
exactly under CUDA; compare selection methods within one training trajectory.
Searching many epochs increases validation selection pressure, so the 702-row
development result must not be presented as independent generalization.

```bash
python -m decision.evaluate_nimo_v5 --device cuda \
  --slm checkpoints/nimo_v43_js00/best.pt \
  --decision checkpoints/nimo_v5_decision/best.pt \
  --calibrate --report-dir evaluation_reports/nimo_v5_calibration
```

Baseline uses the existing constrained evaluator exactly. Other candidates add `alpha * log(P_decision)` to SLM logits **at the skill position only**. Compare category-only guidance (same category prior for every skill in that category) and fine-grained skill guidance. Alpha grid: 0.25, 0.5, 1, 2; alpha=0 baseline is always eligible. Apply 2% uniform smoothing to decision probabilities to avoid a hard mask. Subsequent arguments and EOS use the unchanged SLM and ActionCodec. This is a product-of-experts scoring heuristic; the scores are not claimed to be calibrated probabilities. The category-only path uses category head directly; the skill-guided path uses skill head, which shares a backbone with the auxiliary category head.

Choose on validation only: require no increase in missed stop, unexpected actions, arm-unavailable predictions and no decrease in exact count, then maximize exact, macro and prefer smaller alpha. Save both best-per-mode and overall selected configuration with checkpoint/data hashes in `calibration.json`. Alpha zero means the guidance has not earned selection. These constraints concern validation samples only, not physical safety.

## Evaluate fixed calibration on old dev and regression

```bash
python -m decision.evaluate_nimo_v5 --device cuda \
  --split dev --calibration evaluation_reports/nimo_v5_calibration/calibration.json \
  --report-dir evaluation_reports/nimo_v5_dev
python -m decision.evaluate_nimo_v5 --device cuda \
  --split regression --calibration evaluation_reports/nimo_v5_calibration/calibration.json \
  --report-dir evaluation_reports/nimo_v5_regression
```

These commands use default checkpoint paths; provide the same explicit `--slm`/`--decision` if you used different ones for calibration. Compare `Exact`, `Skill`, `Macro`, `Fixed`, `Regressed`, `Both`, `Missed stop`, `Unexpected`, `Arm unavailable`. `Fixed - Regressed` equals the net improvement in exact count. The old 2,000 rows are a regression set, not an independent final test. Use new human-authored data to assess deployment generalization. Do not tune alpha based on the regression result and then report it as held-out accuracy.

## Single command (dry run)

```bash
python -m decision.evaluate_nimo_v5 --device cuda \
  --calibration evaluation_reports/nimo_v5_calibration/calibration.json \
  --text 'Cancel your active task immediately.' --arm false \
  --report-dir evaluation_reports/nimo_v5_manual_01
```

## Test status and limitations
Local verification on 2026-12-06: `python -m unittest decision.test_nimo_v5 -v`
passes four contract tests (features/limits/conflicts, gradients/padding/save-load,
capability projection and deterministic first-token fusion/calibration selection).
Real V4.3 checkpoint alpha-zero equivalence was additionally checked. Actual
GPU pilot results and logs are documented in `../V5_WORKLOG.md`; the seed-42
pilot improved validation but reduced regression exact. No 99% claim is made.
The evaluator now records CUDA-synchronized single-pass batch wall times in
`summary.json` (and dry-run `prediction.json`), separating Decision Model and
SLM times. These include host preparation and cold-start effects; they are not
per-request p50/p95 latency or Raspberry Pi benchmarks.

The following paragraph describes verification before the original ZIP shipped:
The shipped modules were syntax-checked. Existing dataset generator sources were used to reconstruct 222,152 V4.1 rows, check all pairs and transformed-feature deduplication. CPU forward/backward, probability projection and one epoch of decision training (128 sampled examples) passed. Actual original ActionCodec and constrained prediction code were used to test alpha-zero equivalence and a deterministic toy SLM first-token correction. Calibration and regression CLIs passed against toy SLM / fixture tokenizer checkpoints; those fixtures are not included in this ZIP. No actual user SLM checkpoint/GPU training was run here; no improvement in real accuracy is claimed. Model probabilities may be confidently wrong. This pilot has no physical robot interface and cannot guarantee safety; stop and collision protection must remain independent of both neural models. Additional inference may add latency; measure on the Pi before deployment.
