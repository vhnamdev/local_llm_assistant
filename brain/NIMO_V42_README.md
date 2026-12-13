# NIMO V4.2 — Joint Semantic Instruction Training

Run commands from `brain/` in the existing local_llm environment. This archive adds three scripts and this README; no existing Python or Rust source is overwritten. Requires the already prepared V4.1 dataset (`data/nimo_v3/nimo_v41_byte`), old V3e challenge and manifest, V2 test, tokenizer and model modules, and `checkpoints/nimo_v4_pretrain/best.pt` (stage `v4_language_pretraining`). It does NOT require redoing language pretraining or V4.1 preparation if those outputs exist.

## 1. Freeze the test before training

```bash
python -m data.freeze_nimo_v42_benchmark
```

Creates `data/nimo_v42_benchmark/{test.jsonl,manifest.json}` once. 1,000 distinct normalized English utterances, each with arm available/unavailable, 2,000 rows. The generator checks normalized exact overlap against the actual V4.1 training and validation, old challenge and original V2 test. Quotas per command intent: 120 each for remember/find/look/pick/fetch, 100 each for move/turn, 20 each for greet/approach/follow/stay/stop/status/place, 30 each for express/no_action. Actual target skill counts differ because arm-dependent commands become no_action when unavailable. It is a newly frozen **synthetic** held-out benchmark, not independent human-authored commands, not a blind third-party test, not a semantic overlap guarantee. Prior dialogue pretraining overlap has not been audited. Never regenerate or inspect errors to optimize a model and then report the same test as untouched. Keep a separately authored human/ASR benchmark for a final paper.

## 2. Train V4.2

```bash
python -m training.train_nimo_v42 \
    --device cuda --epochs 100 --patience 100 \
    --batch-size 64 --samples-per-epoch 65536 \
    --lr 0.0001 --semantic-mix 0.20 \
    --skill-weight 0.25 --arg-weight 0.5 \
    --init-checkpoint checkpoints/nimo_v4_pretrain/best.pt \
    --run-dir checkpoints/nimo_v42_joint
```

Same V4.1 tokenized data, vocabulary, auxiliary objective and within-group sampling; 80/20 expected replay/semantic sampling. No additional augmentation targeted at the last two challenge errors. Changed initialization, learning rate, number of sampled examples and sampling mixture jointly, so this is not a clean single-variable ablation. 1024 optimizer steps/epoch, up to 102400 steps. New trainer validates the pretraining checkpoint stage (which lacks instruction validation hash). All val rows and up to 1024 train rows are checked for encoding alignment by default; `--full-alignment-check` checks every row. Benchmark file hashes are checked, but benchmark labels are never read by trainer. Old challenge is **development** data, no longer independent. Selection rule fixed before training: joint score = .75 * mean(val micro, val macro) + .25 * mean(old challenge micro, old challenge macro). `best.pt` maximizes joint score; `best_val.pt` maximizes validation mean; `best_dev.pt` maximizes old challenge exact; other best checkpoints track micro, macro, argument-bearing exact, and loss. Ties resolved by secondary criteria. The selection score is not safety certification. `last.pt` stores final weights; no optimizer resume. Baseline and metrics are logged, existing run dirs rejected. Keep all previous checkpoints.

## 3. Development evaluation

```bash
python -m evaluation.evaluate_nimo_v3b --device cuda --split val --checkpoint checkpoints/nimo_v42_joint/best.pt
python -m evaluation.diagnose_nimo_challenge --device cuda --checkpoint checkpoints/nimo_v42_joint/best.pt
```

## 4. Final held-out evaluation (after locking checkpoint choice)

```bash
python -m evaluation.evaluate_nimo_v42_benchmark --device cuda \
    --checkpoint checkpoints/nimo_v4_control/best.pt \
    checkpoints/nimo_v4_instruction/best.pt \
    checkpoints/nimo_v41_100epochs/last.pt \
    checkpoints/nimo_v42_joint/best.pt \
    --report-dir evaluation_reports/nimo_v42_frozen
```

Reports raw and constrained decoding, skill accuracy, micro/macro exact, paired both-state exact, missed stop, false action on no_action, unavailable arm predictions and wrong fields. Report includes per-checkpoint and dataset hashes and prediction rows. Constrained decoder enforces grammar, not physical safety. Compare the fixed candidates, never choose a checkpoint by test score. The 2,000 paired rows are not 2,000 independent utterances. No skills are executed. Emergency stop remains independent of SLM.

## Verification

Syntax checked. Reconstructed V3e training 218,028 rows + V4.1 augmentation 4,124 rows from previous source archives, benchmark generated 2,000 rows / 1,000 distinct utterances and passed exact normalized exclusion (178 authored template families after filtering in reconstruction). One-epoch CPU smoke test on 96 training and 32 validation rows with a 10,758-parameter fixture model, fixture byte tokenizer, real ActionCodec and old 98-row challenge passed; benchmark evaluator raw/constrained also ran on the fixture. Actual NIMO architecture, tokenizer file and GPU checkpoint have not been tested here. No accuracy result is promised.
