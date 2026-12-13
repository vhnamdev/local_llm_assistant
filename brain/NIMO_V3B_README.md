# NIMO V3b: expanded synthetic domain data + balanced sampling

Run from `brain/`. Requires V1/V2 and V3a files, existing tokenizer/bpe.py,
model/config.py, model/nimo.py, data/nimo_v2/train.jsonl and val.jsonl.
New files only; V2/V3a checkpoints/data remain untouched.

```
python -m data.generators.expand_nimo_v3b
python -m data.prepare_nimo_v3b --tokenizer byte
python -m training.train_nimo_v3b --device cuda --epochs 25 --batch-size 64 --lr 0.0003 --patience 6
python -m evaluation.evaluate_nimo_v3b --device cuda --split val
```

Expected train=17,536, val=702, 8,768 distinct normalized train utterances,
421 newly authored template families (including lexical combinations), 11 skips
for existing/validation collisions. Each command has two arm states. 65,210
supervised train tokens. Output size=326 for byte mode (256 UTF-8 bytes + 3
special IDs + 67 typed actions), max sequence length 99 on this dataset.
The existing BPE save/load API is reused with zero merges. Model architecture
unchanged apart from vocabulary-dependent embedding/head. No hardware calls.

Training samples are weighted by inverse square root of skill frequency,
with replacement, not fully balanced; rare utterances repeat. Checkpoint
selection uses macro exact across target skills. Micro exact and non-no_action
exact are reported separately. The old V2 validation is unchanged and remains
a development set; no test file is read by V3b. New independent human-written
holdout is needed for final evaluation because expansion may accidentally
reproduce old test phrasing. Negative instructions not to start a particular
skill are no_action; cancellation of already-active tasks needs explicit state
and independent safety/stop handling. No claim of real-world safety.

Optional same-data BPE comparison:
```
python -m data.prepare_nimo_v3b --tokenizer bpe
python -m training.train_nimo_v3b --dataset nimo_v3b_bpe --device cuda --epochs 25 --batch-size 64 --lr 0.0003 --patience 6
python -m evaluation.evaluate_nimo_v3b --device cuda --split val --checkpoint checkpoints/nimo_v3b_bpe/best.pt
```

If needed, use --model model.gpt:GPT on training. Use a different --run-dir
for another run; resume requires identical options. Re-preparation writes only
V3b generated data; do not regenerate while a run is in progress.

Checks in development: syntax; generate against prior V2 source in scratch
folder; all expanded rows schema and normalized split checks; byte encoding,
roundtrip and alignment across all train/val rows using an API-compatible
mock byte tokenizer; one CPU epoch on a stratified 64-row subset using a toy
network; raw/constrained evaluation on all 702 val rows. No actual NIMO GPU
training or existing user BPE test; optional BPE path not exercised. Accuracy
of smoke-test model is not meaningful.
