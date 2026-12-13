# NIMO V4 — Language pre-training

Extract inside the existing `local_llm_assistant/brain` directory. No V3 source, checkpoint, tokenizer or dataset is overwritten. The existing Python environment, tokenizer and `training.train_nimo_v3e` are required.

## 1. Get the research corpus

The ConvLab transformation of DailyDialog (Li et al., IJCNLP 2017) is licensed CC BY-NC-SA 4.0. Use only under that license; not for commercial use. Attribution: https://aclanthology.org/I17-1099/ ; dataset https://huggingface.co/datasets/ConvLab/dailydialog . The ZIP contains data, not executable code. Downloaded corpus bytes are not included in this source archive. The download has not been tested in this runtime.

```bash
mkdir -p data/raw
curl -fL --retry 3 https://huggingface.co/datasets/ConvLab/dailydialog/resolve/745c179/data.zip -o data/raw/dailydialog_convlab.zip
python -m data.prepare_nimo_v4_language --dialogue-zip data/raw/dailydialog_convlab.zip
```

If the network or URL fails, obtain `data.zip` from the dataset page above, save it as `data/raw/dailydialog_convlab.zip`, then rerun preparation. The script expects `data/dialogues.json` inside the archive, the format documented by ConvLab's preprocess.py. It reads only train/validation for pretraining (test is not used). It keeps Ordinary Life, School Life, Attitude & Emotion, Relationship and Work. The NIMO robot portion uses only V3e train, removing normalized utterance duplicates and capping variants at eight per heuristic family. Known NIMO validation, challenge and original V2 test utterances are read only to filter normalized exact matches from the pretraining corpus. This is not semantic leakage detection. No test performance is used. DailyDialog validation is used for language loss only. The final instruction-stage V3e dataset retains its original limitations.

## 2. Pretrain from scratch

```bash
python -m training.train_nimo_v4_pretrain \
    --device cuda --epochs 100 --patience 8 \
    --batch-size 32 --steps-per-epoch 512 --lr 0.0003 \
    --reference checkpoints/nimo_v3e_100epochs/best.pt \
    --run-dir checkpoints/nimo_v4_pretrain
```

The reference checkpoint is used for architecture and vocabulary metadata only. No old weights are loaded. The objective is next-token prediction on the 259 base IDs (bytes and specials), with 67 action IDs reserved; full 326-output architecture remains. Data blocks contain 128 context positions by default, and are packed separately by source and split, with BOS/EOS boundaries. Expected sampling ratio is 75% DailyDialog / 25% NIMO robot blocks, with replacement. An epoch is 512 steps (2,097,152 supervised token exposures at batch 32 and block 128), not a full unique pass. The learning rate uses warmup and cosine decay. `best.pt` is selected by lowest DailyDialog validation LM loss, `random_init.pt` is the exact untrained initialization for the control, `last.pt` is the final epoch. Early stopping is allowed; set `--patience 100` to run the full 100 epochs absent errors. No optimizer resume is implemented in this stage. The run directory must be new. If CUDA runs out of memory use `--batch-size 16` and a new run directory. Do not run the action evaluator on the language-only checkpoint.

## 3. Controlled instruction fine-tuning (after pretraining)

Use the existing V3e trainer and its tokenized dataset, not a new tokenizer. Start two otherwise identical runs with the same seed/hyperparameters. Compare the pretraining intervention with the exact same random initialization. This isolates initialization for this recipe, not equal total compute. The older V3 checkpoints remain separate baselines.

```bash
python -m training.train_nimo_v3e --device cuda --epochs 100 --patience 8 --batch-size 64 --lr 0.0001 --samples-per-epoch 65536 --seed 42 --init-checkpoint checkpoints/nimo_v4_pretrain/best.pt --run-dir checkpoints/nimo_v4_instruction
python -m training.train_nimo_v3e --device cuda --epochs 100 --patience 8 --batch-size 64 --lr 0.0001 --samples-per-epoch 65536 --seed 42 --init-checkpoint checkpoints/nimo_v4_pretrain/random_init.pt --run-dir checkpoints/nimo_v4_control_scratch
```

The existing V3e trainer selects by macro exact; report micro exact, per-skill and refusal errors too. Use the existing action evaluator and challenge evaluator after instruction tuning only. Both validation and challenge are development sets now; final independent human-authored test remains to be created. This package implements stage 1 and provides a stage 3 comparison using the existing trainer; a separate semantic-learning stage is not implemented yet. No expected accuracy guarantee.

## Verification

Python syntax and ZIP integrity checked. CPU smoke: synthetic dialogue ZIP and local copy of generated V3e training dataset; data preparation, normalized held-out exclusion, 2 epochs x 3 optimization steps, checkpoint loading, random initialization distinct from old weights, weight updates, and required V3e initialization metadata checked with a tiny 10,758-parameter stand-in model and tokenizer stub. Actual 4.88M Transformer, full DailyDialog download, GPU training and full instruction fine-tuning have not been tested here. No hardware is accessed.
