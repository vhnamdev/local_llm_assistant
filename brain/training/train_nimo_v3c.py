"""Train NIMO on action tokens only. Run from brain/ with python -m training.train_nimo_v3."""
import argparse
import csv
from collections import Counter
from functools import partial
from torch.utils.data import DataLoader, WeightedRandomSampler
import hashlib
import importlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from data.instruction_dataset import create_instruction_loader, InstructionDataset, collate_instruction, IGNORE_INDEX
from model.config import ModelConfig
from tokenizer.bpe import load, encode
from data.action_codec_v3 import ActionCodec
from evaluation.action_metrics_v3 import predict, summarize
from data.prepare_nimo_v3 import read_rows

ROOT = Path(__file__).resolve().parent.parent


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def masked_loss(logits, labels):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           labels.reshape(-1), ignore_index=IGNORE_INDEX,
                           reduction='sum')


@torch.no_grad()
def evaluate(model, loader, device, bf16):
    model.eval()
    total_loss = total_tokens = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        n = int((y != IGNORE_INDEX).sum().item())
        if n == 0:
            raise ValueError('Batch has no supervised tokens')
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            loss = masked_loss(model(x), y)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite validation loss')
        total_loss += loss.item()
        total_tokens += n
    return total_loss / total_tokens


def make_schedule(optimizer, steps, warmup):
    # LambdaLR sets the learning rate for update index 0 at initialization.
    def scale(i):
        if i < warmup:
            return (i + 1) / warmup
        progress = min(1., (i - warmup) / max(1, steps - warmup - 1))
        return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def save_checkpoint(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--min-delta', type=float, default=1e-3)
    p.add_argument('--warmup-ratio', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--dataset', choices=('nimo_v3c_byte','nimo_v3c_bpe'), default='nimo_v3c_byte')
    p.add_argument('--model', default='model.nimo:NIMO', help='module:class')
    p.add_argument('--run-dir', type=Path, default=None)
    p.add_argument('--resume', action='store_true', help='Resume last.pt with identical training settings')
    a = p.parse_args()
    if a.run_dir is None: a.run_dir=ROOT/'checkpoints'/a.dataset
    if min(a.epochs, a.batch_size, a.patience) < 1 or not (math.isfinite(a.lr) and a.lr > 0) or not (math.isfinite(a.min_delta) and a.min_delta >= 0) or not 0 <= a.warmup_ratio < 1:
        p.error('Invalid training settings')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(a.seed)

    data_dir = ROOT/'data/nimo_v3'/a.dataset
    meta = json.loads((data_dir/'metadata.json').read_text(encoding='utf-8'))
    tok = ROOT/'tokenizer'/meta['tokenizer_file']
    if file_hash(tok) != meta['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from tokenized dataset; regenerate data')
    merges, vocab, specials = load(tok)
    codec = ActionCodec(len(vocab)+len(specials), specials['<EOS>'])
    if codec.manifest != meta['action_tokens'] or codec.vocab_size != meta['vocab_size']:
        raise ValueError('Action vocabulary mismatch')
    val_rows = read_rows(data_dir/'val.jsonl')
    config = ModelConfig(vocab_size=meta['vocab_size'], context_length=meta['context_length'])
    pad = meta['special_tokens']['<PAD>']
    train_ds = InstructionDataset(data_dir/'train.pt')
    skill_ids = [next(y for y in row['labels'] if y != IGNORE_INDEX) for row in train_ds.rows]
    counts = Counter(skill_ids)
    # Square-root inverse frequency, not exact balancing; rare samples still repeat.
    weights = [counts[s]**-0.5 for s in skill_ids]
    sampler = WeightedRandomSampler(weights, len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler, num_workers=0, collate_fn=partial(collate_instruction,pad_id=pad))
    print('Training class counts:', {codec.reverse[s][1]:n for s,n in counts.items()})
    print('Sampling: inverse square-root skill frequency, with replacement')
    val_loader = create_instruction_loader(data_dir/'val.pt', a.batch_size, pad, shuffle=False)
    if not len(train_loader) or not len(val_loader):
        raise ValueError('Empty loader')
    module, cls = a.model.split(':', 1)
    model = getattr(importlib.import_module(module), cls)(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.01)
    steps = a.epochs * len(train_loader)
    warmup = int(steps * a.warmup_ratio)
    scheduler = make_schedule(optimizer, steps, warmup)
    signature = {'config': asdict(config), 'model_class': a.model, 'epochs': a.epochs,
                 'batch_size': a.batch_size, 'lr': a.lr, 'warmup_ratio': a.warmup_ratio,
                 'patience': a.patience, 'min_delta': a.min_delta, 'seed': a.seed,
                 'device': device.type, 'bf16': bf16, 'selection':'macro_exact', 'sampler':'inverse_sqrt', 'tokenizer_sha256': meta['tokenizer_sha256'],
                 'data_sha256': {s: file_hash(data_dir/s) for s in ('train.pt', 'val.pt', 'val.jsonl', 'metadata.json')}}
    a.run_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = a.run_dir/'best.pt', a.run_dir/'last.pt'
    csv_path = a.run_dir/'metrics.csv'
    start_epoch, best, anchor, bad, step = 1, -1., -1., 0, 0
    if a.resume:
        ck = torch.load(last_path, map_location='cpu', weights_only=True)
        if ck['signature'] != signature:
            raise ValueError('Resume requires identical training settings and data')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        start_epoch, best, anchor, bad, step = ck['epoch']+1, ck['best_macro_exact_rate'], ck['patience_anchor'], ck['bad_epochs'], ck['global_step']
        torch.set_rng_state(ck['torch_rng'])
        random.setstate(ck['python_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
        if not best_path.exists():
            raise FileNotFoundError(best_path)
        # Remove any metric rows from an interrupted, uncommitted epoch.
        with csv_path.open(newline='') as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = [r for r in reader if int(r['epoch']) < start_epoch]
        with csv_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
    else:
        if any(p.exists() for p in (best_path, last_path, csv_path)):
            raise FileExistsError('Run directory already contains results; use --resume or a new --run-dir')
        with csv_path.open('w', newline='') as f:
            csv.writer(f).writerow(['epoch','train_loss','val_loss','val_perplexity','lr','seconds','val_exact_rate','val_skill_rate','val_macro_exact_rate','best_macro_exact_rate'])

    print(f'Device: {device} | BF16: {bf16} | Parameters: {sum(p.numel() for p in model.parameters()):,}')
    print(f'Train batches: {len(train_loader)} | Max steps: {steps} | Warmup steps: {warmup}')
    print(f'Run directory: {a.run_dir}')
    if bad >= a.patience:
        print('Already early-stopped; use a fresh run for new settings.')
        return
    for epoch in range(start_epoch, a.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = total_tokens = 0
        for batch, (x,y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            n = int((y != IGNORE_INDEX).sum().item())
            if n == 0:
                raise ValueError('Batch has no supervised tokens')
            optimizer.zero_grad(set_to_none=True)
            used_lr = optimizer.param_groups[0]['lr']
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                loss_sum = masked_loss(model(x), y)
                loss = loss_sum / n
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            total_loss += loss_sum.item()
            total_tokens += n
            if batch == 1 or batch % 20 == 0 or batch == len(train_loader):
                print(f'Epoch {epoch}/{a.epochs} | Step {batch}/{len(train_loader)} | Loss {loss.item():.4f} | LR {used_lr:.3e}')
        train_loss = total_loss / total_tokens
        val = evaluate(model, val_loader, device, bf16)
        predictions = predict(model, val_rows, codec, merges, specials, encode, device, constrained=True)
        metrics = summarize(val_rows, predictions)
        exact = metrics['exact_rate']
        macro = sum(c/n for c,n in metrics['per_skill'].values()) / len(metrics['per_skill'])
        improved = macro > best
        if improved:
            best = macro
        if macro > anchor + a.min_delta:
            anchor, bad = macro, 0
        else:
            bad += 1
        ppl = math.exp(val) if val < 700 else float('inf')
        elapsed = time.perf_counter() - t0
        common = {'model': model.state_dict(), 'config': asdict(config), 'model_class': a.model,
                  'tokenizer_file': meta['tokenizer_file'], 'tokenizer_sha256': meta['tokenizer_sha256'],
                  'epoch': epoch, 'val_loss': val, 'val_exact_rate': exact, 'val_macro_exact_rate': macro, 'val_skill_rate': metrics['skill']/len(val_rows),
                  'action_tokens': codec.manifest, 'dataset': a.dataset, 'metadata_sha256': file_hash(data_dir/'metadata.json'), 'val_jsonl_sha256': file_hash(data_dir/'val.jsonl')}
        if improved:
            save_checkpoint(best_path, common)
        with csv_path.open('a', newline='') as f:
            csv.writer(f).writerow([epoch, train_loss, val, ppl, used_lr, elapsed, exact, metrics['skill']/len(val_rows), macro, best])
        save_checkpoint(last_path, {**common, 'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(), 'signature': signature, 'global_step': step,
             'best_macro_exact_rate': best, 'patience_anchor': anchor, 'bad_epochs': bad,
             'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(),
             'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []})
        print(f'Epoch {epoch} | Train loss: {train_loss:.4f} | Val loss: {val:.4f} | Val PPL: {ppl:.2f} | Time: {elapsed:.2f}s')
        print(f'Val skill: {metrics["skill"]}/{len(val_rows)} | Val exact: {exact:.2%} | Val macro: {macro:.2%} | Best macro: {best:.2%} | Patience: {bad}/{a.patience}' + (' | Saved best.pt' if improved else ''))
        if bad >= a.patience:
            print('Early stopping: no sufficient improvement.')
            break
    best_ck = torch.load(best_path, map_location='cpu', weights_only=True)
    print(f'Best epoch: {best_ck["epoch"]} | Best macro exact: {best_ck["val_macro_exact_rate"]:.2%} | Micro exact: {best_ck["val_exact_rate"]:.2%} | Val loss: {best_ck["val_loss"]:.6f}')
    print(f'Best checkpoint: {best_path}')


if __name__ == '__main__':
    main()
