"""CTC training with validation-only checkpoint selection and resumable optimizer state."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .acoustic_model import NimoASR
from .config import CONFIG_PATH, MANIFEST_DIR, load_config
from .dataset import SpeechDataset, collate
from .text_codec import VOCAB


def ctc_loss(model, batch, device):
    features, targets, lengths, target_lengths, _ = batch
    logits = model(features.to(device))
    loss = torch.nn.functional.ctc_loss(
        logits.float().log_softmax(-1).transpose(0, 1), targets.to(device),
        model.output_lengths(lengths), target_lengths, blank=0,
        zero_infinity=False)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite CTC loss; check audio and target lengths')
    return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--train', type=Path, default=MANIFEST_DIR / 'train.jsonl')
    parser.add_argument('--val', type=Path, default=MANIFEST_DIR / 'val.jsonl')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--limit', type=int, help='Smoke run only: first N samples per split')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.threads < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error('Threads and epochs must be positive')
    torch.set_num_threads(args.threads)
    config = load_config(args.config)
    training = config['training']
    if config['model']['vocab_size'] != len(VOCAB) or config['model']['blank_id'] != 0:
        parser.error('CTC vocabulary must match text_codec')
    random.seed(training['seed']); np.random.seed(training['seed']); torch.manual_seed(training['seed'])
    if args.train.resolve() == args.val.resolve():
        parser.error('Train and validation must be separate')
    train = SpeechDataset(args.train, config, augment=training['augmentation'],
                          max_duration=training['max_duration'], limit=args.limit)
    val = SpeechDataset(args.val, config, limit=args.limit)
    if {r['id'] for r in train.rows} & {r['id'] for r in val.rows}:
        parser.error('Train/validation sample overlap')
    if {r['speaker_id'] for r in train.rows} & {r['speaker_id'] for r in val.rows}:
        parser.error('Train/validation speaker overlap')
    workers = training['num_workers'] if args.workers is None else args.workers
    if workers < 0:
        parser.error('Workers cannot be negative')
    kwargs = dict(batch_size=training['batch_size'], collate_fn=collate, num_workers=workers)
    train_loader = DataLoader(train, shuffle=True, **kwargs)
    val_loader = DataLoader(val, **kwargs)
    model = NimoASR(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training['learning_rate'],
                                  weight_decay=training['weight_decay'])
    start_epoch = 1; best = float('inf'); bad_epochs = 0
    provenance = {'config': config, 'train_manifest': str(args.train.resolve()),
                  'val_manifest': str(args.val.resolve()), 'limit': args.limit}
    import hashlib
    for name, path in [('train_sha256', args.train), ('val_sha256', args.val)]:
        provenance[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.resume:
        if json.loads((args.run_dir / 'plan.json').read_text()) != provenance:
            parser.error('Resume config/data differ from the original run')
        saved = torch.load(args.run_dir / 'last.pt', map_location=args.device, weights_only=True)
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        start_epoch = saved['epoch'] + 1; best = saved['best_loss']; bad_epochs = saved['bad_epochs']
    else:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        (args.run_dir / 'plan.json').write_text(json.dumps(provenance, indent=2))
    epochs = args.epochs if args.epochs is not None else training['epochs']
    print(json.dumps({'parameters': model.count_parameters(), 'train': len(train), 'val': len(val),
                      'device': args.device, 'start_epoch': start_epoch, 'epochs': epochs}), flush=True)
    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter(); total = 0.; count = 0
        model.train()
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = ctc_loss(model, batch, args.device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), training['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch[-1]); count += len(batch[-1])
            if step % 100 == 0:
                print(json.dumps({'epoch': epoch, 'step': step, 'train_loss': total / count}), flush=True)
        model.eval(); val_total = 0.; val_count = 0
        with torch.inference_mode():
            for batch in val_loader:
                val_total += ctc_loss(model, batch, args.device).item() * len(batch[-1])
                val_count += len(batch[-1])
        val_loss = val_total / val_count
        improved = val_loss < best
        bad_epochs = 0 if improved else bad_epochs + 1
        best = min(best, val_loss)
        saved = {'config': config, 'vocab': VOCAB, 'model': model.state_dict(),
                 'optimizer': optimizer.state_dict(), 'epoch': epoch,
                 'best_loss': best, 'bad_epochs': bad_epochs}
        for name in (['last.pt', 'best.pt'] if improved else ['last.pt']):
            temporary = args.run_dir / (name + '.tmp')
            torch.save(saved, temporary); temporary.replace(args.run_dir / name)
        record = {'epoch': epoch, 'train_loss': total / count, 'val_loss': val_loss,
                  'seconds': time.perf_counter() - started, 'best': improved}
        with (args.run_dir / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        if bad_epochs >= training['patience']:
            break


if __name__ == '__main__':
    main()
