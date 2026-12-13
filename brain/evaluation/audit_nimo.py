"""Read-only audit of the V2 checkpoint and train/validation datasets; no robot I/O."""
import argparse
from collections import defaultdict
import hashlib
import importlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from data.instruction_dataset import encode_sample, create_instruction_loader, IGNORE_INDEX
from evaluation.evaluate_nimo import make_prefix, generate_batch, assess
from model.config import ModelConfig
from tokenizer.bpe import load, encode

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--batch-size', type=int, default=32)
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('batch size must be positive')
    device = torch.device(a.device)
    ck = torch.load(ROOT/'checkpoints/nimo_v2_pilot/best.pt', map_location='cpu', weights_only=True)
    tok = ROOT/'tokenizer'/ck['tokenizer_file']
    assert hashlib.sha256(tok.read_bytes()).hexdigest() == ck['tokenizer_sha256'], 'Tokenizer hash mismatch'
    merges, vocab, specials = load(tok)
    config = ModelConfig(**ck['config'])
    module, cls = ck['model_class'].split(':', 1)
    model = getattr(importlib.import_module(module), cls)(config)
    model.load_state_dict(ck['model'], strict=True)
    model.to(device).eval()
    print(f'Checkpoint epoch: {ck["epoch"]} | Saved val loss: {ck["val_loss"]:.6f}')
    source = ROOT/'data/nimo_v2'
    for split in ('train', 'val'):
        rows = [json.loads(line) for line in (source/f'{split}.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        path = source/'tokenized_1024'/f'{split}.pt'
        stored = torch.load(path, map_location='cpu', weights_only=True)
        assert len(rows) == len(stored), f'{split}: count mismatch'
        groups = defaultdict(list)
        for row, record in zip(rows, stored):
            expected = encode_sample(row, merges, specials, encode, config.context_length)
            assert expected == record, f'{split}: saved token mismatch: {row["text"]!r}'
            prefix = make_prefix(row, merges, specials)
            first = next(i for i,y in enumerate(record['labels']) if y != IGNORE_INDEX)
            assert prefix == record['input_ids'][:first+1], f'{split}: prompt mismatch'
            groups[len(prefix)].append((row, prefix))
        print(f'\n{split.upper()}: {len(rows)} samples | Prompt/token alignment: PASS')
        loader = create_instruction_loader(path, a.batch_size, specials['<PAD>'], shuffle=False)
        count = correct = loss_sum = first_correct = first_count = 0
        for x,y in loader:
            x,y = x.to(device),y.to(device)
            logits = model(x).float()
            mask = y != IGNORE_INDEX
            pred = logits.argmax(-1)
            loss_sum += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE_INDEX, reduction='sum').item()
            count += mask.sum().item()
            correct += ((pred==y)&mask).sum().item()
            indices = mask.long().argmax(dim=1)
            rr = torch.arange(y.shape[0], device=device)
            first_correct += (pred[rr,indices]==y[rr,indices]).sum().item()
            first_count += y.shape[0]
        print(f'Teacher-forced loss (FP32): {loss_sum/count:.6f}')
        print(f'Teacher-forced token accuracy: {correct/count:.2%}')
        print(f'First answer token accuracy: {first_correct/first_count:.2%}')
        results = []
        for group in groups.values():
            for start in range(0,len(group),a.batch_size):
                batch = group[start:start+a.batch_size]
                outputs = generate_batch(model,[prefix for _,prefix in batch],specials,vocab,device,64)
                results.extend(assess(row,text,reason) for (row,_),(text,reason) in zip(batch,outputs))
        for name,key in [('JSON validity','json_ok'),('Skill accuracy','skill_ok'),('Exact match','exact_ok')]:
            n = sum(r[key] for r in results)
            print(f'Greedy {name}: {n}/{len(results)} ({n/len(results):.2%})')
    print('\nAudit finished. No model, dataset or checkpoint files modified; no test split used.')


if __name__ == '__main__':
    main()
