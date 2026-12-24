"""Byte-in, plan-token-out mission planner trained on the v2 1M corpus (base + arm skills).
Run from the repository root:  PYTHONPATH=brain python3 -m training.train_mission_seq2seq OUT_DIR
Numbers are emitted digit by digit, so any distance/angle is representable."""
import argparse
import json
import math
import time
from pathlib import Path
from zipfile import ZipFile

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / 'brain/data/nimo_voice_missions_en_1m_v2/nimo_voice_missions_1m_v2.zip'
SPECIAL = ['<pad>', '<bos>', '<eos>'] + list('0123456789')
MAX_SRC, MAX_TGT = 256, 64


def flatten(value, path):
    if isinstance(value, dict):
        for k in sorted(value):
            yield from flatten(value[k], path + '.' + k if path else k)
    elif isinstance(value, bool) or not isinstance(value, int):
        yield path + '=' + str(value)
    else:
        yield path + '=#'
        yield from str(value)


def plan_tokens(plan):
    out = []
    for step in plan or []:
        out.append('@' + step['skill'])
        out.extend(flatten(step['args'], ''))
    return out


def tokens_plan(tokens):
    """Inverse of plan_tokens. Raises ValueError on malformed sequences."""
    plan, i = [], 0
    while i < len(tokens):
        t = tokens[i]; i += 1
        if t.startswith('@'):
            plan.append({'skill': t[1:], 'args': {}}); continue
        if not plan or '=' not in t:
            raise ValueError('malformed plan tokens')
        path, value = t.split('=', 1)
        if value == '#':
            digits = ''
            while i < len(tokens) and tokens[i].isdigit():
                digits += tokens[i]; i += 1
            if not digits:
                raise ValueError('number without digits')
            value = int(digits)
        node, keys = plan[-1]['args'], path.split('.')
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ValueError('conflicting path')
        if keys[-1] in node:
            raise ValueError('duplicate key')
        node[keys[-1]] = value
    return plan


def src_ids(text):
    return [1] + [b + 3 for b in text.casefold().encode()[:MAX_SRC - 2]] + [2]  # bytes shifted past pad/bos/eos


class Planner(nn.Module):
    def __init__(self, tgt_vocab, d=256, heads=8, enc=4, dec=3, ff=1024, dropout=.1):
        super().__init__()
        self.src_emb = nn.Embedding(259, d); self.tgt_emb = nn.Embedding(tgt_vocab, d)
        self.src_pos = nn.Embedding(MAX_SRC, d); self.tgt_pos = nn.Embedding(MAX_TGT, d)
        self.core = nn.Transformer(d, heads, enc, dec, ff, dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, tgt_vocab)

    def encode(self, src):
        x = self.src_emb(src) + self.src_pos(torch.arange(src.shape[1], device=src.device))
        return self.core.encoder(x, src_key_padding_mask=src == 0)

    def decode(self, memory, src, tgt):
        y = self.tgt_emb(tgt) + self.tgt_pos(torch.arange(tgt.shape[1], device=tgt.device))
        mask = self.core.generate_square_subsequent_mask(tgt.shape[1], device=tgt.device)
        return self.out(self.core.decoder(y, memory, tgt_mask=mask, tgt_is_causal=True,
                                          tgt_key_padding_mask=tgt == 0, memory_key_padding_mask=src == 0))

    def forward(self, src, tgt):
        return self.decode(self.encode(src), src, tgt)

    @torch.no_grad()
    def greedy(self, src, confidence=False):
        """Greedy tokens; with confidence also the lowest probability of any chosen token per row."""
        memory = self.encode(src)
        out = torch.ones(src.shape[0], 1, dtype=torch.long, device=src.device)
        done = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
        lowest = torch.ones(src.shape[0], device=src.device)
        for _ in range(MAX_TGT - 1):
            top, nxt = self.decode(memory, src, out)[:, -1].softmax(-1).max(-1)
            lowest = torch.where(done, lowest, torch.minimum(lowest, top))
            nxt[done] = 0
            out = torch.cat([out, nxt[:, None]], 1)
            done |= nxt == 2
            if done.all():
                break
        return (out[:, 1:], lowest) if confidence else out[:, 1:]


# Below this lowest-token probability the robot treats the plan as unheard and beeps 'unsure'. Chosen on the
# validation (harder-template) sentences: confidently-acted wrong plans 74 -> 36 for 21/322 correct ones rejected.
CONFIDENT = .9


class MissionPlanner:
    """Runtime wrapper: text -> plan list ([] = no task). Never raises on odd model output; returns None."""
    def __init__(self, path, device='cpu'):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        self.vocab = ckpt['vocab']; self.model = Planner(len(self.vocab), **ckpt['arch']).to(device).eval()
        self.model.load_state_dict(ckpt['model']); self.device = device

    def scored(self, texts):
        """[(plan, confidence)]: confidence = lowest token probability of the greedy plan (low = unsure)."""
        src = pad([src_ids(t) for t in texts]).to(self.device)
        result = []
        rows, lowest = self.model.greedy(src, confidence=True)
        for row, conf in zip(rows.tolist(), lowest.tolist()):
            toks = [self.vocab[i] for i in row[:row.index(2)]] if 2 in row else None
            try:
                result.append((tokens_plan(toks) if toks is not None else None, conf))
            except ValueError:
                result.append((None, conf))
        return result

    def plans(self, texts):
        return [plan for plan, _ in self.scored(texts)]

    def plan(self, text):
        return self.plans([text])[0]


def pad(rows, length=None):
    length = length or max(map(len, rows))
    return torch.tensor([r + [0] * (length - len(r)) for r in rows], dtype=torch.long)


def load_split(z, split, vocab=None):
    rows = [json.loads(l) for l in z.open(split + '.jsonl')]
    if vocab is None:
        vocab = SPECIAL + sorted({t for r in rows for t in plan_tokens(r['plan'])} - set(SPECIAL))
    index = {t: i for i, t in enumerate(vocab)}
    src, tgt, keep = [], [], []
    for r in rows:
        toks = plan_tokens(r['plan'])
        if any(t not in index for t in toks):
            continue  # unseen value token in a held-out split cannot be produced; counted below
        assert tokens_plan(toks) == (r['plan'] or []), r['id']
        src.append(src_ids(r['text'])); tgt.append([1] + [index[t] for t in toks] + [2]); keep.append(r)
    assert max(map(len, tgt)) <= MAX_TGT
    print(split, len(keep), 'rows,', len(rows) - len(keep), 'with tokens unseen in train', flush=True)
    return vocab, src, tgt, keep


def batches(src, tgt, size, shuffle):
    order = torch.randperm(len(src)).tolist() if shuffle else list(range(len(src)))
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        yield pad([src[j] for j in idx]), pad([tgt[j] for j in idx])


def evaluate(planner, rows, limit=None):
    rows = rows[:limit] if limit else rows
    ok = 0
    by_cat = {}
    for i in range(0, len(rows), 512):
        chunk = rows[i:i + 512]
        for r, p in zip(chunk, planner.plans([r['text'] for r in chunk])):
            hit = p == (r['plan'] or [])
            ok += hit
            c = by_cat.setdefault(r['category'], [0, 0]); c[0] += hit; c[1] += 1
    return ok / len(rows), {k: round(a / b, 4) for k, (a, b) in sorted(by_cat.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--corpus', type=Path, default=CORPUS)
    ap.add_argument('--resume', action='store_true', help='continue from OUT/last.pt (same --epochs)')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261219)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    with ZipFile(args.corpus) as z:
        vocab, src, tgt, _ = load_split(z, 'train')
        _, vsrc, vtgt, vrows = load_split(z, 'validation', vocab)
        _, _, _, trows = load_split(z, 'test', vocab)
    arch = dict(d=256, heads=8, enc=4, dec=3, ff=1024, dropout=.1)
    model = Planner(len(vocab), **arch).to(dev)
    print('params', sum(p.numel() for p in model.parameters()), 'vocab', len(vocab), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    steps = args.epochs * math.ceil(len(src) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=.05)
    best, log, start = -1., [], 1
    if args.resume and (args.out / 'last.pt').exists():
        state = torch.load(args.out / 'last.pt', map_location=dev, weights_only=False)
        model.load_state_dict(state['model']); opt.load_state_dict(state['opt']); sched.load_state_dict(state['sched'])
        best, log, start = state['best'], state['log'], state['epoch'] + 1
        torch.set_rng_state(state['rng'])
        print('resumed after epoch', state['epoch'], flush=True)
    for epoch in range(start, args.epochs + 1):
        model.train(); t0 = time.time(); total = n = 0
        for s, t in batches(src, tgt, args.batch, True):
            s, t = s.to(dev), t.to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
                logits = model(s, t[:, :-1])
            loss = F.cross_entropy(logits.float().reshape(-1, len(vocab)), t[:, 1:].reshape(-1),
                                   ignore_index=0, label_smoothing=.05)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step()
            total += loss.item(); n += 1
        model.eval()
        ckpt = {'model': model.state_dict(), 'vocab': vocab, 'arch': arch, 'epoch': epoch,
                'corpus': str(args.corpus.resolve().relative_to(ROOT))}
        torch.save(ckpt, args.out / 'model.tmp')
        planner = MissionPlanner(args.out / 'model.tmp', dev)
        acc, cats = evaluate(planner, vrows, 10000)
        entry = dict(epoch=epoch, loss=round(total / n, 4), val_exact=round(acc, 4), val_by_category=cats,
                     seconds=round(time.time() - t0))
        log.append(entry); print(json.dumps(entry), flush=True)
        if acc > best:
            best = acc; torch.save(ckpt, args.out / 'best.pt')
        # written last and atomically so --resume never sees a half-saved epoch
        torch.save({**ckpt, 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'best': best, 'log': log,
                    'rng': torch.get_rng_state()}, args.out / 'last.tmp')
        (args.out / 'last.tmp').replace(args.out / 'last.pt')
        (args.out / 'log.json').write_text(json.dumps(log, indent=1))
    planner = MissionPlanner(args.out / 'best.pt', dev)
    report = {'validation': evaluate(planner, vrows), 'test_heldout_frames': evaluate(planner, trows)}
    (args.out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
