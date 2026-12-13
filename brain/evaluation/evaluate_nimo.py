"""Offline greedy decoding and semantic evaluation of NIMO V2. No robot I/O."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib
import json
from pathlib import Path
import time

import torch
from data.instruction_dataset import format_sample
from data.generators.generate_nimo_v2 import SCHEMA, ARM_SKILLS
from model.config import ModelConfig
from tokenizer.bpe import load, encode, decode

ROOT = Path(__file__).resolve().parents[1]


def no_duplicate_keys(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError('duplicate JSON key')
        result[k] = v
    return result


def parse_action(text, ended):
    try:
        action = json.loads(text, object_pairs_hook=no_duplicate_keys)
    except (ValueError, TypeError):
        return None, False, False
    if not isinstance(action, dict) or set(action) != {'skill', 'args'}:
        return action, True, False
    skill, args = action['skill'], action['args']
    if not isinstance(skill, str) or skill not in SCHEMA or not isinstance(args, dict):
        return action, True, False
    schema = SCHEMA[skill]
    valid = set(args) == set(schema) and all(
        type(args[k]) is type(allowed[0]) and args[k] in allowed
        for k, allowed in schema.items())
    return action, True, bool(valid and ended)


def make_prefix(row, merges, specials):
    # format_sample requires a target but only its prompt is used for inference.
    prompt, _ = format_sample({**row, 'target': {}})
    return [specials['<BOS>']] + encode(prompt, merges)


@torch.inference_mode()
def generate_batch(model, prefixes, specials, vocab, device, max_new):
    # All prefixes in a batch have the same length: no padding before the answer.
    x = torch.tensor(prefixes, dtype=torch.long, device=device)
    limit = min(max_new, model.config.context_length - x.shape[1])
    if limit <= 0:
        raise ValueError('Prompt exceeds available context')
    eos, bos, pad = (specials[k] for k in ('<EOS>', '<BOS>', '<PAD>'))
    outputs = [[] for _ in prefixes]
    reasons = ['limit'] * len(prefixes)
    active = [True] * len(prefixes)
    for _ in range(limit):
        ids = model(x)[:, -1, :].argmax(dim=-1)
        for i, token in enumerate(ids.tolist()):
            if not active[i]:
                continue
            if token == eos:
                reasons[i], active[i] = 'eos', False
            elif token in (bos, pad) or token not in vocab:
                reasons[i], active[i] = 'invalid_token', False
            else:
                outputs[i].append(token)
        if not any(active):
            break
        x = torch.cat((x, ids[:, None]), dim=1)
    return [(decode(tokens, vocab), reason) for tokens, reason in zip(outputs, reasons)]


def assess(row, text, reason):
    action, json_ok, schema_ok = parse_action(text, reason == 'eos')
    expected = row['target']
    pred_skill = action.get('skill') if isinstance(action, dict) else None
    # Strict schema checks include type and EOS; do not count malformed output as correct.
    skill_ok = schema_ok and pred_skill == expected['skill']
    args_ok = skill_ok and action['args'] == expected['args']
    arm_ok = schema_ok and (row['state']['arm_available'] or pred_skill not in ARM_SKILLS)
    return {'text': row['text'], 'state': row['state'], 'target': expected,
            'raw_output': text, 'prediction': action, 'termination': reason,
            'json_ok': json_ok, 'schema_ok': schema_ok, 'skill_ok': skill_ok,
            'exact_ok': args_ok, 'state_ok': arm_ok,
            'arm_selected_when_unavailable': (not row['state']['arm_available'] and isinstance(pred_skill, str) and pred_skill in ARM_SKILLS),
            'non_no_action_prediction': (expected['skill'] == 'no_action' and isinstance(pred_skill, str) and pred_skill != 'no_action')}


def rate(name, n, d):
    print(f'{name}: {n}/{d} ({100*n/d:.2f}%)' if d else f'{name}: N/A (0 samples)')


def report(results):
    n = len(results)
    for label, key in [('JSON validity','json_ok'), ('Schema + EOS validity','schema_ok'),
                       ('Skill accuracy (strict)','skill_ok'), ('Exact match','exact_ok'),
                       ('State + schema validity','state_ok')]:
        rate(label, sum(r[key] for r in results), n)
    correct_skill = [r for r in results if r['skill_ok'] and r['target']['args']]
    rate('All arguments correct | correct skill, nonempty args', sum(r['exact_ok'] for r in correct_skill), len(correct_skill))
    for label, group in [('Stop exact match', [r for r in results if r['target']['skill']=='stop']),
                         ('Unavailable arm rejection exact match', [r for r in results if r['target']=={'skill':'no_action','args':{'reason':'unavailable'}}]),
                         ('No-action exact match', [r for r in results if r['target']['skill']=='no_action'])]:
        rate(label, sum(r['exact_ok'] for r in group), len(group))
    rate('Arm selected while unavailable (lower is better)', sum(r['arm_selected_when_unavailable'] for r in results), sum(not r['state']['arm_available'] for r in results))
    rate('Non-no_action predicted on no_action (lower is better)', sum(r['non_no_action_prediction'] for r in results), sum(r['target']['skill']=='no_action' for r in results))
    print('Termination:', dict(Counter(r['termination'] for r in results)))
    groups = defaultdict(list)
    for r in results:
        groups[r['target']['skill']].append(r)
    print('\nPer-skill exact match:')
    for skill, rows in sorted(groups.items()):
        rate(skill, sum(r['exact_ok'] for r in rows), len(rows))
    print('\nFirst 5 errors:')
    for r in [r for r in results if not r['exact_ok']][:5]:
        print(json.dumps({k:r[k] for k in ('text','state','target','raw_output','termination')}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/nimo_v2_pilot/best.pt')
    p.add_argument('--split', choices=('val','test'), default='val')
    p.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--text')
    p.add_argument('--arm', choices=('true','false'), default='false')
    a = p.parse_args()
    if min(a.batch_size, a.max_new_tokens) < 1:
        p.error('batch size and generation limit must be positive')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    tok = ROOT/'tokenizer'/ck['tokenizer_file']
    if hashlib.sha256(tok.read_bytes()).hexdigest() != ck['tokenizer_sha256']:
        raise ValueError('Tokenizer hash mismatch')
    merges, vocab, specials = load(tok)
    config = ModelConfig(**ck['config'])
    if len(vocab)+len(specials) != config.vocab_size:
        raise ValueError('Vocabulary mismatch')
    module, cls = ck['model_class'].split(':',1)
    model = getattr(importlib.import_module(module), cls)(config)
    model.load_state_dict(ck['model'], strict=True)
    model.to(device).eval()
    print(f'Device: {device} | Best epoch: {ck["epoch"]} | Val loss: {ck["val_loss"]:.6f}')
    if a.text is not None:
        row = {'text':a.text, 'state':{'arm_available':a.arm=='true'}}
        text, reason = generate_batch(model,[make_prefix(row,merges,specials)],specials,vocab,device,a.max_new_tokens)[0]
        action, json_ok, schema_ok = parse_action(text,reason=='eos')
        state_ok = schema_ok and (row['state']['arm_available'] or action['skill'] not in ARM_SKILLS)
        print('Raw output:',text)
        print('Termination:',reason,'| JSON:',json_ok,'| Schema + EOS:',schema_ok,'| State:',state_ok)
        print('Offline only: no action executed.')
        return
    with (ROOT/'data/nimo_v2'/f'{a.split}.jsonl').open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        prefix = make_prefix(row,merges,specials)
        groups[len(prefix)].append((i,prefix))
    results = [None]*len(rows)
    start = time.perf_counter()
    for group in groups.values():
        for j in range(0,len(group),a.batch_size):
            batch = group[j:j+a.batch_size]
            generated = generate_batch(model,[prefix for _,prefix in batch],specials,vocab,device,a.max_new_tokens)
            for (i,_),(text,reason) in zip(batch,generated):
                results[i] = assess(rows[i],text,reason)
    print(f'\nSplit: {a.split} | Samples: {len(rows)} | Wall time: {time.perf_counter()-start:.2f}s')
    report(results)
    out = a.checkpoint.parent/f'eval_{a.split}.jsonl'
    with out.open('w',encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print('Results:',out)


if __name__=='__main__':
    main()
