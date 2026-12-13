"""One-shot diagnostic evaluation on the frozen V3e synthetic challenge.
Does not execute skills or use challenge labels as model input.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import torch
from tokenizer.bpe import load, encode
from model.config import ModelConfig
from data.action_codec_v3 import ActionCodec
from data.generators.generate_nimo_v2 import validate
from evaluation.action_metrics_v3 import predict, summarize

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--device', choices=('cpu','cuda','auto'), default='auto')
    a = p.parse_args()
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device)
    data = ROOT/'data/nimo_v3e'
    path = data/'challenge.jsonl'
    manifest = json.loads((data/'generation_stats.json').read_text())
    if digest(path) != manifest['sha256']['challenge']:
        raise ValueError('Challenge changed after generation')
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    for row in rows:
        validate(row)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    tok = ROOT/'tokenizer'/ck['tokenizer_file']
    if digest(tok) != ck['tokenizer_sha256']:
        raise ValueError('Tokenizer hash mismatch')
    merges, vocab, specials = load(tok)
    codec = ActionCodec(len(vocab)+len(specials), specials['<EOS>'])
    if codec.manifest != ck['action_tokens'] or codec.vocab_size != ck['config']['vocab_size']:
        raise ValueError('Action vocabulary mismatch')
    module, cls = ck['model_class'].split(':',1)
    model = getattr(importlib.import_module(module), cls)(ModelConfig(**ck['config'])).to(device)
    model.load_state_dict(ck['model'], strict=True)
    preds = predict(model, rows, codec, merges, specials, encode, device, constrained=True)
    stats = summarize(rows, preds)
    print('Synthetic challenge only |', len(rows), 'rows |', manifest['challenge_utterances'], 'distinct utterances')
    print('Checkpoint:', a.checkpoint, '| Epoch:', ck['epoch'])
    for name in ('valid','skill','exact'):
        print(f'{name}: {stats[name]}/{len(rows)} ({stats[name]/len(rows):.2%})')
    print('Macro exact:', f"{sum(c/n for c,n in stats['per_skill'].values())/len(stats['per_skill']):.2%}")
    print('Per-skill exact:', stats['per_skill'])
    print('Unexpected non-no_action:', stats['non_no_action_on_no_action'])
    print('Arm skill while unavailable:', stats['unavailable_arm_predictions'])
    # Diagnostic only: old challenge is now development data, not a blind test.
    from collections import Counter
    fields=Counter(); skill_errors=Counter(); wrong=[]
    for row,pred in zip(rows,preds):
        target=row['target']
        if pred==target: continue
        wrong.append({**row,'prediction':pred})
        if pred is None or pred['skill']!=target['skill']:
            skill_errors[(target['skill'],pred['skill'] if pred else 'INVALID')]+=1
        else:
            for k,v in target['args'].items():
                if pred['args'].get(k)!=v: fields[(target['skill'],k)]+=1
    print('Wrong skills:',skill_errors); print('Wrong fields given correct skill:',fields)
    for row in wrong: print(json.dumps(row,ensure_ascii=False))
    out=a.checkpoint.parent/(a.checkpoint.stem+'_challenge_diagnostics.jsonl')
    out.write_text(''.join(json.dumps(r)+'\n' for r in wrong),encoding='utf-8')
    print('Error rows:',out)

if __name__ == '__main__':
    main()
