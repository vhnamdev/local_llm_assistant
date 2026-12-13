"""Build train-only language corpus, reusing NIMO V3e's byte tokenizer."""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import torch
from tokenizer.bpe import load, encode
from data.action_codec_v3 import ActionCodec
from data.generators.generate_nimo_v2 import SCHEMA

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = {'Ordinary Life', 'School Life', 'Attitude & Emotion', 'Relationship', 'Work'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def clean(text):
    return ' '.join(unicodedata.normalize('NFC', text).replace('’', "'").split())


def key(text):
    return ' '.join(re.findall(r'\w+', clean(text).casefold()))


def family_patterns():
    result = []
    for field in ('object', 'color', 'direction', 'destination'):
        words = {str(v).casefold() for args in SCHEMA.values() for v in args.get(field, [])}
        if words:
            result.append((re.compile(r'\b(?:'+'|'.join(re.escape(v) for v in sorted(words, key=lambda v:(-len(v),v)))+r')\b'), '@'+field+'@'))
    return result


def family(text, patterns):
    text = clean(text).casefold()
    for pattern, replacement in patterns:
        text = pattern.sub(replacement, text)
    text = re.sub(r'\b\d+(?:\.\d+)?\b', '@number@', text)
    text = re.sub(r'^\s*(?:nimo\s*[,!:]?\s*|please\s+)+', '', text)
    text = re.sub(r'[,;:!?\.]+', ' ', text)
    text = re.sub(r'\s+please\s*$', '', text)
    return ' '.join(text.split())


def pack(documents, block_size, merges, specials, base_size):
    # Pack within one split/source only; BOS/EOS mark document boundaries.
    ids = []
    for doc in documents:
        body = encode(doc, merges)
        if any(not 0 <= t < base_size for t in body):
            raise ValueError('Text token outside base vocabulary')
        ids.extend([specials['<BOS>'], *body, specials['<EOS>']])
    if len(ids) < block_size+1:
        raise ValueError('Corpus too small for one block')
    # Adjacent blocks overlap by one token so no target is lost except final tail.
    blocks = torch.tensor(ids, dtype=torch.int16).unfold(0, block_size+1, block_size).contiguous()
    return blocks, len(ids)


def read_dialogues(path):
    # Parse JSON, never execute external scripts or extract archive paths.
    with ZipFile(path) as z:
        info = z.getinfo('data/dialogues.json')
        if info.file_size > 300_000_000:
            raise ValueError('Unexpected dialogue archive size')
        return json.loads(z.read(info))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dialogue-zip', type=Path, required=True)
    p.add_argument('--out', type=Path, default=ROOT/'data/nimo_v4_language')
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--variants-per-family', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.out.exists():
        p.error('Output exists; choose a new --out (no overwrite)')
    meta_path = ROOT/'data/nimo_v3/nimo_v3e_byte/metadata.json'
    meta = json.loads(meta_path.read_text())
    tok = ROOT/'tokenizer'/meta['tokenizer_file']
    if digest(tok) != meta['tokenizer_sha256']:
        raise ValueError('Tokenizer hash mismatch')
    merges, vocab, specials = load(tok)
    base_size = len(vocab)+len(specials)
    codec = ActionCodec(base_size, specials['<EOS>'])
    if merges or base_size != 259 or codec.vocab_size != meta['vocab_size'] or codec.manifest != meta['action_tokens'] or specials != meta['special_tokens']:
        raise ValueError('Expected unchanged V3e byte/action vocabulary')
    if not 8 <= a.block_size <= meta['context_length'] or a.variants_per_family < 1:
        p.error('Invalid block size or family cap')
    # Only inspect held-out text to exclude exact normalized matches; never train on it.
    heldout = [ROOT/'data/nimo_v3e/val.jsonl', ROOT/'data/nimo_v3e/challenge.jsonl', ROOT/'data/nimo_v2/test.jsonl']
    blocked = {key(r['text']) for path in heldout for r in rows(path)}
    blocked.discard('')
    src = ROOT/'data/nimo_v3e/train.jsonl'
    rng = random.Random(a.seed)
    pats = family_patterns()
    families = defaultdict(list)
    seen = set()
    rejected = Counter()
    for row in rows(src):
        text = clean(row['text'])
        k = key(text)
        if not k or k in blocked:
            rejected['robot_empty_or_heldout'] += 1
            continue
        if k in seen:
            continue
        seen.add(k)
        families[family(text, pats)].append(text)
    robot = [text for g in families.values() for text in rng.sample(g, min(len(g), a.variants_per_family))]
    rng.shuffle(robot)
    dialogue = {'train': [], 'validation': []}
    counts = Counter()
    dialogues = read_dialogues(a.dialogue_zip)
    # Validation wins if an identical full dialogue exists in both original splits.
    seen_dialogue = set()
    for split in ('validation', 'train'):
        for d in dialogues:
            if d['data_split'] != split or not (set(d['domains']) & DOMAINS):
                continue
            turns = [clean(t['utterance']) for t in d['turns'] if clean(t['utterance'])]
            if not turns or any(key(t) in blocked for t in turns):
                rejected[f'dialogue_{split}_empty_or_heldout'] += 1
                continue
            signature = tuple(key(t) for t in turns)
            if signature in seen_dialogue:
                rejected[f'dialogue_{split}_duplicate'] += 1
                continue
            seen_dialogue.add(signature)
            # Retain chronological turns but no artificial speaker labels.
            dialogue[split].append('\n'.join(turns))
            counts[split] += 1
        rng.shuffle(dialogue[split])
    sources = {'dialogue_train':dialogue['train'], 'robot_train':robot, 'dialogue_val':dialogue['validation']}
    data = {}; statistics = {}
    for name, docs in sources.items():
        tensor, ntokens = pack(docs, a.block_size, merges, specials, base_size)
        data[name] = tensor
        statistics[name] = {'documents':len(docs), 'tokens_before_tail_drop':ntokens, 'blocks':len(tensor), 'supervised_tokens':len(tensor)*a.block_size}
    manifest = {'tokenizer_file':meta['tokenizer_file'], 'tokenizer_sha256':digest(tok), 'action_tokens':codec.manifest,
                'vocab_size':codec.vocab_size, 'base_size':base_size,'context_length':meta['context_length'],
                'special_tokens':specials, 'block_size':a.block_size, 'seed':a.seed, 'domains':sorted(DOMAINS),
                'variants_per_family':a.variants_per_family, 'robot_families':len(families), 'rejected':dict(rejected),
                'dialogue_source':'ConvLab/dailydialog; Li et al. 2017; CC BY-NC-SA 4.0',
                'dialogue_zip_sha256':digest(a.dialogue_zip), 'robot_source_sha256':digest(src),
                'heldout_sha256':{str(path.relative_to(ROOT)):digest(path) for path in heldout}, 'statistics':statistics}
    a.out.mkdir(parents=True, exist_ok=False)
    for name, tensor in data.items():
        torch.save(tensor, a.out/f'{name}.pt')
    manifest['tensor_sha256'] = {name:digest(a.out/f'{name}.pt') for name in data}
    (a.out/'metadata.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest['statistics'],indent=2))
    print('Robot families:',len(families),'| Exclusions:',dict(rejected))
    print('Corpus checks PASS (exact normalized utterances and full-dialogue duplicates; not semantic decontamination)')
    print('Output:',a.out)


if __name__ == '__main__':
    main()
