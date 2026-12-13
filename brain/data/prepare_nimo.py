"""Prepare an isolated NIMO instruction dataset using the existing BPE implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from data.instruction_dataset import format_sample, encode_sample, create_instruction_loader, IGNORE_INDEX

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ('train', 'val', 'test')


def read_samples(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    from tokenizer.bpe import train, save, load, encode, decode
    parser = argparse.ArgumentParser()
    parser.add_argument('--vocab-size', type=int, default=1024)
    args = parser.parse_args()
    if args.vocab_size < 259:
        parser.error('vocab-size must be at least 259 (256 bytes + 3 specials)')
    source = ROOT / 'data/nimo_v2'
    output = source / f'tokenized_{args.vocab_size}'
    output.mkdir(parents=True, exist_ok=True)
    train_rows = read_samples(source / 'train.jsonl')
    corpus = '\n'.join(p + t for p, t in map(format_sample, train_rows))
    _, merges, vocab = train(corpus, args.vocab_size - 3)
    specials = {s: len(vocab) + i for i, s in enumerate(('<BOS>', '<EOS>', '<PAD>'))}
    tokenizer_path = ROOT / 'tokenizer' / f'nimo_v2_{args.vocab_size}.json'
    save(tokenizer_path, merges, specials)
    merges, vocab, specials = load(tokenizer_path)
    vocab_size = len(vocab) + len(specials)
    metadata = {'vocab_size': vocab_size, 'context_length': 256,
                'tokenizer_file': tokenizer_path.name,
                'tokenizer_sha256': hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                'special_tokens': specials, 'splits': {}}
    for split in SPLITS:
        records = []
        for sample in read_samples(source / f'{split}.jsonl'):
            prompt, target = format_sample(sample)
            for part in (prompt, target):
                if decode(encode(part, merges), vocab) != part:
                    raise ValueError('Tokenizer roundtrip failed')
            row = encode_sample(sample, merges, specials, encode)
            if not all(0 <= i < vocab_size for i in row['input_ids']):
                raise ValueError('Input token out of range')
            expected = encode(target, merges) + [specials['<EOS>']]
            assert [i for i in row['labels'] if i != IGNORE_INDEX] == expected
            assert all(y == x or y == IGNORE_INDEX for y, x in zip(row['labels'][:-1], row['input_ids'][1:]))
            records.append(row)
        torch.save(records, output / f'{split}.pt')
        stats = {'samples': len(records), 'input_tokens': sum(len(r['input_ids']) for r in records),
                 'supervised_tokens': sum(sum(y != IGNORE_INDEX for y in r['labels']) for r in records),
                 'max_sequence_length': max(len(r['input_ids']) for r in records)}
        metadata['splits'][split] = stats
        print(f'{split}: {stats}')
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    loader = create_instruction_loader(output / 'train.pt', 16, specials['<PAD>'], shuffle=False)
    x, y = next(iter(loader))
    assert x.shape == y.shape and x.dtype == y.dtype == torch.long
    assert (y[x == specials['<PAD>']] == IGNORE_INDEX).all()
    print('Actual vocabulary size:', vocab_size)
    print('Batch X:', x.shape, 'Batch Y:', y.shape)
    print('Tokenizer:', tokenizer_path)
    print('Output:', output)
    print('Instruction dataset checks: PASS')


if __name__ == '__main__':
    main()
