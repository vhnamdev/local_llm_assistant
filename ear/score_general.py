"""Score a completed paired benchmark using Whisper English normalization (run on PC)."""
import argparse
import json
from pathlib import Path

import numpy as np
from whisper_normalizer.english import EnglishTextNormalizer

from .asr.evaluate import scores


def summarize(report):
    if not report.get('complete'):
        raise ValueError('Benchmark is incomplete')
    normalize = EnglishTextNormalizer()
    models = {}
    ids = None
    candidates = {r['model'] for r in report['results']} - {'whisper_small'}
    if len(candidates) != 1:
        raise ValueError('Expected exactly one ASR candidate')
    for name in ('whisper_small', candidates.pop()):
        rows = [r for r in report['results'] if r['model'] == name]
        current = [r['id'] for r in rows]
        if not rows or len(set(current)) != len(current) or (ids is not None and current != ids):
            raise ValueError('Missing, duplicated or unpaired benchmark rows')
        ids = current
        models[name] = {**scores([normalize(r['reference']) for r in rows], [normalize(r['text']) for r in rows]),
                        'samples': len(rows), 'errors': sum('error' in r for r in rows),
                        'p50_seconds': float(np.percentile([r['wall_seconds'] for r in rows], 50)),
                        'p95_seconds': float(np.percentile([r['wall_seconds'] for r in rows], 95)),
                        'rtf': sum(r['wall_seconds'] for r in rows) / sum(r['duration'] for r in rows)}
    return {'normalizer': 'whisper-normalizer==1.0.1 EnglishTextNormalizer',
            'scope': report['scope'], 'results': models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.input.read_text()))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
