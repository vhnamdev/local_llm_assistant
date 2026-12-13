"""Frozen-manifest WER/CER and wall latency, without changing the selected model."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from jiwer import process_words, process_characters

from .config import resolve_path
from .inference import CtcEar
from .text_codec import normalize_text


def scores(references, hypotheses):
    words = process_words(references, hypotheses)
    chars = process_characters(references, hypotheses)
    return {'wer': words.wer, 'cer': chars.cer,
            'sentence_exact': sum(r == h for r, h in zip(references, hypotheses)) / len(references)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--int8', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Preserve existing report')
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines() if s.strip()]
    if args.limit is not None:
        if args.limit < 1:
            parser.error('Limit must be positive')
        rows = rows[:args.limit]
    if not rows:
        parser.error('Empty manifest')
    ear = CtcEar(args.checkpoint, threads=args.threads, quantize=args.int8)
    ear.transcribe(resolve_path(rows[0]['audio']))  # Exclude one startup warmup.
    results = []
    for row in rows:
        result = ear.transcribe(resolve_path(row['audio']))
        results.append({'id': row['id'], 'reference': normalize_text(row['text']), **result})
    report = {'host': platform.node(), 'architecture': platform.machine(),
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'threads': args.threads, 'quantized': args.int8, 'samples': len(results),
              **scores([r['reference'] for r in results], [r['text'] for r in results]),
              'p50_seconds': float(np.percentile([r['processing_seconds'] for r in results], 50)),
              'p95_seconds': float(np.percentile([r['processing_seconds'] for r in results], 95)),
              'rtf': sum(r['processing_seconds'] for r in results) / sum(r['audio_seconds'] for r in results),
              'results': results}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != 'results'}, indent=2))


if __name__ == '__main__':
    main()
