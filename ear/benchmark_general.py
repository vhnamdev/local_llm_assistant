"""Frozen PCM-WAV manifest comparison: deployed Whisper small versus Moonshine streaming."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time

from .moonshine import MoonshineEar
from .whisper_cpp import WhisperCppEar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--moonshine-model', type=Path, required=True)
    parser.add_argument('--model-arch', choices=('small', 'medium'), default='small')
    parser.add_argument('--whisper-model', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--reuse-whisper', type=Path, help='Reuse a completed identical frozen baseline; record its hash')
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a fresh report')
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines()]
    if not rows or len({r['id'] for r in rows}) != len(rows):
        parser.error('Manifest must contain unique samples')
    report = {'host': platform.node(), 'architecture': platform.machine(),
              'scope': 'LibriSpeech clean read speech; not proof of general conversational/noisy accuracy.',
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'audio_sha256': {r['audio']: hashlib.sha256((args.manifest.parent / r['audio']).read_bytes()).hexdigest() for r in rows},
              'moonshine_artifacts': {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.moonshine_model.iterdir() if p.is_file()},
              'whisper_sha256': hashlib.sha256(args.whisper_model.read_bytes()).hexdigest(),
              'whisper_threads': 2, 'moonshine_threads': os.environ.get('MOONSHINE_ORT_NUM_THREADS', 'SDK native default'), 'results': []}
    if args.reuse_whisper:
        baseline = json.loads(args.reuse_whisper.read_text())
        for key in ('host', 'architecture', 'manifest_sha256', 'audio_sha256', 'whisper_sha256', 'whisper_threads'):
            if baseline[key] != report[key]:
                parser.error(f'Baseline differs: {key}')
        if not baseline.get('complete'):
            parser.error('Cannot reuse an incomplete baseline')
        report['results'] = [r for r in baseline['results'] if r['model'] == 'whisper_small']
        if [r['id'] for r in report['results']] != [r['id'] for r in rows]:
            parser.error('Baseline rows differ')
        report['reused_baseline_sha256'] = hashlib.sha256(args.reuse_whisper.read_bytes()).hexdigest()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as f:
        json.dump(report, f, indent=2)

    def save():
        temporary = args.report.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2)); temporary.replace(args.report)

    for name in ('whisper_small', f'moonshine_{args.model_arch}_streaming'):
        if args.reuse_whisper and name == 'whisper_small':
            continue
        started = time.perf_counter()
        ear = (WhisperCppEar(model=args.whisper_model, threads=2, timeout=120) if name == 'whisper_small'
               else MoonshineEar(args.moonshine_model, args.model_arch))
        load_seconds = time.perf_counter() - started
        try:
            ear.transcribe(args.manifest.parent / rows[0]['audio'])
            for row in rows:
                started = time.perf_counter()
                try:
                    result = ear.transcribe(args.manifest.parent / row['audio'])
                except (ValueError, RuntimeError) as error:
                    result = {'text': '', 'error': str(error)}
                result.update(id=row['id'], reference=row['text'], model=name,
                              wall_seconds=time.perf_counter() - started,
                              duration=row['duration'], load_seconds=load_seconds)
                report['results'].append(result); save()
                print(json.dumps(result), flush=True)
        finally:
            if name == 'whisper_small':
                ear.cancel()
            else:
                ear.close()
    report['complete'] = True
    report['peak_self_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save()


if __name__ == '__main__':
    main()
