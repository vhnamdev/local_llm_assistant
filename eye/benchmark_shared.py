"""Read-only Pi fixture benchmark: detector quality/latency and concurrent Whisper load."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import queue
import resource
import time

import cv2
import numpy as np
import torch

from eye.detector import YoloDetector


from eye.quantize import image_and_labels
from eye.benchmark_quantization import matched_gt


def detector_for(weights, threads, legacy_spin=False):
    torch.set_num_threads(threads); cv2.setNumThreads(1)
    detector = YoloDetector(weights, threads=threads)
    if legacy_spin:
        import onnxruntime as ort
        options = ort.SessionOptions(); options.intra_op_num_threads = threads; options.inter_op_num_threads = 1
        detector.session = ort.InferenceSession(str(weights), sess_options=options, providers=['CPUExecutionProvider'])
    return detector


def worker(weights, threads, legacy_spin, data, names, ready, stop, result):
    try:
        detector = detector_for(weights, threads, legacy_spin)
        frames = [image_and_labels(data, name)[0] for name in names]
        detector.detect(frames[0], 640)
        ready.set(); times = []; index = 0; started = time.perf_counter()
        while not stop.is_set():
            before = time.perf_counter(); detector.detect(frames[index % len(frames)], 640)
            times.append(time.perf_counter() - before); index += 1
        result.put({'calls': len(times), 'elapsed': time.perf_counter() - started,
                    'p95_ms': float(np.percentile(times, 95) * 1000) if times else None,
                    'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    except Exception as error:
        result.put({'error': str(error)}); ready.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--yolo', type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=64)
    parser.add_argument('--audio-manifest', type=Path)
    parser.add_argument('--whisper-model', type=Path)
    parser.add_argument('--moonshine-model', type=Path)
    parser.add_argument('--moonshine-arch', choices=('small', 'medium'), default='small')
    parser.add_argument('--audio-only', action='store_true', help='Measure shared audio load after a separate vision benchmark')
    args = parser.parse_args()
    if args.report.exists() or args.limit < 1:
        parser.error('Choose a fresh report and a positive limit')
    if args.audio_only and not args.audio_manifest:
        parser.error('--audio-only requires --audio-manifest')
    if args.whisper_model and args.moonshine_model:
        parser.error('Choose one audio backend per report')
    plan = json.loads(args.plan.read_text()); names = plan['evaluation'][:args.limit]
    if not names or set(names) & set(plan['calibration']):
        raise ValueError('Missing/overlapping development images')
    for name in names:
        for rel in (f'images/train2017/{name}', f'labels/train2017/{Path(name).with_suffix(".txt")}'):
            path = args.data / rel
            if (hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None) != plan['files'][rel]:
                raise ValueError(f'Changed data: {rel}')
    report = {'scope': 'COCO training-image smoke plus LibriSpeech fixtures; not independent robot accuracy.',
              'host': platform.node(), 'architecture': platform.machine(),
              'hardware': Path('/proc/device-tree/model').read_text().strip('\x00') if Path('/proc/device-tree/model').exists() else platform.processor(),
              'plan_sha256': hashlib.sha256(args.plan.read_bytes()).hexdigest(),
              'vision': [], 'shared': []}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as f:
        json.dump(report, f, indent=2)

    def save():
        temporary = args.report.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2)); temporary.replace(args.report)

    weights = {'yolo_int8': args.yolo}
    if args.candidate:
        weights.update(ssdlite_fp32=args.candidate / 'ssdlite_fp32.onnx', ssdlite_int8=args.candidate / 'ssdlite_int8.onnx')
    if args.audio_only:
        weights = {}
    for label, path in weights.items():
        for threads in (1, 2, 4):
            detector = detector_for(path, threads)
            detector.detect(image_and_labels(args.data, names[0])[0], 640)
            rows = []
            for name in names:
                frame, gt = image_and_labels(args.data, name)
                before = time.perf_counter(); pred = detector.detect(frame, 640)
                rows.append({'image': name, 'ms': 1000 * (time.perf_counter() - before),
                             'gt': len(gt), 'tp': len(matched_gt(pred, gt)), 'pred': len(pred)})
            total = lambda key: sum(r[key] for r in rows)
            item = {'model': label, 'threads': threads, 'bytes': path.stat().st_size,
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'p50_ms': float(np.percentile([r['ms'] for r in rows], 50)),
                    'p95_ms': float(np.percentile([r['ms'] for r in rows], 95)),
                    'recall': total('tp') / max(total('gt'), 1),
                    'precision': total('tp') / max(total('pred'), 1), 'rows': rows}
            report['vision'].append(item)
            save()
            print(json.dumps({k: v for k, v in item.items() if k != 'rows'}), flush=True)
            del detector
    if args.audio_manifest:
        if not (args.whisper_model or args.moonshine_model):
            parser.error('--audio-manifest requires an audio model')
        from ear.whisper_cpp import WhisperCppEar
        if args.moonshine_model:
            from ear.moonshine import MoonshineEar
        audio = [json.loads(s) for s in args.audio_manifest.read_text().splitlines()]
        report['audio_manifest_sha256'] = hashlib.sha256(args.audio_manifest.read_bytes()).hexdigest()
        conditions = ((0, None, False), (1, None, False)) if args.moonshine_model else ((0, 4, False), (4, 4, True), (2, 2, False), (1, 2, False))
        for vision_threads, ear_threads, legacy in conditions:
            context = mp.get_context('spawn'); ready = context.Event(); stop = context.Event(); result = context.Queue()
            process = None; vision = None; ear = None
            try:
                if vision_threads:
                    process = context.Process(target=worker, args=(args.yolo, vision_threads, legacy, args.data, names[:4], ready, stop, result))
                    process.start()
                    if not ready.wait(60) or not process.is_alive():
                        raise RuntimeError('Vision worker could not start')
                ear = (MoonshineEar(args.moonshine_model, args.moonshine_arch) if args.moonshine_model else
                       WhisperCppEar(model=args.whisper_model, threads=ear_threads, timeout=120))
                rows = []
                for row in audio:
                    started = time.perf_counter(); asr = ear.transcribe(args.audio_manifest.parent / row['audio'])
                    rows.append({'id': row['id'], 'reference': row['text'], **asr,
                                 'wall_seconds': time.perf_counter() - started})
                if process:
                    stop.set(); vision = result.get(timeout=30)
                    if 'error' in vision:
                        raise RuntimeError(vision['error'])
                item = {'vision_threads': vision_threads, 'ear_threads': ear_threads,
                        'legacy_spin': legacy, 'model': f'moonshine_{args.moonshine_arch}_streaming' if args.moonshine_model else args.whisper_model.name, 'audio': rows, 'vision': vision,
                        'p95_seconds': float(np.percentile([r['wall_seconds'] for r in rows], 95)),
                        'rtf': sum(r['wall_seconds'] for r in rows) / sum(r['audio_seconds'] for r in rows)}
                report['shared'].append(item); save(); print(json.dumps(item), flush=True)
            finally:
                if ear is not None:
                    if args.moonshine_model:ear.close()
                    else:ear.cancel()
                stop.set()
                if process:
                    process.join(timeout=5)
                    if process.is_alive():
                        process.terminate(); process.join(timeout=5)
                result.close()
    report['complete'] = True; save()


if __name__ == '__main__':
    main()
