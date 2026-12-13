"""Experimental local English streaming ASR for files of arbitrary duration; no motion dispatch."""
import argparse
import json
import os
from pathlib import Path
import threading
import time
import wave

import numpy as np


class MoonshineEar:
    def __init__(self, model_path, model_arch='small', threads=None):
        if threads is not None:
            if type(threads) is not int or not 1 <= threads <= 8:
                raise ValueError('Threads must be 1..8')
            os.environ['MOONSHINE_ORT_NUM_THREADS'] = str(threads)
        from moonshine_voice import ModelArch, Transcriber, MoonshineError
        if model_arch not in ('small', 'medium'):
            raise ValueError('Expected small or medium streaming architecture')
        architecture = ModelArch.SMALL_STREAMING if model_arch == 'small' else ModelArch.MEDIUM_STREAMING
        self.name = f'moonshine_{model_arch}_streaming'
        try:
            self.model = Transcriber(Path(model_path), architecture, options={'return_audio_data': 'false'})
        except MoonshineError as error:
            raise ValueError(f'Moonshine backend unavailable: {error}') from error
        self.busy = threading.Lock()
        self.cancelled = threading.Event()

    def cancel(self):
        # shortcut: cancellation waits for a native call; use a subprocess for hard ASR deadlines.
        self.cancelled.set()

    def close(self):
        if not self.busy.acquire(blocking=False):
            raise ValueError('Cancel and finish the active Ear request before closing')
        try:
            self.model.close()
        finally:
            self.busy.release()

    def transcribe(self, path):
        from moonshine_voice import MoonshineError
        from moonshine_voice.transcriber import LineCompleted, Error
        if not self.busy.acquire(blocking=False):
            raise ValueError('Ear already processing a command')
        self.cancelled.clear(); stream = None; lines = {}; errors = []
        started = time.perf_counter()

        def receive(event):
            if isinstance(event, LineCompleted):
                lines[event.line.line_id] = event.line.text.strip()
            elif isinstance(event, Error):
                errors.append(str(event))

        try:
            with wave.open(str(path), 'rb') as wav:
                if (wav.getcomptype(), wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != ('NONE', 1, 2, 16000):
                    raise ValueError('Ear expects PCM16 mono 16000Hz WAV')
                frames = wav.getnframes()
                if frames == 0:
                    raise ValueError('Empty audio')
                # Only completed segments leave this API; avoid frequent unused partial decodes.
                stream = self.model.create_stream(update_interval=2.)
                stream.add_listener(receive); stream.start(); received = 0
                while True:
                    if self.cancelled.is_set():
                        raise ValueError('Ear request cancelled')
                    pcm = wav.readframes(1600)
                    if not pcm:
                        break
                    received += len(pcm)
                    stream.add_audio((np.frombuffer(pcm, '<i2').astype(np.float32) / 32768).tolist(), 16000)
                    if errors:
                        raise ValueError(f'Moonshine stream failed: {errors[-1]}')
                if received != frames * 2:
                    raise ValueError('Truncated input WAV')
                stream.set_transcribe_flags(self.model.MOONSHINE_FLAG_FORCE_UPDATE)
                transcript = stream.stop()
                if errors or transcript is None:
                    raise ValueError(f'Moonshine finalization failed: {errors}')
                for line in transcript.lines:
                    if line.is_complete:
                        lines[line.line_id] = line.text.strip()
            if self.cancelled.is_set():
                raise ValueError('Ear request cancelled')
            text = ' '.join(text for text in lines.values() if text)
            if not text:
                raise ValueError('No speech recognized')
            elapsed = time.perf_counter() - started
            return {'text': text, 'backend': self.name, 'language': 'en',
                    'audio_seconds': frames / 16000, 'processing_seconds': elapsed,
                    'rtf': elapsed / (frames / 16000), 'completed_segments': len(lines),
                    'partial_decoding': True, 'update_interval_seconds': 2., 'synthetic': False}
        except (MoonshineError, wave.Error, EOFError) as error:
            raise ValueError(f'Moonshine backend failed: {error}') from error
        finally:
            try:
                if stream is not None:
                    stream.close()
            except MoonshineError as error:
                raise ValueError(f'Moonshine cleanup failed: {error}') from error
            finally:
                self.busy.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--model-arch', choices=('small', 'medium'), default='small')
    parser.add_argument('--threads', type=int, choices=range(1, 9), default=2)
    parser.add_argument('--wav', type=Path, required=True)
    args = parser.parse_args()
    ear = MoonshineEar(args.model_path, args.model_arch, threads=args.threads)
    try:
        print(json.dumps(ear.transcribe(args.wav), indent=2))
    finally:
        ear.close()


if __name__ == '__main__':
    main()
