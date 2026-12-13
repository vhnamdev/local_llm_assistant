"""Experimental native streaming English ASR; local files only, no motion dispatch."""
import argparse
import json
import math
from pathlib import Path
import threading
import time
import wave

import numpy as np


MODEL_FILES = {
    'encoder': 'encoder-epoch-99-avg-1.int8.onnx',
    'decoder': 'decoder-epoch-99-avg-1.onnx',
    'joiner': 'joiner-epoch-99-avg-1.int8.onnx',
    'tokens': 'tokens.txt',
}


class ZipformerEar:
    def __init__(self, model_path, threads=1):
        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError('Threads must be 1..8')
        paths = {key: str(Path(model_path) / name) for key, name in MODEL_FILES.items()}
        if not all(Path(p).is_file() for p in paths.values()):
            raise ValueError('Expected the local streaming Zipformer en-2023-06-21 model files')
        from sherpa_onnx import OnlineRecognizer
        try:
            self.model = OnlineRecognizer.from_transducer(
                **paths, num_threads=threads, sample_rate=16000,
                decoding_method='modified_beam_search', max_active_paths=4,
                model_type='zipformer', enable_endpoint_detection=False,
                provider='cpu')
        except RuntimeError as error:
            raise ValueError(f'Zipformer backend unavailable: {error}') from error
        self.busy = threading.Lock()
        self.cancelled = threading.Event()
        self.prepared = False

    def prepare(self):
        """Warm native inference before readiness; discard the silent stream entirely."""
        if not self.busy.acquire(blocking=False):
            raise ValueError('Ear already processing a command')
        try:
            if self.model is None:raise ValueError('Ear is closed')
            if self.prepared:return
            stream=self.model.create_stream()
            stream.accept_waveform(16000,np.zeros(32000,dtype=np.float32))
            stream.input_finished()
            while self.model.is_ready(stream):self.model.decode_stream(stream)
            self.prepared=True
        finally:self.busy.release()

    def cancel(self):
        # shortcut: cancel between native calls; use a subprocess when hard interruption is required.
        self.cancelled.set()

    def close(self):
        if not self.busy.acquire(blocking=False):
            raise ValueError('Cancel and finish the active Ear request before closing')
        try:
            self.model = None
        finally:
            self.busy.release()

    def transcribe(self, path):
        if not self.busy.acquire(blocking=False):
            raise ValueError('Ear already processing a command')
        self.cancelled.clear()
        started = time.perf_counter()
        try:
            if self.model is None:
                raise ValueError('Ear is closed')
            with wave.open(str(path), 'rb') as wav:
                if (wav.getcomptype(), wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != ('NONE', 1, 2, 16000):
                    raise ValueError('Ear expects PCM16 mono 16000Hz WAV')
                frames = wav.getnframes()
                if frames == 0:
                    raise ValueError('Empty audio')
                stream = self.model.create_stream()

                def decode_ready():
                    while self.model.is_ready(stream):
                        if self.cancelled.is_set():
                            raise ValueError('Ear request cancelled')
                        self.model.decode_stream(stream)

                received = 0
                energy = 0.
                while True:
                    if self.cancelled.is_set():
                        raise ValueError('Ear request cancelled')
                    pcm = wav.readframes(1600)
                    if not pcm:
                        break
                    if len(pcm) % 2:
                        raise ValueError('Truncated input WAV')
                    received += len(pcm)
                    samples = np.frombuffer(pcm, '<i2').astype(np.float32) / 32768
                    energy += float(np.dot(samples, samples))
                    stream.accept_waveform(16000, samples)
                    decode_ready()
                if received != frames * 2:
                    raise ValueError('Truncated input WAV')
                if math.sqrt(energy / frames) < .0005:
                    raise ValueError('Input audio is silent or below the basic energy floor')
                # More tail context preserves final subwords that the shorter flush clipped.
                stream.accept_waveform(16000, np.zeros(16000, dtype=np.float32))
                stream.input_finished()
                decode_ready()
                if self.cancelled.is_set():
                    raise ValueError('Ear request cancelled')
                text = self.model.get_result(stream).strip()
            if not text:
                raise ValueError('No speech recognized')
            elapsed = time.perf_counter() - started
            return {'text': text, 'backend': 'zipformer_streaming_int8', 'language': 'en',
                    'audio_seconds': frames / 16000, 'processing_seconds': elapsed,
                    'rtf': elapsed / (frames / 16000), 'streaming': True,
                    'tail_padding_seconds': 1., 'synthetic': False}
        except (RuntimeError, wave.Error, EOFError) as error:
            raise ValueError(f'Zipformer backend failed: {error}') from error
        finally:
            self.busy.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=range(1, 9), default=1)
    parser.add_argument('--wav', type=Path, required=True)
    args = parser.parse_args()
    ear = ZipformerEar(args.model_path, threads=args.threads)
    try:
        print(json.dumps(ear.transcribe(args.wav), indent=2))
    finally:
        ear.close()


if __name__ == '__main__':
    main()
