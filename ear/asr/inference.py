"""Streaming CTC file inference. No motion dispatch or partial-command execution."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .acoustic_model import NimoASR
from .audio_frontend import LogMelFrontend, StreamingLogMel, load_audio
from .text_codec import StreamingCTCDecoder, VOCAB


def load_checkpoint(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('vocab') != VOCAB:
        raise ValueError('Checkpoint vocabulary mismatch')
    config = checkpoint['config']
    if config['model']['vocab_size'] != len(VOCAB) or config['model']['blank_id'] != 0:
        raise ValueError('Invalid CTC vocabulary configuration')
    model = NimoASR(config).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval(), config


class CtcEar:
    def __init__(self, checkpoint, *, threads=1, quantize=False):
        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError('Threads must be 1..8')
        torch.set_num_threads(threads)
        self.model, self.config = load_checkpoint(checkpoint)
        if quantize:
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.GRU, torch.nn.Linear}, dtype=torch.qint8)
        self.frontend = LogMelFrontend(self.config)
        self.quantized = quantize
        self.reset()

    def reset(self):
        self.stream = StreamingLogMel(self.frontend)
        self.decoder = StreamingCTCDecoder()
        self.history, self.hidden = self.model.initial_state(torch.zeros(1, 0, self.frontend.n_mels))

    @torch.inference_mode()
    def _consume(self, features):
        if len(features):
            logits, self.history, self.hidden = self.model.step(
                torch.from_numpy(features)[None], self.history, self.hidden)
            if logits.shape[1]:
                self.decoder.push_ids(logits[0].argmax(-1).tolist())
        return self.decoder.text

    def push(self, samples):
        """Partial hypothesis for display only; callers must wait for utterance end."""
        return self._consume(self.stream.push(samples))

    def finish(self):
        text = self._consume(self.stream.finish())
        self.reset()
        return text

    def transcribe(self, path):
        self.reset()
        started = time.perf_counter()
        waveform, rate = load_audio(path, self.frontend.sample_rate)
        chunk = round(rate * self.config['streaming']['chunk_ms'] / 1000)
        if chunk < 1:
            raise ValueError('Chunk size must be positive')
        for start in range(0, len(waveform), chunk):
            self.push(waveform[start:start + chunk])
        text = self.finish()
        elapsed = time.perf_counter() - started
        return {'text': text, 'backend': 'nimo_ctc', 'quantized': self.quantized,
                'audio_seconds': len(waveform) / rate, 'processing_seconds': elapsed,
                'rtf': elapsed / (len(waveform) / rate)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--wav', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--int8', action='store_true')
    args = parser.parse_args()
    ear = CtcEar(args.checkpoint, threads=args.threads, quantize=args.int8)
    print(json.dumps(ear.transcribe(args.wav), indent=2))


if __name__ == '__main__':
    main()
