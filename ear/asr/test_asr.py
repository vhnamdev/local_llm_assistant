import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .acoustic_model import NimoASR
from .audio_frontend import LogMelFrontend, StreamingLogMel, save_audio
from .config import load_config
from .inference import CtcEar
from .dataset import SpeechDataset, collate
from .train import ctc_loss
from .text_codec import VOCAB, encode, decode, greedy_decode, ctc_required_frames, StreamingCTCDecoder


class AsrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = copy.deepcopy(load_config())
        cls.config['model'].update(cnn_channels=8, hidden_size=12, num_layers=1)

    def test_arbitrary_chunks_match_offline_including_single_and_empty_frames(self):
        model = NimoASR(self.config).eval()
        x = torch.randn(2, 29, 80)
        with torch.inference_mode():
            expected = model(x)
            for sizes in ([9, 10, 9, 1], [0, 1, 0, 1, 27], [1] * 29):
                history, hidden = model.initial_state(x); outputs = []; start = 0
                for size in sizes:
                    y, history, hidden = model.step(x[:, start:start + size], history, hidden)
                    outputs.append(y); start += size
                torch.testing.assert_close(torch.cat(outputs, 1), expected)
            self.assertEqual(expected.shape[1], 15)

    def test_frontend_chunk_boundaries_match_whole_audio(self):
        frontend = LogMelFrontend(self.config)
        for n in (1, 399, 400, 401, 16160):
            x = np.random.default_rng(42).normal(0, .1, n).astype(np.float32)
            for size in (320, 1600, 1733):
                stream = StreamingLogMel(frontend)
                parts = [stream.push(x[i:i + size]) for i in range(0, n, size)]
                parts.append(stream.finish())
                np.testing.assert_allclose(np.concatenate(parts), frontend.extract(x), atol=1e-5)
        with self.assertRaises(ValueError):
            frontend.extract(np.array([np.nan]))

    def test_mel_filter_matches_original_librosa_definition(self):
        import librosa
        frontend = LogMelFrontend(self.config)
        expected = librosa.filters.mel(sr=16000,n_fft=400,n_mels=80,fmin=0,fmax=8000,
                                       htk=True,norm='slaney',dtype=np.float32)
        np.testing.assert_allclose(frontend.mel_filter,expected,rtol=1e-6,atol=1e-8)

    def test_ctc_repeat_and_blank_across_chunks(self):
        token = encode('l')[0]
        decoder = StreamingCTCDecoder(); decoder.push_ids([token])
        self.assertEqual(decoder.push_ids([token, 0, token]), 'll')
        self.assertEqual(ctc_required_frames(encode('hello')), 6)
        self.assertEqual(decode(encode('Turn left!')), 'turn left')
        with self.assertRaises(ValueError):
            encode('forward 100 cm')

    def test_checkpoint_streaming_file_inference_and_int8(self):
        model = NimoASR(self.config)
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'model.pt'; wav = Path(temp) / 'audio.wav'
            torch.save({'config': self.config, 'model': model.state_dict(), 'vocab': VOCAB}, checkpoint)
            save_audio(wav, np.random.default_rng(1).normal(0, .1, 16160).astype(np.float32))
            for quantized in (False, True):
                ear = CtcEar(checkpoint, quantize=quantized)
                result = ear.transcribe(wav)
                self.assertGreater(result['rtf'], 0)
                if not quantized:
                    features = ear.frontend.from_file(wav)
                    with torch.inference_mode():
                        expected = greedy_decode(model.eval()(torch.from_numpy(features)[None])[0].argmax(-1))
                    self.assertEqual(result['text'], expected)
                self.assertEqual(ear.decoder.text, '')

    def test_manifest_batch_trains_with_padding_and_rejects_impossible_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); manifest = root / 'train.jsonl'; rows = []
            for i, samples in enumerate((8000, 16000)):
                path = root / f'{i}.wav'
                save_audio(path, np.random.default_rng(i).normal(0, .1, samples).astype(np.float32))
                rows.append({'id': str(i), 'speaker_id': str(i), 'audio': str(path), 'duration': samples / 16000, 'text': 'hello'})
            manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            dataset = SpeechDataset(manifest, self.config)
            batch = collate([dataset[0], dataset[1]])
            model = NimoASR(self.config)
            loss = ctc_loss(model, batch, 'cpu'); loss.backward()
            self.assertTrue(torch.isfinite(model.conv.weight.grad).all())
            self.assertEqual(len(SpeechDataset(manifest, self.config, max_duration=.75)), 1)
            rows[0]['text'] = 'l' * 100
            manifest.write_text(json.dumps(rows[0]) + '\n')
            with self.assertRaisesRegex(ValueError, 'CTC alignment'):
                SpeechDataset(manifest, self.config)[0]


if __name__ == '__main__':
    unittest.main()
