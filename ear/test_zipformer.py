from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import wave

from ear.zipformer import MODEL_FILES, ZipformerEar


class Stream:
    def __init__(self, callback):
        self.samples = 0
        self.pending = 0
        self.finished = False
        self.callback = callback

    def accept_waveform(self, rate, samples):
        assert rate == 16000
        self.samples += len(samples)
        self.pending += 1
        if self.callback:
            self.callback()

    def input_finished(self):
        self.finished = True


class Model:
    @classmethod
    def from_transducer(cls, **kwargs):
        model = cls()
        model.options = kwargs
        model.callback = None
        model.text = 'move forward fifty centimeters'
        return model

    def create_stream(self):
        self.stream = Stream(self.callback)
        return self.stream

    def is_ready(self, stream):
        return stream.pending > 0

    def decode_stream(self, stream):
        stream.pending -= 1

    def get_result(self, stream):
        assert stream.finished and stream.pending == 0
        return self.text


class ZipformerTests(unittest.TestCase):
    def test_prepare_is_once_and_does_not_reuse_silent_stream_for_speech(self):
        ear=ZipformerEar(self.root)
        ear.prepare();silent=ear.model.stream
        self.assertTrue(silent.finished);self.assertEqual(silent.pending,0)
        ear.prepare();self.assertIs(ear.model.stream,silent)
        self.assertEqual(ear.transcribe(self.wav())['text'],'move forward fifty centimeters')
        self.assertIsNot(ear.model.stream,silent);ear.close()
        with self.assertRaisesRegex(ValueError,'closed'):ear.prepare()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in MODEL_FILES.values():
            (self.root / name).write_bytes(b'fixture')
        sdk = types.SimpleNamespace(OnlineRecognizer=Model)
        self.patch = patch.dict('sys.modules', {'sherpa_onnx': sdk})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def wav(self, *, channels=1, rate=16000, silent=False):
        path = self.root / 'speech.wav'
        with wave.open(str(path), 'wb') as wav:
            wav.setnchannels(channels)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes((b'\x00\x00' if silent else b'\xe8\x03') * 16 * rate * channels)
        return path

    def test_long_input_consumed_once_and_final_tail_drained(self):
        ear = ZipformerEar(self.root, threads=1)
        result = ear.transcribe(self.wav())
        self.assertEqual(result['audio_seconds'], 16)
        self.assertEqual(ear.model.stream.samples, 16 * 16000 + 16000)
        self.assertEqual(result['tail_padding_seconds'], 1.)
        self.assertEqual(result['text'], 'move forward fifty centimeters')
        self.assertFalse(ear.model.options['enable_endpoint_detection'])
        self.assertEqual(ear.model.options['num_threads'], 1)
        self.assertEqual(ear.model.options['decoding_method'], 'modified_beam_search')
        self.assertEqual(ear.model.options['max_active_paths'], 4)
        self.assertEqual(ear.model.options['model_type'], 'zipformer')
        self.assertTrue(ear.model.stream.finished)
        ear.close()
        with self.assertRaisesRegex(ValueError, 'closed'):
            ear.transcribe(self.wav())

    def test_bad_format_truncation_and_silence_refuse_text(self):
        ear = ZipformerEar(self.root)
        for kwargs in ({'channels': 2}, {'rate': 8000}, {'silent': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ear.transcribe(self.wav(**kwargs))
        path = self.wav()
        path.write_bytes(path.read_bytes()[:-10])
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            ear.transcribe(path)
        self.assertFalse(ear.busy.locked())
        ear.model.text = ''
        with self.assertRaisesRegex(ValueError, 'No speech'):
            ear.transcribe(self.wav())
        ear.close()

    def test_cancel_and_native_failure_release_request(self):
        ear = ZipformerEar(self.root)
        ear.model.callback = ear.cancel
        with self.assertRaisesRegex(ValueError, 'cancelled'):
            ear.transcribe(self.wav())
        self.assertFalse(ear.busy.locked())
        ear.model.callback = None
        decode = ear.model.decode_stream
        def fail(stream):
            raise RuntimeError('native failure')
        ear.model.decode_stream = fail
        with self.assertRaisesRegex(ValueError, 'native failure'):
            ear.transcribe(self.wav())
        self.assertFalse(ear.busy.locked())
        ear.model.decode_stream = decode
        self.assertTrue(ear.transcribe(self.wav())['text'])
        ear.busy.acquire()
        try:
            with self.assertRaises(ValueError):
                ear.close()
        finally:
            ear.busy.release()
        ear.close()

    def test_model_files_and_thread_budget_are_required(self):
        for threads in (0, 9, True):
            with self.assertRaises(ValueError):
                ZipformerEar(self.root, threads=threads)
        (self.root / MODEL_FILES['encoder']).unlink()
        with self.assertRaisesRegex(ValueError, 'model files'):
            ZipformerEar(self.root)


if __name__ == '__main__':
    unittest.main()
