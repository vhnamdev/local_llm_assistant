import tempfile
import os
from pathlib import Path
import types
import unittest
from unittest.mock import patch
import wave

from .moonshine import MoonshineEar


class Completed:
    def __init__(self, text):
        self.line = types.SimpleNamespace(line_id=1, text=text, is_complete=True)


class Error:
    pass


class Stream:
    def __init__(self):
        self.samples = 0; self.closed = False; self.cancel = None

    def add_listener(self, callback):
        self.callback = callback

    def start(self):
        pass

    def add_audio(self, samples, rate):
        self.samples += len(samples)
        if self.cancel:
            self.cancel()

    def stop(self):
        self.callback(Completed('hello'))
        return types.SimpleNamespace(lines=[Completed('hello').line])

    def set_transcribe_flags(self, flags):
        self.flags = flags

    def close(self):
        self.closed = True


class Model:
    MOONSHINE_FLAG_FORCE_UPDATE = 1
    def __init__(self, *args, **kwargs):
        self.stream = Stream()

    def create_stream(self, **kwargs):
        self.stream_options = kwargs
        return self.stream

    def close(self):
        pass


class MoonshineTests(unittest.TestCase):
    def setUp(self):
        sdk = types.SimpleNamespace(Transcriber=Model, MoonshineError=RuntimeError,
                                    ModelArch=types.SimpleNamespace(SMALL_STREAMING=4,MEDIUM_STREAMING=5))
        events = types.SimpleNamespace(LineCompleted=Completed, Error=Error)
        self.patch = patch.dict('sys.modules', {'moonshine_voice': sdk, 'moonshine_voice.transcriber': events})
        self.patch.start(); self.addCleanup(self.patch.stop)

    def wav(self, root, channels=1):
        path = Path(root) / 'speech.wav'
        with wave.open(str(path), 'wb') as wav:
            wav.setnchannels(channels); wav.setsampwidth(2); wav.setframerate(16000)
            wav.writeframes(b'\x00\x00' * 16000 * 16 * channels)
        return path

    def test_long_audio_consumed_and_final_segment_not_duplicated(self):
        ear = MoonshineEar('fixture')
        with tempfile.TemporaryDirectory() as temp:
            result = ear.transcribe(self.wav(temp))
        self.assertEqual(result['audio_seconds'], 16)
        self.assertEqual(ear.model.stream.samples, 16 * 16000)
        self.assertEqual(result['text'], 'hello')
        self.assertEqual(result['completed_segments'], 1)
        self.assertEqual(ear.model.stream_options['update_interval'], 2.)
        self.assertEqual(ear.model.stream.flags, Model.MOONSHINE_FLAG_FORCE_UPDATE)
        self.assertTrue(ear.model.stream.closed)
        ear.close()

    def test_repeated_words_in_distinct_segments_are_preserved(self):
        ear = MoonshineEar('fixture')
        def stop():
            first, second = Completed('very very good'), Completed('very very good')
            second.line.line_id = 2
            for event in (first, second, first):
                ear.model.stream.callback(event)
            return types.SimpleNamespace(lines=[first.line, second.line])
        ear.model.stream.stop = stop
        with tempfile.TemporaryDirectory() as temp:
            result = ear.transcribe(self.wav(temp))
        self.assertEqual(result['text'], 'very very good very very good')
        self.assertEqual(result['completed_segments'], 2)
        ear.close()

    def test_invalid_input_and_cancellation_never_return_a_transcript(self):
        ear = MoonshineEar('fixture')
        with tempfile.TemporaryDirectory() as temp:
            invalid = Path(temp) / 'invalid.wav'; invalid.write_bytes(b'invalid WAV')
            with self.assertRaises(ValueError):
                ear.transcribe(invalid)
            with self.assertRaises(ValueError):
                ear.transcribe(self.wav(temp, channels=2))
            ear.model.stream.cancel = ear.cancel
            with self.assertRaisesRegex(ValueError, 'cancelled'):
                ear.transcribe(self.wav(temp))
        self.assertTrue(ear.model.stream.closed)
        self.assertFalse(ear.busy.locked())
        ear.close()

    def test_native_failure_releases_request_and_reports_error(self):
        ear = MoonshineEar('fixture')
        def fail(**kwargs):
            raise RuntimeError('native failure')
        ear.model.create_stream = fail
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'backend failed'):
                ear.transcribe(self.wav(temp))
        self.assertFalse(ear.busy.locked())
        ear.close()

    def test_explicit_cpu_budget_and_invalid_values(self):
        with patch.dict(os.environ):
            ear = MoonshineEar('fixture', threads=2)
            self.assertEqual(os.environ['MOONSHINE_ORT_NUM_THREADS'], '2')
            ear.close()
        for value in (0, 9, True):
            with self.assertRaises(ValueError):
                MoonshineEar('fixture', threads=value)


if __name__ == '__main__':
    unittest.main()
