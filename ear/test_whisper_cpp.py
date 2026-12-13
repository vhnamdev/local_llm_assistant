from array import array
import math
from pathlib import Path
import tempfile
import struct
import threading
import time
import unittest
import wave
from unittest.mock import patch

from .whisper_cpp import WhisperCppEar,validate_wav


def wav_fixture(path,*,rate=16000,silent=False):
    values=array('h',[0 if silent else round(2000*math.sin(2*math.pi*440*i/rate)) for i in range(rate//5)])
    with wave.open(str(path),'wb') as wav:
        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(rate);wav.writeframes(values.tobytes())


class EarTests(unittest.TestCase):
    def test_format_and_silence_rejected_before_asr(self):
        with tempfile.TemporaryDirectory() as directory:
            wav=Path(directory)/'input.wav'
            wav_fixture(wav);self.assertAlmostEqual(validate_wav(wav),.2)
            for rate,silent in ((24000,False),(16000,True)):
                wav_fixture(wav,rate=rate,silent=silent)
                with self.assertRaises(ValueError):validate_wav(wav)

    def test_missing_backend_does_not_return_invented_transcription(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);wav=root/'input.wav';wav_fixture(wav)
            with self.assertRaisesRegex(ValueError,'Build whisper-cli'):
                WhisperCppEar(binary=root/'missing',model=root/'missing_model').transcribe(wav)

    def test_json_backend_contract_joins_segments(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);wav=root/'input.wav';wav_fixture(wav)
            model=root/'model';model.write_bytes(b'fixture')
            binary=root/'cli'
            binary.write_text('#!/usr/bin/env python3\nimport sys,json,pathlib\nout=sys.argv[sys.argv.index("-of")+1]\npathlib.Path(out+".json").write_text(json.dumps({"transcription":[{"text":"Turn left"},{"text":"90 degrees."}]}))\n')
            binary.chmod(0o700)
            result=WhisperCppEar(binary=binary,model=model).transcribe(wav)
            self.assertEqual(result['text'],'Turn left 90 degrees.')

    def test_timeout_and_cancellation_stop_native_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);wav=root/'input.wav';wav_fixture(wav)
            model=root/'model';model.write_bytes(b'fixture')
            binary=root/'cli';binary.write_text('#!/bin/sh\nexec sleep 5\n');binary.chmod(0o700)
            with self.assertRaisesRegex(ValueError,'timed out'):
                WhisperCppEar(binary=binary,model=model,timeout=.02).transcribe(wav)
            ear=WhisperCppEar(binary=binary,model=model);errors=[]
            def run():
                try:ear.transcribe(wav)
                except ValueError as error:errors.append(str(error))
            thread=threading.Thread(target=run);thread.start()
            for _ in range(100):
                if ear.process is not None:break
                time.sleep(.005)
            self.assertIsNotNone(ear.process);ear.cancel();thread.join(1)
            self.assertFalse(thread.is_alive());self.assertTrue(any('cancelled' in message for message in errors))

    def test_large_or_unknown_model_keeps_full_context_even_when_renamed(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);wav=root/'input.wav';wav_fixture(wav)
            binary=root/'cli';binary.touch();model=root/'renamed-model'
            def run(command,*args):
                output=command[command.index('-of')+1]
                context=command[command.index('-ac')+1]
                Path(output+'.json').write_text(json.dumps({'transcription':[{'text':context}]}))
            for width,expected in ((384,'110'),(512,'110'),(768,'110'),(1024,'1500'),(1280,'1500')):
                model.write_bytes(struct.pack('<4i',0x67676d6c,51864,1500,width))
                ear=WhisperCppEar(binary=binary,model=model)
                with patch.object(ear,'_run',side_effect=run):
                    self.assertEqual(ear.transcribe(wav)['text'],expected)
            model.write_bytes(b'unknown')
            with patch.object(ear,'_run',side_effect=run):
                self.assertEqual(ear.transcribe(wav)['text'],'1500')


if __name__=='__main__':unittest.main()
