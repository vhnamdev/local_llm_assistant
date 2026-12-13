"""Thin host adapter for native whisper.cpp CPU inference and explicit push-to-talk capture."""
import json
from array import array
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import time
import wave

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_BINARY=ROOT/'ear/vendor/whisper.cpp/build/bin/whisper-cli'
DEFAULT_MODEL=ROOT/'ear/models/ggml-tiny.bin'
# English-only base: far fewer command mishearings than tiny; with a trimmed audio context it is also faster on Pi5.
ENGLISH_MODEL=ROOT/'ear/models/ggml-base.en.bin'


def validate_wav(path):
    try:
        with wave.open(str(path),'rb') as wav:
            seconds=wav.getnframes()/wav.getframerate()
            if (wav.getcomptype(),wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=('NONE',1,2,16000):
                raise ValueError('Ear expects PCM16 mono 16000Hz WAV')
            if not .1<=seconds<=15:raise ValueError('Ear accepts .1..15 seconds per command')
            pcm=wav.readframes(wav.getnframes())
            if len(pcm)!=wav.getnframes()*2:raise ValueError('Truncated input audio')
            values=array('h');values.frombytes(pcm)
            import sys
            if sys.byteorder!='little':values.byteswap()
            if math.sqrt(sum(v*v for v in values)/len(values))/32768<.0005:
                raise ValueError('Input audio is silent or below the basic energy floor')
            return seconds
    except (OSError,wave.Error,ZeroDivisionError) as error:raise ValueError(f'Invalid input WAV: {error}') from error


class WhisperCppEar:
    def __init__(self,*,binary=DEFAULT_BINARY,model=None,language='en',threads=4,timeout=45.):
        if language not in ('en','vi') or type(threads) is not int or not 1<=threads<=8 or not 0<timeout<=120:
            raise ValueError('Invalid Ear configuration')
        # An explicit model is always used; the default uses base.en for English when installed, multilingual tiny otherwise.
        self.english_model=ENGLISH_MODEL if model is None and ENGLISH_MODEL.is_file() else None
        self.binary=Path(binary);self.model=Path(DEFAULT_MODEL if model is None else model);self.language=language;self.threads=threads;self.timeout=timeout
        self.lock=threading.Lock();self.busy=threading.Lock();self.generation=0;self.process=None

    def cancel(self):
        with self.lock:
            self.generation+=1
            if self.process is not None and self.process.poll() is None:self.process.terminate()

    def _run(self,command,ticket,timeout):
        with self.lock:
            if ticket!=self.generation:raise ValueError('Ear request cancelled')
            try:self.process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            except OSError as error:raise ValueError(f'Ear backend unavailable: {error}') from error
            process=self.process
        try:
            output,error=process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            process.kill();process.communicate();raise ValueError('Ear backend timed out') from error
        finally:
            with self.lock:
                if self.process is process:self.process=None
        with self.lock:
            if ticket!=self.generation:raise ValueError('Ear request cancelled')
        if process.returncode:raise ValueError(f'Ear backend failed ({process.returncode}): {error[-300:]}')
        return output

    def _transcribe(self,path,ticket):
        path=Path(path).resolve();duration=validate_wav(path)
        model=self.english_model if self.language=='en' and self.english_model is not None else self.model
        if not self.binary.is_file() or not model.is_file():raise ValueError('Build whisper-cli and download the configured local model first')
        with model.open('rb') as weights:header=weights.read(16)
        metadata=struct.unpack('<4i',header) if len(header)==16 else ()
        # Medium repeats speech with trimmed context; only retain the tested compact-model optimization.
        compact=bool(metadata and metadata[0]==0x67676d6c and metadata[2]==1500 and metadata[3] in (384,512,768))
        audio_ctx=min(1500,int(duration*50)+100) if compact else 1500
        started=time.monotonic()
        with tempfile.TemporaryDirectory(prefix='nimo_ear_') as directory:
            out=Path(directory)/'transcript'
            self._run([str(self.binary),'-m',str(model),'-f',str(path),'-l',self.language,'-ac',str(audio_ctx),
                       '-t',str(self.threads),'-oj','-of',str(out),'-np','-ng'],ticket,self.timeout)
            try:
                result=json.loads(out.with_suffix('.json').read_text())
                text=' '.join(segment['text'].strip() for segment in result['transcription']).strip()
            except (OSError,ValueError,KeyError,TypeError,AttributeError) as error:raise ValueError(f'Invalid whisper.cpp result: {error}') from error
        if not text or all(c in '[]() .!?' for c in text) or text in ('[BLANK_AUDIO]','[ Silence ]'):
            raise ValueError('No speech recognized')
        return {'text':text,'backend':'whisper.cpp','model':model.name,'language':self.language,'audio_seconds':duration,
                'inference_seconds':time.monotonic()-started,'synthetic':False}

    def transcribe(self,path):
        if not self.busy.acquire(blocking=False):raise ValueError('Ear already processing a command')
        try:
            with self.lock:ticket=self.generation
            return self._transcribe(path,ticket)
        finally:self.busy.release()

    def listen(self,seconds=4,device='default'):
        if type(seconds) is not int or not 1<=seconds<=10:raise ValueError('Recording duration must be1..10 seconds')
        if not self.busy.acquire(blocking=False):raise ValueError('Ear already processing a command')
        try:
            with self.lock:ticket=self.generation
            with tempfile.TemporaryDirectory(prefix='nimo_ptt_') as directory:
                wav=Path(directory)/'command.wav'
                self._run(['arecord','-q','-D',device,'-t','wav','-f','S16_LE','-r','16000','-c','1','-d',str(seconds),str(wav)],ticket,seconds+3)
                return self._transcribe(wav,ticket)
        finally:self.busy.release()


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--wav',type=Path);source.add_argument('--listen',type=int,metavar='SECONDS')
    parser.add_argument('--language',choices=('en','vi'),default='en')
    args=parser.parse_args();ear=WhisperCppEar(language=args.language)
    try:print(json.dumps(ear.transcribe(args.wav) if args.wav else ear.listen(args.listen),ensure_ascii=False,indent=2))
    finally:ear.cancel()


if __name__=='__main__':main()
