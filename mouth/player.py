"""Play original nonverbal WAVs asynchronously. No text, TTS or generated speech."""
from pathlib import Path
import subprocess
import threading
import time
import wave

SOUNDS=Path(__file__).parent/'sounds'
NAMES=frozenset(('greeting','happy','gentle','curious','sad','angry','sleepy','surprised','success','failure','warning','thinking','unsure'))


class WavMouth:
    def __init__(self,*,sounds=SOUNDS,player='aplay'):
        self.sounds=Path(sounds).resolve();self.player=str(player)
        self.lock=threading.RLock();self.process=None;self.current=None
        self.deadline=0.

    def play(self,name):
        if name not in NAMES:raise ValueError('Unknown nonverbal sound')
        path=(self.sounds/f'{name}.wav').resolve()
        if path.parent!=self.sounds:raise ValueError('Sound escapes asset directory')
        try:
            with wave.open(str(path),'rb') as wav:
                duration=wav.getnframes()/wav.getframerate()
                if (wav.getcomptype()!='NONE' or wav.getsampwidth()!=2 or wav.getnchannels() not in (1,2)
                        or not 8000<=wav.getframerate()<=48000 or not 0<duration<=5):
                    raise ValueError('Expected short PCM16 WAV')
                if len(wav.readframes(wav.getnframes()))!=wav.getnframes()*wav.getsampwidth()*wav.getnchannels():
                    raise ValueError('Truncated WAV')
        except (OSError,wave.Error,ZeroDivisionError) as error:raise ValueError(f'Sound asset unavailable: {error}') from error
        with self.lock:
            self.stop()
            try:self.process=subprocess.Popen([self.player,'-q',str(path)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            except OSError as error:raise ValueError(f'Audio player unavailable: {error}') from error
            self.current=name
            self.deadline=time.monotonic()+duration+2.
            return {'status':'audio_started','sound':name,'file':str(path),'duration_s':duration,'speech':False}

    def poll(self):
        with self.lock:
            if self.process is None:return {'status':'silent'}
            if self.process.poll() is None and time.monotonic()>self.deadline:
                self.process.kill();self.process.wait(timeout=.1)
            code=self.process.poll()
            return {'status':'playing' if code is None else ('complete' if code==0 else 'audio_failed'),
                    'sound':self.current,'returncode':code}

    def stop(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:self.process.wait(timeout=.1)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=.1)
            self.process=None;self.current=None


def main():
    import argparse
    import json
    import time
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('emotion',choices=sorted(NAMES))
    args=parser.parse_args();mouth=WavMouth()
    try:
        print(json.dumps(mouth.play(args.emotion)))
        while mouth.poll()['status']=='playing':time.sleep(.02)
        status=mouth.poll();print(json.dumps(status))
        if status['status']!='complete':raise SystemExit(1)
    finally:mouth.stop()


if __name__=='__main__':main()
