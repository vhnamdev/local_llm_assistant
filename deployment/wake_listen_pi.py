"""Hands-free NIMO on the Pi: always listening on the USB microphone.

"hey nimo, go forward one meter"  -> runs the command (the same planner/executor as voice_drive_pi)
"hey nimo" ... "go forward ..."   -> a greeting sound, then the next sentence within 8 s is the command
"stop" while NIMO is moving       -> motion stops at once (no wake phrase needed)
Sounds play on the USB speaker: success / unsure (not understood) / failure.
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ear.zipformer import MODEL_FILES
from navigation.hardware_io import JsonClient, SERVICE

ROOT = Path(__file__).resolve().parents[1]
SOUNDS = ROOT / 'mouth/sounds'
MODEL = Path('/home/pi/nimo/models/zipformer_online_int8')
STOP = {'stop', 'halt', 'freeze'}
ARMED_S = 8.


def words(text):
    return re.findall(r"[a-z0-9']+", text.casefold())


def split_wake(text, wake):
    """(command after the wake phrase, woke?). ASR spells a made-up name several ways (NEMO, NIMMO, NEEMO),
    so the first 1-3 words are matched loosely; the best match wins, the shorter one on a tie."""
    heard = words(text)
    best, cut = 0., 0
    for n in (1, 2, 3):
        head = ' '.join(heard[:n])
        score = max(difflib.SequenceMatcher(None, head, w).ratio() for w in wake)
        if score > best + 1e-9:
            best, cut = score, n
    return (' '.join(heard[cut:]), True) if best >= .82 else ('', False)


def device(kind, given):
    """The given ALSA device, else the first non-HDMI card (the USB mic / speaker) that `arecord -l`/`aplay -l` lists."""
    if given:
        return given
    listing = subprocess.run([kind, '-l'], capture_output=True, text=True).stdout
    cards = [c for c in re.findall(r'^card \d+: (\S+) \[([^\]]*)\]', listing, re.M) if 'hdmi' not in ' '.join(c).lower()]
    if not cards:
        raise SystemExit(f'No USB {"microphone" if kind == "arecord" else "speaker"} found ({kind} -l); plug it in or pass the device')
    return f'plughw:CARD={cards[0][0]}'


class Listener:
    def __init__(self, args):
        from sherpa_onnx import OnlineRecognizer
        self.args = args
        self.recognizer = OnlineRecognizer.from_transducer(
            **{k: str(MODEL / v) for k, v in MODEL_FILES.items()}, num_threads=1, sample_rate=16000,
            decoding_method='modified_beam_search', max_active_paths=4, model_type='zipformer', provider='cpu',
            enable_endpoint_detection=True, rule1_min_trailing_silence=2.0, rule2_min_trailing_silence=.8,
            rule3_min_utterance_length=15.)
        self.stream = self.recognizer.create_stream()
        self.mission = None
        self.armed_until = 0.

    def say(self, sound):
        subprocess.Popen(['aplay', '-q', '-D', self.args.speaker, str(SOUNDS / f'{sound}.wav')],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def log(self, **event):
        print(json.dumps({'t': round(time.time(), 2), **event}), flush=True)

    def stop_motion(self, heard):
        try:
            client = JsonClient(SERVICE)
            try:
                client.request({'op': 'stop'})
            finally:
                client.close()
        except OSError as error:
            self.log(event='stop_failed', reason=str(error))
        self.mission.terminate()
        self.mission.wait()
        self.mission = None
        self.log(event='stopped_by_voice', heard=heard)
        self.say('warning')

    def start(self, command):
        drive = [] if self.args.dry_run else ['--drive']
        self.log(event='command', text=command)
        self.mission = subprocess.Popen([sys.executable, '-W', 'ignore', '-m', 'deployment.voice_drive_pi', '--text', command, *drive])

    def heard(self, text):
        if self.mission is not None:
            self.log(event='ignored_while_moving', heard=text)
            return
        command, woke = split_wake(text, self.args.wake)
        if not woke and time.monotonic() < self.armed_until:
            command, woke = ' '.join(words(text)), True
        if not woke:
            self.log(event='no_wake_phrase', heard=text)
            return
        self.armed_until = 0.
        if not command:
            self.armed_until = time.monotonic() + ARMED_S
            self.log(event='awake', heard=text)
            self.say('greeting')
            return
        self.start(command)

    def run(self):
        recorder = subprocess.Popen(['arecord', '-q', '-t', 'raw', '-f', 'S16_LE', '-c', '1', '-r', '16000', '-D', self.args.mic],
                                    stdout=subprocess.PIPE)
        self.log(event='listening', mic=self.args.mic, speaker=self.args.speaker, wake=self.args.wake)
        self.say('greeting')
        try:
            while True:
                pcm = recorder.stdout.read(3200)  # 0.1 s
                if len(pcm) < 3200:
                    raise SystemExit(f'Microphone {self.args.mic} stopped (arecord exit {recorder.poll()})')
                self.stream.accept_waveform(16000, np.frombuffer(pcm, '<i2').astype(np.float32) / 32768)
                while self.recognizer.is_ready(self.stream):
                    self.recognizer.decode_stream(self.stream)
                text = self.recognizer.get_result(self.stream).strip()
                if self.mission is not None and STOP & set(words(text)):
                    self.stop_motion(text)  # on the partial result: do not wait for the end of the sentence
                    self.recognizer.reset(self.stream)
                    continue
                if self.mission is not None and self.mission.poll() is not None:
                    code, self.mission = self.mission.returncode, None
                    self.log(event='mission_done', exit=code)
                    self.say('success' if code == 0 else 'unsure' if code == 3 else 'failure')
                if self.recognizer.is_endpoint(self.stream):
                    self.recognizer.reset(self.stream)
                    if text:
                        self.heard(text)
        finally:
            recorder.terminate()
            if self.mission is not None:
                self.stop_motion('listener exiting')


def self_test():
    wake = ('hey nimo', 'hi nimo', 'okay nimo', 'nimo')
    for text, expected in [('HEY NIMO GO FORWARD ONE METER', ('go forward one meter', True)),
                           ('HEY NEMO TURN LEFT', ('turn left', True)), ('HEY NEEMO', ('', True)),
                           ('NIMO GO TO THE RED BALL', ('go to the red ball', True)), ('HEY NIMO', ('', True)),
                           ('HEY MOM GO FORWARD', ('', False)), ('GO FORWARD ONE METER', ('', False)),
                           ('NO TURN LEFT', ('', False)), ('', ('', False))]:
        assert split_wake(text, wake) == expected, (text, split_wake(text, wake))
    print('wake self-test ok')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mic', help='ALSA capture device, e.g. plughw:CARD=Device (default: first non-HDMI card)')
    parser.add_argument('--speaker', help='ALSA playback device (default: first non-HDMI card)')
    parser.add_argument('--wake', nargs='+', default=['hey nimo', 'hi nimo', 'okay nimo', 'nimo'],
                        help='wake phrases, e.g. --wake "hey robot"')
    parser.add_argument('--dry-run', action='store_true', help='plan only, never drive')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    args.wake = [' '.join(words(w)) for w in args.wake]
    args.mic, args.speaker = device('arecord', args.mic), device('aplay', args.speaker)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    Listener(args).run()


if __name__ == '__main__':
    main()
