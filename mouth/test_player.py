import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
import wave
from array import array

from .player import WavMouth,NAMES,SOUNDS


class MouthTests(unittest.TestCase):
    def test_original_pack_matches_manifest_and_is_bounded_pcm(self):
        manifest=json.loads((SOUNDS/'manifest.json').read_text())
        self.assertEqual(set(manifest['sounds']),NAMES)
        for name,item in manifest['sounds'].items():
            path=SOUNDS/item['file']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),item['sha256'])
            with wave.open(str(path)) as wav:
                self.assertEqual((wav.getnchannels(),wav.getsampwidth(),wav.getframerate()),(1,2,24000))
                pcm=array('h');pcm.frombytes(wav.readframes(wav.getnframes()))
                self.assertGreater(max(pcm),0);self.assertLessEqual(max(abs(v) for v in pcm),32767*.25)
                self.assertLess(wav.getnframes()/wav.getframerate(),2)

    def test_unknown_or_missing_assets_fail_without_starting_player(self):
        with tempfile.TemporaryDirectory() as directory:
            mouth=WavMouth(sounds=directory)
            for name in ('../happy','spoken_text','happy'):
                with self.assertRaises(ValueError):mouth.play(name)
            self.assertIsNone(mouth.process)

    def test_completion_and_player_failure_are_distinct(self):
        for player,expected in (('/bin/true','complete'),('/bin/false','audio_failed')):
            mouth=WavMouth(player=player)
            try:
                self.assertEqual(mouth.play('happy')['status'],'audio_started')
                for _ in range(30):
                    if mouth.poll()['status']!='playing':break
                    time.sleep(.005)
                self.assertEqual(mouth.poll()['status'],expected)
            finally:mouth.stop()

    def test_stop_terminates_playback_and_hung_player_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            binary=Path(directory)/'player';binary.write_text('#!/bin/sh\nexec sleep 5\n');binary.chmod(0o700)
            mouth=WavMouth(player=binary)
            try:
                mouth.play('curious');process=mouth.process;mouth.stop()
                self.assertIsNotNone(process.poll());self.assertEqual(mouth.poll()['status'],'silent')
                mouth.play('happy');mouth.deadline=time.monotonic()-1
                self.assertEqual(mouth.poll()['status'],'audio_failed')
            finally:mouth.stop()


if __name__=='__main__':unittest.main()
