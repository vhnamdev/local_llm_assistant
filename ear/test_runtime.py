import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock,patch

from eye.service import SharedVision
from ear.ssh_audio import main


class ResidentRuntimeTests(unittest.TestCase):
    def test_robot_client_selects_installed_launcher_and_coordinated_camera(self):
        from ear.laptop_audio import main as client
        with tempfile.TemporaryDirectory() as folder:
            wav=Path(folder)/'voice.wav';wav.write_bytes(b'RIFF'+b'0'*40)
            ready={'ok':True,'event':'ready','motor_backend':None,'capabilities':['transcript_events']}
            final={'ok':True,'status':'planned_only'}
            process=Mock(stdin=io.BytesIO(),stdout=io.BytesIO((json.dumps(ready)+'\n'+json.dumps(final)+'\n').encode()))
            with patch('sys.argv',['laptop_audio','--robot','--host','pi@raspberrypi.local','--wav',str(wav)]),patch('ear.laptop_audio.subprocess.Popen',return_value=process) as popen,redirect_stdout(io.StringIO()):client()
            remote=popen.call_args.args[0][-1]
            self.assertTrue(remote.startswith('~/nimo/audio --threads 1'))
            self.assertIn('--cv-source ros:auto',remote);self.assertIn('--cv-report /home/pi/nimo/runs/audio_cv_',remote)
            self.assertNotIn('--asr-backend whisper',remote);self.assertNotIn('--drive',remote)

    def test_voice_busy_released_on_error_and_report_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            report=Path(folder)/'cv.json';vision=SharedVision('0','weights',report)
            try:
                with patch.object(vision,'check'):
                    with self.assertRaisesRegex(ValueError,'bad audio'):
                        with vision.voice_job():
                            self.assertTrue(vision.busy.is_set());raise ValueError('bad audio')
                self.assertFalse(vision.busy.is_set())
                self.assertGreater(vision.idle_since.value,0.)
            finally:vision.close()
            report.write_text('old')
            with self.assertRaises(ValueError):SharedVision('0','weights',report)
            self.assertEqual(report.read_text(),'old')

    def test_models_ready_once_then_only_voice_jobs_defer_high_cv(self):
        events=[];output=io.StringIO();vision=Mock();vision.busy=False
        class Gate:
            def __enter__(self):vision.busy=True;events.append('voice_start')
            def __exit__(self,*args):vision.busy=False;events.append('voice_end')
        vision.voice_job.side_effect=Gate
        session=Mock(asr_backend='zipformer',motor_backend=None,motion=None)
        def prepare():
            self.assertEqual(output.getvalue(),'');events.append('language_ready')
        session.prepare_language.side_effect=prepare
        def handle(request,**kwargs):
            self.assertEqual(vision.busy,request['kind']=='voice')
            events.append(request['kind'])
            if request.get('bad'):raise ValueError('bad audio')
            return {'ok':True,'status':'planned_only'}
        session.handle.side_effect=handle
        requests=[{'kind':'sound','name':'happy'},{'kind':'voice','bad':True},{'kind':'voice'}]
        incoming=io.BytesIO(b''.join((json.dumps(r)+'\n').encode() for r in requests))
        with patch('sys.argv',['ear.ssh_audio','--asr-backend','zipformer','--asr-model','model','--cv-source','ros:auto','--cv-report','new.json']),patch('sys.stdin',types.SimpleNamespace(buffer=incoming)),patch('ear.ssh_audio.AudioSession',return_value=session),patch('eye.service.SharedVision',return_value=vision),redirect_stdout(output):main()
        session.prepare_language.assert_called_once_with();vision.start.assert_called_once_with()
        self.assertEqual(events,['language_ready','sound','voice_start','voice','voice_end','voice_start','voice','voice_end'])
        self.assertFalse(vision.busy);vision.close.assert_called_once_with();session.ear.close.assert_called_once_with()
        replies=[json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([r['ok'] for r in replies],[True,True,False,True])

    def test_cv_start_failure_never_announces_ready_or_opens_audio(self):
        output=io.StringIO();vision=Mock();vision.start.side_effect=RuntimeError('no camera')
        with patch('sys.argv',['ear.ssh_audio','--cv-source','0','--cv-report','new.json']),patch('eye.service.SharedVision',return_value=vision),patch('ear.ssh_audio.AudioSession') as session,redirect_stdout(output):
            with self.assertRaises(SystemExit):main()
        session.assert_not_called();vision.close.assert_called_once_with()
        self.assertFalse(json.loads(output.getvalue())['ok'])


if __name__=='__main__':unittest.main()
