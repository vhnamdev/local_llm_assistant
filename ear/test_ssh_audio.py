import base64
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import wave

import numpy as np

from .laptop_audio import decode_sound,record,read_reply
from .ssh_audio import AudioSession,sound_reply
from .test_whisper_cpp import wav_fixture


class AudioTransportTests(unittest.TestCase):
    def test_shared_cpu_thread_budget_is_forwarded(self):
        self.assertEqual(AudioSession().ear.threads,2)
        self.assertEqual(AudioSession(threads=1).ear.threads,1)
        with self.assertRaises(ValueError):AudioSession(threads=0)

    def test_explicit_moonshine_model_and_language_contract(self):
        with self.assertRaises(ValueError):AudioSession(asr_backend='unknown')
        with self.assertRaises(ValueError):AudioSession(asr_backend='moonshine')
        with patch('ear.moonshine.MoonshineEar') as factory:
            session=AudioSession(asr_backend='moonshine',asr_model='fixture',asr_arch='medium')
            factory.assert_called_once_with('fixture',model_arch='medium',threads=2)
            with self.assertRaisesRegex(ValueError,'English only'):
                session.handle({'kind':'voice','language':'vi','wav_b64':''})
            factory.return_value.transcribe.assert_not_called()

    def test_explicit_zipformer_model_and_language_contract(self):
        with self.assertRaises(ValueError):AudioSession(asr_backend='zipformer')
        with patch('ear.zipformer.ZipformerEar') as factory:
            session=AudioSession(asr_backend='zipformer',asr_model='fixture',threads=1)
            factory.assert_called_once_with('fixture',threads=1)
            with self.assertRaisesRegex(ValueError,'English only'):
                session.handle({'kind':'voice','language':'vi','wav_b64':''})
            factory.return_value.transcribe.assert_not_called()

    def test_speak_prompt_waits_for_device_and_wav_waits_for_completion(self):
        output=io.StringIO();samples=np.zeros((16000,1),dtype=np.int16)
        def start(*args,**kwargs):
            self.assertNotIn('Speak now',output.getvalue())
            self.assertFalse(kwargs['blocking'])
            return samples
        def finish():samples[:]=1234
        fake=types.SimpleNamespace(query_devices=lambda **kw:{'name':'test input'},rec=start,wait=finish,stop=lambda:None)
        with patch.dict('sys.modules',{'sounddevice':fake}),redirect_stdout(output):data=record(1)
        with wave.open(io.BytesIO(data),'rb') as wav:
            self.assertEqual((wav.getnchannels(),wav.getsampwidth(),wav.getframerate(),wav.getnframes()),(1,2,16000,16000))
            self.assertTrue((np.frombuffer(wav.readframes(16000),'<i2')==1234).all())
        self.assertIn('Speak now',output.getvalue())

    def test_device_failure_does_not_invite_user_to_speak(self):
        output=io.StringIO()
        def fail(*args,**kwargs):raise RuntimeError('No microphone')
        fake=types.SimpleNamespace(query_devices=lambda **kw:{'name':'test input'},rec=fail,stop=lambda:None)
        with patch.dict('sys.modules',{'sounddevice':fake}),redirect_stdout(output):
            with self.assertRaises(RuntimeError):record(1)
        self.assertNotIn('Speak now',output.getvalue())

    def test_real_asset_roundtrip_and_corruption_rejection(self):
        sound=sound_reply('gentle');data=decode_sound(sound)
        self.assertTrue(data.startswith(b'RIFF'))
        with wave.open(io.BytesIO(data),'rb') as wav:self.assertEqual(wav.getframerate(),24000)
        with self.assertRaises(ValueError):decode_sound({**sound,'sha256':'0'*64})
        with self.assertRaises(ValueError):decode_sound({**sound,'speech':True})
        with self.assertRaises(ValueError):sound_reply('../happy')

    def test_sound_request_does_not_load_language_or_start_player(self):
        session=AudioSession()
        reply=session.handle({'kind':'sound','name':'happy'})
        self.assertIsNone(session.planner);self.assertIsNone(session.ear.process)
        self.assertEqual(reply['route'],'sound_test');self.assertIsNone(reply['motor_backend'])
        self.assertGreater(len(decode_sound(reply['sound'])),44)

    def test_prepare_language_loads_once_without_predicting_or_dispatching(self):
        from unittest.mock import Mock
        motion=Mock();session=AudioSession(motion=motion)
        with patch('inference.navigation.LanguagePlanner') as factory:
            session.prepare_language();session.prepare_language()
            factory.assert_called_once_with(hybrid=True)
            factory.return_value.predict.assert_not_called()
        motion.request.assert_not_called();self.assertIsNone(session.pending)

    def test_zipformer_server_prepares_language_before_ready(self):
        from .ssh_audio import main
        from unittest.mock import Mock
        output=io.StringIO();session=Mock(asr_backend='zipformer',motor_backend=None,motion=None)
        session.prepare_language.side_effect=lambda:self.assertEqual(output.getvalue(),'')
        session.ear.prepare.side_effect=lambda:self.assertEqual(output.getvalue(),'')
        with patch('sys.argv',['ear.ssh_audio','--asr-backend','zipformer','--asr-model','fixture']),patch('sys.stdin',types.SimpleNamespace(buffer=io.BytesIO())),patch('ear.ssh_audio.AudioSession',return_value=session),redirect_stdout(output):
            main()
        session.prepare_language.assert_called_once_with()
        session.ear.prepare.assert_called_once_with()
        self.assertEqual(json.loads(output.getvalue()),{'ok':True,'event':'ready','motor_backend':None,'capabilities':['transcript_events']})
        session.ear.close.assert_called_once_with()

    def test_final_asr_event_precedes_planning_and_cannot_rewrite_command(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'speech.wav';wav_fixture(p);events=[];session=AudioSession()
            text='move forward 50 centimeters'
            session.ear=types.SimpleNamespace(transcribe=lambda path:{'text':text},language='en')
            def plan(value):
                events.append(('plan',value));return {'status':'planned_only'}
            session.plan=plan
            def transcript(event):
                self.assertEqual(set(event),{'ok','event','asr'})
                events.append(('transcript',event['asr']['text']));event['asr']['text']='move backward 100 centimeters'
            request={'kind':'voice','language':'en','wav_b64':base64.b64encode(p.read_bytes()).decode(),'transcript_events':True}
            reply=session.handle(request,on_transcript=transcript)
            self.assertEqual(events,[('transcript',text),('plan',text)])
            self.assertEqual(reply['asr']['text'],text);self.assertIsNone(reply['motor_backend'])
            for flag in (True,1,'true'):
                with self.assertRaises(ValueError):session.handle({**request,'transcript_events':flag})

    def test_client_emits_transcript_before_reading_final_reply(self):
        progress={'ok':True,'event':'transcript','asr':{'text':'move forward'}};final={'ok':True,'status':'planned_only'};events=[]
        class Stream:
            def __init__(self):self.lines=[progress,final]
            def readline(self,limit):
                events.append('read');return (json.dumps(self.lines.pop(0))+'\n').encode()
        reply=read_reply(types.SimpleNamespace(stdout=Stream()),on_transcript=lambda asr:events.append(asr['text']))
        self.assertEqual(reply,final);self.assertEqual(events,['read','move forward','read'])

    def test_progress_cannot_be_confused_with_a_motion_confirmation_or_flood(self):
        progress={'ok':True,'event':'transcript','asr':{'text':'move forward'}}
        def process(lines):return types.SimpleNamespace(stdout=io.BytesIO(b''.join((json.dumps(x)+'\n').encode() for x in lines)))
        with self.assertRaises(ValueError):read_reply(process([progress]))
        for lines in ([progress,progress],[{**progress,'status':'awaiting_confirmation'}],[{**progress,'ok':False}],[{**progress,'asr':{'text':''}}]):
            with self.assertRaises(ValueError):read_reply(process(lines),on_transcript=lambda asr:None)
        final={'ok':False,'error':'planning failed'}
        self.assertEqual(read_reply(process([progress,final]),on_transcript=lambda asr:None),final)
        legacy={'ok':True,'status':'planned_only'}
        self.assertEqual(read_reply(process([legacy])),legacy)

    def test_bad_request_and_silent_audio_do_not_reach_planner(self):
        session=AudioSession()
        for request in ({'kind':'sound','name':'happy','extra':True},[],
                        {'kind':'voice','language':'en','wav_b64':'!!!'}):
            with self.assertRaises((ValueError,TypeError)):session.handle(request)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'silence.wav';wav_fixture(path,silent=True)
            request={'kind':'voice','language':'en','wav_b64':base64.b64encode(path.read_bytes()).decode()}
            with self.assertRaisesRegex(ValueError,'silent'):session.handle(request)
        self.assertIsNone(session.planner)


if __name__=='__main__':unittest.main()
