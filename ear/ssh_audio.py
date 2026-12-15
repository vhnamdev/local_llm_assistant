"""Pi audio requests; optional hardware mode requires explicit metric confirmation."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import secrets
from contextlib import nullcontext

from ear.whisper_cpp import WhisperCppEar
from mouth.player import NAMES,SOUNDS

MAX_LINE=1000000


def sound_reply(name):
    if name not in NAMES:raise ValueError('Unknown nonverbal sound')
    path=SOUNDS/f'{name}.wav'
    if path.stat().st_size>500000:raise ValueError('Sound asset too large')
    data=path.read_bytes()
    manifest=json.loads((SOUNDS/'manifest.json').read_text())
    sha=hashlib.sha256(data).hexdigest()
    if sha!=manifest['sounds'][name]['sha256']:raise ValueError('Sound identity mismatch')
    return {'name':name,'speech':False,'sha256':sha,'wav_b64':base64.b64encode(data).decode()}


class AudioSession:
    def __init__(self,drive=False,motion=None,threads=2,asr_backend='whisper',asr_model=None,asr_arch='small',resources=None):
        if asr_backend not in ('whisper','moonshine','zipformer'):raise ValueError('Unknown ASR backend')
        if asr_backend=='moonshine' and asr_model is None:raise ValueError('Moonshine requires a local model directory')
        if asr_backend=='zipformer' and asr_model is None:raise ValueError('Zipformer requires a local model directory')
        from deployment.resources import ResourceAgent
        self.resources=ResourceAgent() if resources is None else resources
        self.asr_backend=asr_backend
        if asr_backend=='moonshine':
            from ear.moonshine import MoonshineEar
            self.ear=MoonshineEar(asr_model,model_arch=asr_arch,threads=threads)
        elif asr_backend=='zipformer':
            from ear.zipformer import ZipformerEar
            self.ear=ZipformerEar(asr_model,threads=threads)
        else:self.ear=WhisperCppEar(threads=threads,model=asr_model)
        self.planner=None;self.motion=motion;self.pending=None
        if drive and self.motion is None:
            from navigation.hardware_io import JsonClient,SERVICE
            self.motion=JsonClient(SERVICE)
            if self.motion.request({'op':'status'})['motor_backend']!='mentorpi_ros2':
                self.motion.close();raise ValueError('Hardware service is not enabled for motors')

    @property
    def motor_backend(self):return 'mentorpi_ros2' if self.motion is not None else None

    def prepare_language(self):
        if self.planner is None:
            with self.resources.job('slm'):
                import torch
                from inference.navigation import LanguagePlanner
                torch.set_num_threads(1);self.planner=LanguagePlanner(hybrid=True)

    def plan(self,text):
        self.pending=None
        from inference.command_input import compact_command
        from inference.navigation import validated_action
        from inference.rust_skills import RustSkills
        prepared=compact_command(text)
        if prepared['rejection']:
            action={'skill':'no_action','args':{'reason':prepared['rejection']}}
        elif prepared['expected_action'] is not None and prepared['expected_action']['skill'] in ('stop','stay'):
            action=validated_action(prepared['expected_action'],text,False)
        else:
            self.prepare_language()
            with self.resources.job('slm'):
                action=validated_action(self.planner.predict(prepared['text'],False),text,False)
            expected=prepared['expected_action']
            if action!=expected and (expected is not None or action['skill'] in ('move','turn')):
                action={'skill':'no_action','args':{'reason':'ambiguous'}}
                prepared.update(status='blocked',rejection='unverified_motion' if expected is None else 'prediction_mismatch')
        command=RustSkills().dispatch(action,False)
        kind=command['kind']
        if kind=='sound':status='sound_returned';name=command['file'][:-4]
        elif kind in ('no_action','skill_not_connected'):status=kind;name='failure'
        elif kind=='stop':status='stop_requested_no_motor_backend';name='warning'
        else:status='planned_only';name='curious'
        reply={'action':action,'rust_command':command,'status':status,'sound':sound_reply(name),
               'language_input':{key:value for key,value in prepared.items() if key!='expected_action'}}
        if self.motion is not None and kind in ('move','turn'):
            if kind=='move':confirmation=f"{'forward' if command['distance_m']>0 else 'backward'} {abs(command['distance_m'])*100:g}cm"
            else:confirmation=f"{'left' if command['angle_rad']>0 else 'right'} {abs(command['angle_rad'])*180/3.141592653589793:g}deg"
            self.pending={'token':secrets.token_urlsafe(16),'command':command,'confirmation':confirmation,'expires':time.monotonic()+60}
            reply.update(status='awaiting_confirmation',token=self.pending['token'],confirmation=confirmation)
        elif self.motion is not None and kind=='stop':
            self.motion.request({'op':'stop'});reply['status']='estop'
        elif self.motion is not None and kind=='stay':
            self.motion.request({'op':'stop'});reply['status']='holding'
        return reply

    def handle(self,request,*,on_transcript=None):
        started=time.monotonic()
        if not isinstance(request,dict):raise ValueError('Expected a JSON object')
        kind=request.get('kind')
        if kind=='sound' and set(request)=={'kind','name'}:
            result={'route':'sound_test','status':'sound_returned','sound':sound_reply(request['name'])}
        elif kind=='confirm' and set(request)=={'kind','token','confirmation'}:
            pending=self.pending
            if self.motion is None or pending is None or request['token']!=pending['token'] or request['confirmation']!=pending['confirmation'] or time.monotonic()>pending['expires']:
                self.pending=None;raise ValueError('Confirmation missing, mismatched or expired')
            self.pending=None
            with self.resources.job('navigation'):
                state=self.motion.request({'op':'start','command':pending['command']})
            result={'route':'confirmed_motion','status':state['task']['status'],**state}
        elif kind in ('status','stop') and set(request)=={'kind'}:
            if self.motion is None:raise ValueError('No motor backend in this session')
            if kind=='stop':self.pending=None
            state=self.motion.request({'op':kind});status=state['task']['status']
            result={'route':'hardware_status','status':status,**state}
            if status not in ('running','idle'):
                result['sound']=sound_reply('happy' if status=='complete' else 'warning')
        elif kind=='voice' and set(request) in ({'kind','language','wav_b64'},{'kind','language','wav_b64','transcript_events'}):
            transcript_events=request.get('transcript_events',False)
            if type(transcript_events) is not bool or (transcript_events and not callable(on_transcript)):
                raise ValueError('Transcript events require a boolean flag and reply callback')
            if request['language'] not in ('en','vi'):raise ValueError('Unknown ASR language')
            if self.asr_backend=='moonshine' and request['language']!='en':raise ValueError('This Moonshine backend supports English only')
            if self.asr_backend=='zipformer' and request['language']!='en':raise ValueError('This Zipformer backend supports English only')
            if not isinstance(request['wav_b64'],str):raise ValueError('Expected base64 WAV')
            data=base64.b64decode(request['wav_b64'],validate=True)
            if not 44<=len(data)<=500000:raise ValueError('Input WAV must be at most500KB')
            if self.asr_backend=='whisper':self.ear.language=request['language']
            with tempfile.TemporaryDirectory(prefix='nimo_ssh_audio_') as folder:
                path=Path(folder)/'command.wav';path.write_bytes(data)
                with self.resources.job('ear'):asr=self.ear.transcribe(path)
            if transcript_events:on_transcript({'ok':True,'event':'transcript','asr':asr.copy()})
            result={'route':'ear_slm_rust','asr':asr,**self.plan(asr['text'])}
        else:raise ValueError('Unknown request or extra fields')
        return {'ok':True,**result,'processing_seconds':time.monotonic()-started,'motor_backend':self.motor_backend}


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--drive',action='store_true')
    parser.add_argument('--threads',type=int,choices=range(1,9),default=2,help='ASR CPU threads when sharing Pi with Eye')
    parser.add_argument('--asr-backend',choices=('whisper','moonshine','zipformer'),default='whisper')
    parser.add_argument('--asr-model',type=Path,help='Local Whisper file or Moonshine/Zipformer model directory; no downloads')
    parser.add_argument('--asr-arch',choices=('small','medium'),default='small',help='Moonshine streaming architecture')
    parser.add_argument('--cv-threads',type=int,choices=range(1,9),default=2,help='Detector threads; use1 to prioritize voice on the tested Pi')
    parser.add_argument('--cv-source',help='Run coordinated CV; ros:auto starts the existing MentorPi RGB bridge')
    parser.add_argument('--cv-report',type=Path,help='New path for read-only CV measurements at shutdown')
    parser.add_argument('--cv-weights',type=Path,default=Path(__file__).resolve().parents[1]/'eye/models/yolo26n_int8.onnx')
    args=parser.parse_args()
    if bool(args.cv_source)!=bool(args.cv_report):parser.error('--cv-source and --cv-report are required together')
    vision=None;session=None;resources=None
    try:
        from deployment.resources import session_resources
        resources=session_resources()
        if args.cv_source:
            from eye.service import SharedVision
            vision=SharedVision(args.cv_source,args.cv_weights,args.cv_report,threads=args.cv_threads,resources=resources)
            vision.start()
        with resources.job('ear'):
            session=AudioSession(drive=args.drive,threads=args.threads,asr_backend=args.asr_backend,asr_model=args.asr_model,asr_arch=args.asr_arch,resources=resources)
        if args.asr_backend=='zipformer':
            with resources.job('ear'):session.ear.prepare()
        if args.asr_backend=='zipformer' or vision is not None:session.prepare_language()
    except (OSError,ValueError,ImportError,RuntimeError,KeyError,EOFError,KeyboardInterrupt) as error:
        if vision is not None:vision.close()
        if session is not None:
            session.ear.cancel()
            if session.asr_backend!='whisper':session.ear.close()
            if session.motion is not None:session.motion.close()
        if resources is not None:resources.close()
        print(json.dumps({'ok':False,'event':'ready','error':str(error)}),flush=True);raise SystemExit(1)
    try:
        print(json.dumps({'ok':True,'event':'ready','motor_backend':session.motor_backend,'capabilities':['transcript_events']}),flush=True)
        while True:
            line=sys.stdin.buffer.readline(MAX_LINE+1)
            if not line:break
            if len(line)>MAX_LINE:raise ValueError('Oversized audio request; closing connection')
            try:
                request=json.loads(line)
                if vision is not None and not (isinstance(request,dict) and request.get('kind') in ('stop','status')):vision.check()
                with vision.voice_job() if vision is not None and isinstance(request,dict) and request.get('kind')=='voice' else nullcontext():
                    reply=session.handle(request,on_transcript=lambda event:print(json.dumps(event,ensure_ascii=False),flush=True))
            except (ValueError,OSError,RuntimeError,TypeError,KeyError) as error:
                reply={'ok':False,'error':str(error),'motor_backend':None}
            print(json.dumps(reply,ensure_ascii=False),flush=True)
    except (BrokenPipeError,KeyboardInterrupt):pass
    finally:
        if vision is not None:vision.close()
        session.ear.cancel()
        if session.asr_backend!='whisper':session.ear.close()
        if session.motion is not None:session.motion.close()
        resources.close()


if __name__=='__main__':main()
