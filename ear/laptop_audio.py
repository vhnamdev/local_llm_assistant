"""Standalone Windows/desktop client: local microphone/speaker, Pi Ear/SLM over SSH."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import platform
import queue
import re
import shlex
import subprocess
import tempfile
import threading
import time
import wave
import uuid

MAX_LINE=1000000


def read_reply(process,*,on_transcript=None):
    deadline=time.monotonic()+90;seen_transcript=False
    while True:
        result=queue.Queue(maxsize=1)
        thread=threading.Thread(target=lambda:result.put(process.stdout.readline(MAX_LINE+1)),daemon=True)
        thread.start()
        try:line=result.get(timeout=max(0.,deadline-time.monotonic()))
        except queue.Empty:raise ValueError('Pi response timed out') from None
        if not line:raise ValueError('SSH connection closed; check login/error output')
        if len(line)>MAX_LINE:raise ValueError('Oversized response')
        reply=json.loads(line)
        if not isinstance(reply,dict) or type(reply.get('ok')) is not bool:raise ValueError('Invalid Pi reply')
        if reply.get('event')!='transcript':return reply
        if (seen_transcript or not callable(on_transcript) or not reply['ok'] or set(reply)!={'ok','event','asr'}
                or not isinstance(reply['asr'],dict) or not isinstance(reply['asr'].get('text'),str) or not reply['asr']['text'].strip()):
            raise ValueError('Unexpected or malformed transcript event')
        seen_transcript=True;on_transcript(reply['asr'])


def decode_sound(sound):
    if not isinstance(sound,dict) or sound.get('speech') is not False:raise ValueError('Expected a nonverbal WAV reply')
    data=base64.b64decode(sound['wav_b64'],validate=True)
    if not 44<=len(data)<=500000 or hashlib.sha256(data).hexdigest()!=sound['sha256']:raise ValueError('Invalid sound payload/hash')
    with wave.open(io.BytesIO(data),'rb') as wav:
        seconds=wav.getnframes()/wav.getframerate()
        if (wav.getcomptype()!='NONE' or wav.getsampwidth()!=2 or wav.getnchannels() not in (1,2)
                or not 8000<=wav.getframerate()<=48000 or not 0<seconds<=5):raise ValueError('Expected a short PCM16 WAV')
        if len(wav.readframes(wav.getnframes()))!=wav.getnframes()*wav.getnchannels()*2:raise ValueError('Truncated WAV reply')
    return data


def record(seconds):
    try:import sounddevice as sd
    except ImportError:raise ValueError('Install microphone support: py -m pip install sounddevice numpy') from None
    print('Input device:',sd.query_devices(kind='input')['name'],flush=True)
    try:
        pcm=sd.rec(seconds*16000,samplerate=16000,channels=1,dtype='int16',blocking=False)
        print(f'Recording {seconds}s. Speak now.',flush=True)
        status=sd.wait()
        if status:print('Audio device status:',status,flush=True)
    finally:sd.stop()
    output=io.BytesIO()
    with wave.open(output,'wb') as wav:
        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(16000);wav.writeframes(pcm.astype('<i2',copy=False).tobytes())
    return output.getvalue()


def play(data):
    if platform.system()=='Windows':
        import winsound
        winsound.PlaySound(data,winsound.SND_MEMORY|winsound.SND_NODEFAULT)
    else:
        with tempfile.TemporaryDirectory(prefix='nimo_laptop_') as folder:
            path=Path(folder)/'response.wav';path.write_bytes(data)
            command=['afplay',str(path)] if platform.system()=='Darwin' else ['aplay','-q',str(path)]
            subprocess.run(command,check=True,timeout=8)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='pi@192.168.0.73')
    parser.add_argument('--seconds',type=int,default=4,choices=range(1,11))
    parser.add_argument('--language',choices=('en','vi'),default='en')
    parser.add_argument('--threads',type=int,choices=range(1,9),help='Pi ASR threads: robot1, legacy2 by default')
    parser.add_argument('--robot',action='store_true',help='Use installed resident Ear/SLM + coordinated CV launcher')
    parser.add_argument('--cv-threads',type=int,choices=range(1,9),help='Pi detector threads;1 prioritizes voice, default2 on the updated server')
    parser.add_argument('--cv-source',help='Optional coordinated CV source on Pi; robot defaults to ros:auto')
    parser.add_argument('--cv-report',help='New CV measurement report path on Pi')
    parser.add_argument('--asr-backend',choices=('whisper','moonshine','zipformer'),default='whisper')
    parser.add_argument('--asr-model',help='Model path on Pi; required for experimental Moonshine/Zipformer')
    parser.add_argument('--asr-arch',choices=('small','medium'),default='small',help='Moonshine streaming architecture')
    parser.add_argument('--drive',action='store_true',help='Connect the enabled hardware service; every move/turn needs typed confirmation')
    parser.add_argument('--auto-confirm',action='store_true',help='With --drive: execute recognized move/turn at once (owner accepts wrong-direction risk)')
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--wav',type=Path,help='Send one local PCM16 mono16kHz file instead of using the microphone')
    source.add_argument('--test-sound',choices=('greeting','happy','gentle','curious','sad','angry','sleepy','surprised','success','failure','warning','thinking'))
    parser.add_argument('--save-response',type=Path,help='Save returned WAV instead of playing it locally')
    parser.add_argument('--save-recording',type=Path,help='Save one local microphone WAV for diagnosis, then exit after its response')
    args=parser.parse_args()
    if args.threads is None:args.threads=1 if args.robot else 2
    if args.robot and args.language!='en':parser.error('The installed streaming robot Ear supports English only')
    if args.robot and (args.asr_model or args.asr_backend!='whisper' or args.asr_arch!='small'):
        parser.error('--robot uses the installed Zipformer; omit separate ASR selection')
    if args.cv_threads is not None and not (args.cv_source or args.robot):parser.error('--cv-threads requires --cv-source or --robot')
    if args.cv_report and not (args.cv_source or args.robot):parser.error('--cv-report requires --cv-source or --robot')
    if args.robot and args.cv_source is None:args.cv_source='ros:auto'
    if args.cv_source and args.cv_report is None:args.cv_report='/home/pi/nimo/runs/audio_cv_'+uuid.uuid4().hex+'.json'
    if not re.fullmatch(r'[A-Za-z0-9_.@:\[\]-]+',args.host) or args.host.startswith('-'):parser.error('Invalid SSH target')
    if args.save_response and args.save_response.exists():parser.error('Choose a new response filename')
    if args.auto_confirm and not args.drive:parser.error('--auto-confirm requires --drive')
    if args.asr_backend=='moonshine' and not args.asr_model:parser.error('Moonshine requires --asr-model on Pi')
    if args.asr_backend=='zipformer' and not args.asr_model:parser.error('Zipformer requires --asr-model on Pi')
    if args.save_recording:
        if args.wav or args.test_sound:parser.error('--save-recording requires microphone input')
        if args.save_recording.exists():parser.error('Choose a new recording filename')
    if args.wav and args.wav.stat().st_size>500000:parser.error('Input WAV must be at most500KB')
    print('Connecting to Pi. SSH may ask for its password; no password is stored.',flush=True)
    remote=('~/nimo/audio' if args.robot else '~/nimo/run -u -m ear.ssh_audio')+' --threads '+str(args.threads)
    if not args.robot:remote+=' --asr-backend '+args.asr_backend+' --asr-arch '+args.asr_arch
    if args.asr_model:remote+=' --asr-model '+shlex.quote(args.asr_model)
    if args.cv_threads is not None:remote+=' --cv-threads '+str(args.cv_threads)
    if args.cv_source:remote+=' --cv-source '+shlex.quote(args.cv_source)+' --cv-report '+shlex.quote(args.cv_report)
    if args.drive:remote+=' --drive'
    process=subprocess.Popen(['ssh','-T','-o','ConnectTimeout=8',args.host,remote],
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        ready=read_reply(process)
        if ready.get('event')!='ready' or not ready['ok']:raise ValueError(f'Pi is not ready: {ready}')
        capabilities=ready.get('capabilities',[])
        if not isinstance(capabilities,list) or any(not isinstance(value,str) for value in capabilities):raise ValueError('Invalid Pi capabilities')
        print('Pi ready. Enter = record; q = quit. '+('Motor mode: confirm exact direction/distance before movement; S/Esc or Ctrl+C stops.' if args.drive else 'Motion requests are planned only; no motor backend.'),flush=True)
        while True:
            if args.test_sound:request={'kind':'sound','name':args.test_sound}
            else:
                if args.wav:data=args.wav.read_bytes()
                else:
                    if input('\nEnter to speak, q to quit: ').strip().lower()=='q':break
                    data=record(args.seconds)
                    if args.save_recording:
                        with args.save_recording.open('xb') as recording:recording.write(data)
                        print('Local recording saved:',args.save_recording,flush=True)
                request={'kind':'voice','language':args.language,'wav_b64':base64.b64encode(data).decode()}
                if 'transcript_events' in capabilities:request['transcript_events']=True
            line=json.dumps(request).encode()+b'\n'
            if len(line)>MAX_LINE:raise ValueError('Audio request too large')
            process.stdin.write(line);process.stdin.flush()
            reply=read_reply(process,on_transcript=(lambda asr:print('Heard:',asr['text'],flush=True)) if request.get('transcript_events') else None)
            if reply.get('status')=='awaiting_confirmation':
                print(json.dumps({k:v for k,v in reply.items() if k!='sound'},ensure_ascii=False,indent=2),flush=True)
                if args.auto_confirm:
                    answer=reply['confirmation'];print('Auto-confirm: executing "'+answer+'"; S/Esc or Ctrl+C stops.',flush=True)
                else:answer=input('Type exactly "'+reply['confirmation']+'" to move, or Enter to cancel: ').strip()
                follow={'kind':'confirm','token':reply['token'],'confirmation':answer} if answer==reply['confirmation'] else {'kind':'stop'}
                process.stdin.write(json.dumps(follow).encode()+b'\n');process.stdin.flush();reply=read_reply(process)
            while reply.get('status')=='running':
                print('Moving; S/Esc or Ctrl+C stops.',flush=True)
                stop=False
                if platform.system()=='Windows':
                    import msvcrt
                    if msvcrt.kbhit():stop=msvcrt.getwch().lower() in ('s','\x1b')
                time.sleep(.2)
                process.stdin.write(json.dumps({'kind':'stop' if stop else 'status'}).encode()+b'\n');process.stdin.flush();reply=read_reply(process)
            if not reply['ok']:print('Pi error:',reply.get('error'),flush=True)
            else:
                print(json.dumps({k:v for k,v in reply.items() if k!='sound'},ensure_ascii=False,indent=2),flush=True)
                if 'sound' in reply:
                    data=decode_sound(reply['sound']);print('Pi emotion:',reply['sound']['name'],flush=True)
                    if args.save_response:args.save_response.write_bytes(data)
                    else:play(data)
            if args.wav or args.test_sound or args.save_response or args.save_recording:break
    except (KeyboardInterrupt,EOFError):print('\nAudio session closed.',flush=True)
    except Exception as error:parser.exit(1,f'Audio link failed: {error}\n')
    finally:
        try:process.stdin.close()
        except BrokenPipeError:pass
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        process.stdout.close()


if __name__=='__main__':main()
