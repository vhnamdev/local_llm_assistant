"""Supervised headless perception alongside a resident Ear/SLM session."""
from contextlib import contextmanager
from collections import deque
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time


@contextmanager
def camera_owner():
    import fcntl
    with open('/tmp/nimo-eye-camera.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Camera already owned; use the existing view at 127.0.0.1:8090') from None
        yield


@contextmanager
def camera_source(source):
    if source!='ros:auto':
        yield source
        return
    # The deployed MentorPi container mounts this directory at /home/ubuntu/shared.
    with tempfile.TemporaryDirectory(prefix='nimo_audio_',dir='/home/pi/docker/tmp') as folder:
        folder=Path(folder);bridge=folder/'bridge.py';shutil.copyfile(Path(__file__).with_name('ros_camera.py'),bridge)
        inner=Path('/home/ubuntu/shared')/folder.name
        process=subprocess.Popen(['docker','exec','-u','ubuntu','MentorPi','bash','-c',
                                  'source /opt/ros/humble/setup.bash && exec python3 -u "$1" --socket "$2"',
                                  'nimo-camera',str(inner/'bridge.py'),str(inner/'camera.sock')],stdout=sys.stderr)
        try:
            deadline=time.monotonic()+25
            while not (folder/'camera.sock').exists():
                if process.poll() is not None:raise RuntimeError('Camera bridge exited during startup')
                if time.monotonic()>deadline:raise TimeoutError('Camera bridge startup timed out')
                time.sleep(.05)
            yield 'ros:'+str(folder/'camera.sock')
        finally:
            try:process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:process.wait(timeout=3)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=3)


def run_vision(connection,busy,idle_since,stop,source,weights,report,threads,cv_interval=None,high_allowed=None):
    """Capture submits latest frames; results drain independently at native timestamps."""
    cap=eye=stream=None;reader=None;failure=[];records=deque(maxlen=4096);frames=0;observations=0;started=None
    try:
        os.nice(5)  # Leave CPU priority to control and sensor processes under load.
        import cv2
        import torch
        from eye import Eye
        from eye.mjpeg import MjpegServer
        from eye.ros_camera import ImageSocketCapture
        cv2.setNumThreads(1);torch.set_num_threads(1)
        with camera_owner(),camera_source(source) as source:
            stream=MjpegServer(8090)
            ros=source.startswith('ros:')
            cap=ImageSocketCapture(source[4:]) if ros else cv2.VideoCapture(int(source) if source.isdigit() else source)
            ok,frame=cap.read()
            if not ok:raise ValueError('Cannot read CV source')
            # Brief SSH gaps between voice jobs are not an idle high-resolution window.
            eye=Eye(weights=weights,threads=threads,high_allowed=lambda:not busy.is_set() and time.monotonic()-idle_since.value>=1.
                    and (high_allowed is None or high_allowed.is_set()))
            eye.warmup(frame)
            started=time.monotonic()
            def capture():
                nonlocal frames
                submitted=-float('inf')
                try:
                    while not stop.is_set():
                        ok,image=cap.read()
                        if not ok:raise ValueError('CV source ended')
                        stamp=cap.metadata['receipt_monotonic'] if ros else time.monotonic()
                        now=time.monotonic()
                        if cv_interval is None or now-submitted>=cv_interval.value:
                            eye.submit(image,stamp);submitted=now
                        frames+=1
                except Exception as error:
                    if not stop.is_set():failure.append(str(error))
            reader=threading.Thread(target=capture,daemon=True);reader.start()
            connection.send({'ok':True,'event':'cv_ready','weights':str(weights),'low':640,'high':960,'threads':threads,
                             'view_url':'http://127.0.0.1:8090'})
            while not stop.is_set():
                if failure:raise RuntimeError(failure[0])
                with eye.worker.condition:
                    eye.worker.condition.wait_for(lambda:eye.worker.results or eye.worker.error is not None,timeout=.02)
                for result in eye.worker.take():
                    observation=eye._measurement(result,time.monotonic())
                    observation['boxes']=observation['boxes'].tolist()
                    observation['voice_busy']=busy.is_set();records.append(observation);observations+=1
                    observation['resource_interval_s']=0. if cv_interval is None else cv_interval.value
                    stream.publish_detection(result,eye.detector.names)
            stop.set();reader.join(timeout=6)
            eye.close();cap.release();cap=None
    except BaseException as error:
        failure.append(str(error))
        try:connection.send({'ok':False,'error':str(error)})
        except (BrokenPipeError,OSError):pass
    finally:
        stop.set()
        if reader is not None:reader.join(timeout=6)
        if eye is not None:eye.close()
        if cap is not None:cap.release()
        if stream is not None:stream.close()
        if started is not None:
            data={'module':'nimo.eye.service','source':source,'frames':frames,'elapsed_s':time.monotonic()-started,
                  'inference_threads':threads,'inference_calls':eye.worker.calls,'records':list(records),'observations':observations,
                  'records_truncated':max(0,observations-len(records)),'errors':failure,
                  'scope':'Read-only actual measurements and annotated MJPEG; no display predictions, image recording or motion connection.'}
            try:
                with Path(report).open('x') as stream:json.dump(data,stream)
            except OSError as error:print(f'CV report failed: {error}',file=sys.stderr,flush=True)
        connection.close()


class SharedVision:
    def __init__(self,source,weights,report,*,threads=2,resources=None):
        if type(threads) is not int or not 1<=threads<=8:raise ValueError('CV threads must be1..8')
        if Path(report).exists():raise ValueError('Preserve existing CV report; choose a new path')
        Path(report).parent.mkdir(parents=True,exist_ok=True)
        context=mp.get_context('spawn');self.busy=context.Event();self.stop=context.Event();self.idle_since=context.Value('d',0.)
        self.resources=resources;self.cv_interval=context.Value('d',0.);self.high_allowed=context.Event();self.high_allowed.set()
        self.policy_stop=threading.Event();self.policy_thread=None;self.policy_error=None
        self.connection,child=context.Pipe(duplex=False)
        self.process=context.Process(target=run_vision,args=(child,self.busy,self.idle_since,self.stop,source,weights,report,threads,self.cv_interval,self.high_allowed))
        self.child=child

    def start(self):
        if self.resources is not None:
            self.update_policy()
            def monitor():
                while not self.policy_stop.wait(.5):
                    try:self.update_policy()
                    except Exception as error:
                        self.policy_error=str(error);self.cv_interval.value=.5;self.high_allowed.clear();return
            self.policy_thread=threading.Thread(target=monitor,daemon=True);self.policy_thread.start()
        self.process.start();self.child.close()
        if not self.connection.poll(70):raise RuntimeError('CV readiness deadline exceeded')
        ready=self.connection.recv()
        if not ready.get('ok'):raise RuntimeError(ready.get('error','CV startup failed'))
        return ready

    def check(self):
        if self.policy_error is not None:raise RuntimeError('Resource agent unavailable: '+self.policy_error)
        if self.connection.poll():
            try:message=self.connection.recv()
            except EOFError:raise RuntimeError('CV worker disconnected') from None
            raise RuntimeError(message.get('error','Unexpected CV worker reply'))
        if not self.process.is_alive():raise RuntimeError('CV worker exited')

    def update_policy(self):
        policy=self.resources.snapshot()
        self.cv_interval.value=policy['cv_interval_s']
        if policy['cv_high_allowed']:self.high_allowed.set()
        else:self.high_allowed.clear()

    @contextmanager
    def voice_job(self):
        self.check();self.busy.set()
        try:yield
        finally:
            self.idle_since.value=time.monotonic();self.busy.clear()

    def close(self):
        self.policy_stop.set()
        if self.policy_thread is not None:self.policy_thread.join(timeout=2)
        self.stop.set();self.busy.clear()
        if self.process.pid is not None:
            self.process.join(timeout=15)
            if self.process.is_alive():self.process.terminate();self.process.join(timeout=5)
            if self.process.is_alive():self.process.kill();self.process.join(timeout=5)
        self.child.close();self.connection.close()
