"""Task/CPU admission for inference; stop, sensor IO and motor watchdogs stay independent."""
from contextlib import contextmanager
from pathlib import Path
import math
import threading
import time

MODULES=('ear','slm','navigation','arm')
PHASES=('idle','drive','search','approach','verify_target','grasp','return','place','complete','failed','cancelled')


class ResourceAgent:
    def __init__(self):
        self.lock=threading.RLock();self.phase='idle';self.jobs={}
        self.cpu_percent=None;self.pressure=False;self.previous=None;self.sampled=-math.inf

    def _sample_cpu(self):
        now=time.monotonic()
        if now-self.sampled<.5:return
        self.sampled=now
        try:
            values=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
        except (OSError,ValueError):return
        total=sum(values);idle=values[3]+values[4]
        if self.previous is not None:
            dt=total-self.previous[0];di=idle-self.previous[1]
            if dt>0:
                self.cpu_percent=100*(1-di/dt)
                if self.cpu_percent>=85:self.pressure=True
                elif self.cpu_percent<=75:self.pressure=False
        self.previous=(total,idle)

    def snapshot(self):
        with self.lock:
            self._sample_cpu()
            manipulation=self.phase in ('grasp','place')
            return {'phase':self.phase,'cpu_percent':self.cpu_percent,'cpu_pressure':self.pressure,
                    'allowed':{'ear':not manipulation,'slm':not manipulation,'navigation':not manipulation,'arm':manipulation},
                    'active_jobs':sorted({module for owner,module in self.jobs}),
                    'cv_interval_s':.5 if self.pressure else 0.,
                    'cv_high_allowed':not self.pressure and not manipulation and not self.jobs,
                    'always_on':['camera','sensor_io','emergency_stop','motor_lease']}

    def set_phase(self,phase,*,state=None,stamp=None,now=None,navigation_stopped=False):
        if phase not in PHASES:raise ValueError('Unknown resource task phase')
        with self.lock:
            if phase in ('grasp','place'):
                now=time.monotonic() if now is None else now
                if (state is None or len(state)!=6 or not all(math.isfinite(v) for v in state)
                        or stamp is None or not math.isfinite(stamp) or not math.isfinite(now) or not 0<=now-stamp<=.25
                        or navigation_stopped is not True or math.sqrt(sum(v*v for v in state[3:]))>.005):
                    raise ValueError('Fresh stationary base and stopped navigation required before manipulation')
                if self.jobs:raise RuntimeError('Wait for active inference to finish before manipulation')
            elif self.phase in ('grasp','place') and any(module=='arm' for owner,module in self.jobs):
                if phase not in ('failed','cancelled'):raise RuntimeError('Arm work must finish before navigation resumes')
            self.phase=phase

    def begin(self,module,owner):
        if module not in MODULES:raise ValueError('Unknown compute module')
        with self.lock:
            if not self.snapshot()['allowed'][module]:raise RuntimeError(f'{module} paused during {self.phase}')
            key=(owner,module);self.jobs[key]=self.jobs.get(key,0)+1

    def end(self,module,owner):
        if module not in MODULES:raise ValueError('Unknown compute module')
        with self.lock:
            key=(owner,module)
            if self.jobs.get(key,0)>1:self.jobs[key]-=1
            else:self.jobs.pop(key,None)

    def release(self,owner):
        with self.lock:
            self.jobs={key:n for key,n in self.jobs.items() if key[0]!=owner}

    @contextmanager
    def job(self,module):
        owner=('thread',threading.get_ident());self.begin(module,owner)
        try:yield
        finally:self.end(module,owner)

    def request(self,request,owner):
        if request=={'op':'resources'}:return {'resources':self.snapshot()}
        if set(request)=={'op','module','action'} and request['op']=='resource_job':
            if request['action']=='begin':self.begin(request['module'],owner)
            elif request['action']=='end':self.end(request['module'],owner)
            else:raise ValueError('Unknown resource job action')
            return {'resources':self.snapshot()}
        raise ValueError('Unknown resource request')

    def close(self):pass


class ResourceClient:
    def __init__(self,path):
        from navigation.hardware_io import JsonClient
        self.client=JsonClient(path,timeout=.5)
        try:self.snapshot()
        except BaseException:self.client.close();raise

    def snapshot(self):return self.client.request({'op':'resources'})['resources']

    @contextmanager
    def job(self,module):
        self.client.request({'op':'resource_job','module':module,'action':'begin'})
        try:yield
        finally:self.client.request({'op':'resource_job','module':module,'action':'end'})

    def close(self):self.client.close()


def session_resources():
    from navigation.hardware_io import SERVICE
    if not Path(SERVICE).exists():return ResourceAgent()
    try:return ResourceClient(SERVICE)
    except ValueError as error:
        if str(error)!='Unknown task operation':raise
        # Legacy service has no resource agent; keep its motor ownership undisturbed.
        return ResourceAgent()
