"""Frozen language inference to numerical navigation requests; simulation/reference adapter."""
from copy import deepcopy
import json
from pathlib import Path
import threading
import time

import numpy as np
import torch

from data.generators.generate_nimo_v2 import validate
from decision.evaluate_nimo_v5 import load_slm,guided_predict,FLOOR_MIX
from decision.nimo_v5_model import load_decision,decision_probs,digest
from navigation.core import vector,obstacles
from inference.rust_skills import RustSkills

ROOT=Path(__file__).resolve().parents[2]
FROZEN_LANGUAGE_PLAN=ROOT/'brain/evaluation_reports/nimo_v5_step4/plan.json'
DEFAULT_NAVIGATION_BUNDLE=ROOT/'navigation/runs/control_campaign_v4/candidate_bundle.json'


class LanguagePlanner:
    """SLM generates action tokens; optional existing fixed Decision guidance, not a new router."""
    def __init__(self, *, hybrid=False, plan_path=FROZEN_LANGUAGE_PLAN):
        self.plan=json.loads(Path(plan_path).read_text())
        if digest(self.plan['slm'])!=self.plan['slm_sha256']:raise ValueError('Frozen SLM identity mismatch')
        self.device=torch.device('cpu')
        self.model,self.codec,self.merges,self.specials,_=load_slm(Path(self.plan['slm']),self.device)
        self.decision=None
        self.hybrid=hybrid
        if hybrid:
            if self.plan['guidance']['floor_mix']!=FLOOR_MIX:raise ValueError('Decision fusion contract mismatch')
            if digest(self.plan['decision'])!=self.plan['decision_sha256']:raise ValueError('Frozen Decision identity mismatch')
            self.decision,_=load_decision(Path(self.plan['decision']),self.device)
        self.lock=threading.Lock()

    def predict(self,text,arm_available=False):
        if not isinstance(text,str) or not text.strip() or type(arm_available) is not bool:
            raise ValueError('Expected nonempty text and boolean arm state')
        rows=[{'text':text,'state':{'arm_available':arm_available}}]
        with self.lock:
            if self.decision is None:
                p=q=None;mode,alpha='skill',0.
            else:
                p,q=decision_probs(self.decision,rows,self.device,batch_size=1)
                mode,alpha=self.plan['guidance']['mode'],self.plan['guidance']['alpha']
            return guided_predict(self.model,rows,self.codec,self.merges,self.specials,self.device,
                                  p,q,mode=mode,alpha=alpha,batch_size=1)[0]


def validated_action(action,text,arm_available):
    if not isinstance(action,dict) or set(action)!={'skill','args'} or not isinstance(action['args'],dict):
        raise ValueError('Malformed action/EOS or unexpected action fields')
    validate({'text':text,'state':{'arm_available':arm_available},'target':action})
    return deepcopy(action)


def direct_stop(text):
    # Exact interrupt vocabulary only; negation/substrings never trigger this fast path.
    return isinstance(text,str) and text.strip().casefold().rstrip('.!') in ('stop','halt','emergency stop')


class LanguageNavigation:
    """SLM -> Rust Skills/Tools -> closed-loop numerical controller, simulation transport."""
    def __init__(self,planner,tasks,*,skills=None,mouth=None):
        self.planner,self.tasks=planner,tasks
        self.skills=RustSkills() if skills is None else skills
        self.mouth=mouth
        self.lock=threading.RLock()
        self.generation=0

    def cancel(self):
        with self.lock:
            self.generation+=1
            return self.tasks.cancel()

    def emergency_stop(self):
        with self.lock:
            self.generation+=1
            command=self.tasks.emergency_stop()
        if self.mouth is not None:self.mouth.stop()
        return command

    def clear_emergency_stop(self):
        with self.lock:self.tasks.clear_emergency_stop()

    def submit(self,text,state,circles,*,stamp,now=None,arm_available=False,perception_valid=False):
        started=time.monotonic()
        logical_now=started if now is None else now
        if direct_stop(text):
            self.emergency_stop()
            with self.lock:self.tasks.policy_steps=0
            return {'accepted':True,'route':'interrupt_direct','action':{'skill':'stop','args':{}},'status':'estop',
                    'execution':{'backend':'independent_stop'}}
        with self.lock:
            self.generation+=1
            ticket=self.generation
            self.tasks.cancel()  # A new request preempts old motion before potentially slow language inference.
            self.tasks.policy_steps=0
            if self.tasks.navigation.estop:
                return {'accepted':False,'route':'blocked','status':'estop_latched','action':None}
        action=execution=None
        try:
            if not isinstance(text,str) or not text.strip() or type(arm_available) is not bool:
                raise ValueError('Invalid command or robot capability state')
            logical_now,stamp=float(logical_now),float(stamp)
            state=vector(state,6,'request pose')
            circles=obstacles(circles)
            if perception_valid is not True or not np.isfinite([stamp,logical_now]).all() or not 0<=logical_now-stamp<=self.tasks.config.sensor_timeout:
                raise ValueError('Fresh metric perception/odometry required')
            action=self.planner.predict(text,arm_available)
            action=validated_action(action,text,arm_available)
            execution={'backend':'rust_skills','command':self.skills.dispatch(action,arm_available)}
            ready=logical_now+time.monotonic()-started
            with self.lock:
                if ticket!=self.generation or self.tasks.navigation.estop:
                    return {'accepted':False,'route':'slm','action':action,'status':'superseded'}
                command=execution['command']
                skill=command['kind']
                if skill=='stop':
                    self.tasks.emergency_stop();status='estop'
                    if self.mouth is not None:threading.Thread(target=self.mouth.stop,daemon=True).start()
                elif skill=='stay':
                    self.tasks.cancel();status='holding'
                elif skill=='no_action':
                    return {'accepted':False,'route':'slm','action':action,'status':'no_action','reason':command['reason'],'execution':execution}
                elif skill=='sound' and self.mouth is not None:
                    playback=self.mouth.play(command['file'][:-4])
                    return {'accepted':True,'route':'slm','action':action,'status':playback['status'],
                            'execution':execution,'playback':playback}
                elif skill not in ('move','turn'):
                    return {'accepted':False,'route':'slm','action':action,'status':'skill_not_connected','execution':execution}
                else:
                    if ready-stamp>self.tasks.config.sensor_timeout:
                        raise ValueError('Perception expired during language inference; refresh before execution')
                    if skill=='move':
                        self.tasks.move(command['distance_m'],state,circles,now=ready)
                    else:
                        self.tasks.turn(command['angle_rad'],state,circles,now=ready)
                    status='running'
                return {'accepted':True,'route':'slm','action':action,'status':status,'task':self.tasks.snapshot(),
                        'execution':execution,
                        'language_seconds':time.monotonic()-started}
        except (ValueError,RuntimeError,TypeError,KeyError) as error:
            with self.lock:
                if ticket==self.generation:self.tasks.cancel()
            return {'accepted':False,'route':'slm','action':action,'status':'rejected','error':str(error),'execution':execution}

    def command(self,*args,**kwargs):
        with self.lock:return self.tasks.command(*args,**kwargs)

    def submit_waypoint(self,goal,state,circles,*,stamp,now=None,planner=None):
        """Explicit operator route through Rust; not a new trained SLM intent."""
        started=time.monotonic();logical_now=started if now is None else now
        with self.lock:
            self.generation+=1;ticket=self.generation;self.tasks.cancel();self.tasks.policy_steps=0
            if self.tasks.navigation.estop:return {'accepted':False,'status':'estop_latched','route':'operator_waypoint'}
        try:
            logical_now,stamp=float(logical_now),float(stamp)
            state=vector(state,6,'waypoint pose');circles=obstacles(circles)
            if not np.isfinite([stamp,logical_now]).all() or not 0<=logical_now-stamp<=self.tasks.config.sensor_timeout:
                raise ValueError('Fresh waypoint feedback required')
            goal=vector(goal,2,'operator waypoint').tolist()
            command=self.skills.navigate_to(goal)
            waypoints=None if planner is None else self.tasks.plan_waypoints(command['goal'],state,circles,planner)
            ready=logical_now+time.monotonic()-started
            with self.lock:
                if ticket!=self.generation or self.tasks.navigation.estop:return {'accepted':False,'status':'superseded','route':'operator_waypoint'}
                if ready-stamp>self.tasks.config.sensor_timeout:raise ValueError('Feedback expired during route planning or Rust dispatch')
                task=self.tasks.navigate_to(command['goal'],state,circles,now=ready)
                if waypoints is not None and self.tasks.phase=='navigation':
                    self.tasks.navigation.set_route(waypoints,state[:2])
                return {'accepted':True,'status':'running','route':'operator_waypoint','task':task,
                        'execution':{'backend':'rust_skills','command':command}}
        except (ValueError,RuntimeError,TypeError,KeyError) as error:
            with self.lock:
                if ticket==self.generation:self.tasks.cancel()
            return {'accepted':False,'status':'rejected','route':'operator_waypoint','error':str(error)}
