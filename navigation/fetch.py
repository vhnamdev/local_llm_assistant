"""Simulation/research mission state; explicit operator v1, not a new SLM skill."""
import math
import numpy as np
from .core import vector,rotation


class FetchMission:
    hardware_ready=False

    def __init__(self,request,return_pose,search_points,*,now,base_height_m,timeout=180.,sensor_timeout=.25,approach_only=False,resources=None):
        if not isinstance(request,dict) or set(request)!={'schema','object','color'} or request['schema']!='nimo.fetch.operator.v1':
            raise ValueError('Expected versioned operator fetch request; frozen SLM schema is unchanged')
        if request['object'] not in ('box','block','ball','cup','toy') or request['color'] not in ('yellow','red','blue','green'):
            raise ValueError('Unsupported operator target')
        if not np.isfinite([now,timeout,sensor_timeout]).all() or timeout<=0 or not 0<sensor_timeout<=.25:
            raise ValueError('Invalid mission time limits')
        if type(approach_only) is not bool:raise ValueError('Approach-only mode must be boolean')
        self.approach_only=approach_only
        self.request=request.copy();self.return_pose=vector(return_pose,3,'return pose')
        if not math.isfinite(base_height_m):raise ValueError('Explicit world-to-base height required')
        self.base_height_m=base_height_m
        points=np.asarray(search_points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=2 or len(points)==0 or not np.isfinite(points).all():raise ValueError('Expected ordered metric search points')
        self.search_points=points.copy();self.index=0;self.phase='search';self.target=None
        self.deadline=now+timeout;self.sensor_timeout=sensor_timeout;self.last_now=now;self.history=['search'];self.approach=None
        self.resources=resources
        if resources is not None:resources.set_phase('search')

    def _transition(self,phase,**feedback):
        if self.resources is not None:self.resources.set_phase(phase,**feedback)
        self.phase=phase;self.history.append(phase)

    def check(self,now):
        if not math.isfinite(now) or now<self.last_now:raise ValueError('Invalid/reversed mission clock')
        self.last_now=now
        if self.phase in ('cancelled','failed'):raise ValueError('Mission cancelled or failed')
        if now>self.deadline and self.phase not in ('complete','cancelled','failed'):
            self._transition('failed');raise ValueError('Fetch mission deadline exceeded')

    def feedback(self,state,*,stamp,now):
        self.check(now);state=vector(state,6,'mission feedback')
        if not math.isfinite(stamp) or not 0<=now-stamp<=self.sensor_timeout:raise ValueError('Fresh feedback required')
        return state

    def next_goal(self):
        if self.phase=='search':return self.search_points[self.index].copy()
        if self.phase=='approach':return self.approach.copy()
        if self.phase=='return':return self.return_pose[:2].copy()
        raise ValueError('Current phase must not drive the base')

    def detect(self,observation,*,state,stamp,now,standoff=.2):
        state=self.feedback(state,stamp=stamp,now=now)
        if self.phase!='search':raise ValueError('Detection belongs to search phase')
        if not isinstance(observation,dict) or set(observation)!={'object','color','world_xyz','stamp'}:raise ValueError('Expected grounded target observation')
        if not isinstance(observation['stamp'],(int,float)) or not math.isfinite(observation['stamp']) or not 0<=now-observation['stamp']<=self.sensor_timeout:
            raise ValueError('Target observation expired')
        target=vector(observation['world_xyz'],3,'grounded world position')
        if (observation['object'],observation['color'])!=(self.request['object'],self.request['color']):return False
        if not math.isfinite(standoff) or standoff<=0:raise ValueError('Invalid approach standoff')
        delta=target[:2]-state[:2];distance=np.linalg.norm(delta)
        if distance<=standoff:raise ValueError('Target too close for the provisional approach model')
        self.target=target;self.approach=target[:2]-standoff*delta/distance;self._transition('approach');return True

    def arrived(self,state,*,stamp,now,navigation_stopped=False):
        state=self.feedback(state,stamp=stamp,now=now)
        if np.linalg.norm(state[:2]-self.next_goal())>.011 or np.linalg.norm(state[3:])>.005:
            raise ValueError('Base must arrive and settle before advancing mission')
        if self.phase=='return' and abs(math.atan2(math.sin(state[2]-self.return_pose[2]),math.cos(state[2]-self.return_pose[2])))>math.pi/180:
            raise ValueError('Return heading must settle before delivery')
        if self.phase=='search':
            self.index+=1
            if self.index>=len(self.search_points):self._transition('failed')
        elif self.phase=='approach':self._transition('verify_target' if self.approach_only else 'grasp',state=state,stamp=stamp,now=now,navigation_stopped=navigation_stopped)
        elif self.phase=='return':self._transition('place',state=state,stamp=stamp,now=now,navigation_stopped=navigation_stopped)

    def target_in_base(self,state,*,observation,stamp,now):
        state=self.feedback(state,stamp=stamp,now=now)
        if self.phase not in ('grasp','verify_target') or np.linalg.norm(state[3:])>.005:raise ValueError('Stationary target verification phase required')
        if (not isinstance(observation,dict) or set(observation)!={'object','color','world_xyz','stamp'}
                or (observation['object'],observation['color'])!=(self.request['object'],self.request['color'])
                or not isinstance(observation['stamp'],(int,float)) or not math.isfinite(observation['stamp'])
                or not 0<=now-observation['stamp']<=self.sensor_timeout):raise ValueError('Fresh matching target required before grasp')
        measured=vector(observation['world_xyz'],3,'refreshed target')
        if np.linalg.norm(measured-self.target)>.03:raise ValueError('Target moved; approach must be replanned')
        self.target=measured
        xy=rotation(state[2]).T@(self.target[:2]-state[:2])
        return np.r_[xy,self.target[2]-self.base_height_m]

    def verify_target(self,observation,*,state,stamp,now):
        if not self.approach_only or self.phase!='verify_target':raise ValueError('Approach-only target verification required')
        state=self.feedback(state,stamp=stamp,now=now)
        if np.linalg.norm(state[:2]-self.approach)>.011:raise ValueError('Base left the approach position')
        target=self.target_in_base(state,observation=observation,stamp=stamp,now=now)
        self._transition('complete')
        return {'object':self.request['object'],'color':self.request['color'],'target_base_xyz':target.tolist(),
                'stamp':observation['stamp'],'manipulation_performed':False}

    def grasp_result(self,*,held,stowed,now):
        self.check(now)
        if self.phase!='grasp' or type(held) is not bool or type(stowed) is not bool:raise ValueError('Expected explicit grasp/stow verification')
        self._transition('return' if held and stowed else 'failed')

    def place_result(self,*,released,delivery_verified,now):
        self.check(now)
        if self.phase!='place' or type(released) is not bool or type(delivery_verified) is not bool:raise ValueError('Expected explicit delivery verification')
        self._transition('complete' if released and delivery_verified else 'failed')

    def cancel(self):
        if self.phase!='complete':self._transition('cancelled')
