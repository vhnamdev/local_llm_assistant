"""Numerical navigation-task adapter for simulation/integration; not a Rust Skills engine."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np

from .controller import NavigationController
from .core import Config, vector, obstacles, rotation, clearance, motor_limits, protect, body_gaps
from .sac import SAC
from .train import sha256


class MotionTasks:
    """Coarse RL+MPC navigation plus explicit pose completion for move/turn requests."""
    position_tolerance = .01
    yaw_tolerance = math.pi / 180

    def __init__(self, navigation, resources=None):
        if navigation.config.safety_mode != 'motor_only' or navigation.execution['control'] is None:
            raise ValueError('Motion integration requires explicit control and motor-only Safety')
        self.navigation = navigation
        self.resources = resources
        self.config = navigation.config
        self.goal = None
        self.status = 'idle'
        self.phase = 'idle'
        self.policy_steps = 0
        self.settled = 0

    def cancel(self):
        self.goal = None
        self.navigation.cancel()
        self.status = 'estop' if self.navigation.estop else 'cancelled'
        self.phase = 'idle'
        return np.zeros(3)

    def emergency_stop(self):
        self.cancel()
        self.navigation.emergency_stop()
        self.status = 'estop'
        return np.zeros(3)

    def clear_emergency_stop(self):
        self.navigation.clear_emergency_stop()
        self.status = 'idle'

    def _start(self, state, goal, circles, now, turn_angle=None, waypoints=None):
        if self.resources is not None and not self.resources.snapshot()['allowed']['navigation']:
            raise RuntimeError('Navigation paused during manipulation')
        if self.navigation.estop:
            raise ValueError('Emergency stop is latched; explicit clear is required')
        circles = obstacles(circles)
        target_state = np.r_[goal[:2],goal[2] if len(goal)>2 else state[2],0.,0.,0.]
        gap=clearance(target_state,circles,self.config)
        if gap <= self.config.margin+self.position_tolerance:
            i=int(np.argmin(np.linalg.norm(circles[:,:2]-goal[:2],axis=1)-circles[:,2]));offset=circles[i,:2]-state[:2]
            bearing=math.degrees(math.remainder(math.atan2(offset[1],offset[0])-state[2],2*math.pi))
            raise ValueError(f'Requested endpoint is blocked or lacks footprint clearance: nearest obstacle {gap:.2f} m '
                             f'from footprint at {bearing:+.0f} deg (left +), need > {self.config.margin+self.position_tolerance:.2f} m')
        if not math.isfinite(now):raise ValueError('Invalid task time')
        self.goal = vector(goal,3,'task pose goal')
        self.turn_angle = turn_angle
        self.last_yaw = state[2]
        self.rotation_progress = 0.
        self.best_distance, self.best_time = math.inf, now
        self.last_now = now
        self.entry_gap = min(0.,clearance(state,circles,self.config))
        self.rest = [state[:3].copy(),0.]  # where it stands still and for how long, counted over received samples
        self.pushed = []  # recent (measured pose, commanded travel) pairs, for the stall check
        self.status,self.phase = 'running','precision'
        self.policy_steps = self.settled = 0
        if turn_angle is None and np.linalg.norm(goal[:2]-state[:2]) > self.config.waypoint_radius:
            self.navigation.set_route([goal[:2]] if waypoints is None else waypoints,state[:2])
            self.phase = 'navigation'
        return self.snapshot()

    def move(self, distance_m, state, circles, *, now=None):
        self.cancel()
        if type(distance_m) not in (int,float) or not math.isfinite(distance_m) or not distance_m:
            raise ValueError('Move requires nonzero signed distance')
        state=vector(state,6,'task state')
        target=state[:2]+rotation(state[2])@np.array([distance_m,0.])
        return self._start(state,np.r_[target,state[2]],circles,time.monotonic() if now is None else float(now))

    def turn(self, angle_rad, state, circles, *, now=None):
        self.cancel()
        if type(angle_rad) not in (int,float) or not math.isfinite(angle_rad) or not 0 < abs(angle_rad) <= math.pi+1e-9:
            raise ValueError('Turn requires nonzero signed angle up to pi')
        state=vector(state,6,'task state')
        return self._start(state,np.r_[state[:2],state[2]+angle_rad],circles,
                           time.monotonic() if now is None else float(now),angle_rad)

    def navigate_to(self, goal, state, circles, *, now=None, planner=None):
        self.cancel()
        goal=vector(goal,2,'operator waypoint')
        if np.any(np.abs(goal)>5):raise ValueError('Waypoint outside 5m demo map')
        state=vector(state,6,'task state');circles=obstacles(circles)
        waypoints=None if planner is None else self.plan_waypoints(goal,state,circles,planner)
        return self._start(state,np.r_[goal,state[2]],circles,time.monotonic() if now is None else float(now),waypoints=waypoints)

    def plan_waypoints(self,goal,state,circles,planner):
        from .route_planner import RoutePlanner
        state=vector(state,6,'planner state');goal=vector(goal,2,'planner goal');circles=obstacles(circles)
        if (not isinstance(planner,RoutePlanner) or planner.radius<self.config.robot_radius
                or planner.margin<self.config.margin or np.any(circles[:,3:]!=0)):
            raise ValueError('Static-map planner must retain the controller footprint and margin')
        return planner.plan(state[:2],goal,circles)

    def snapshot(self):
        return {'status':self.status,'phase':self.phase,'goal':None if self.goal is None else self.goal.tolist(),
                'policy_steps':self.policy_steps,'position_tolerance_m':self.position_tolerance,
                'yaw_tolerance_rad':self.yaw_tolerance}

    def _precision(self, state, circles, position_error, yaw_error):
        cfg=self.config
        world=1.2*position_error
        speed=np.linalg.norm(world)
        if speed>cfg.max_speed:world*=cfg.max_speed/speed
        # Floor-measured wheel deadband: below ~0.02 m/s the base does not move; 4 mm/step stays inside tolerance.
        if 1e-9<speed<.04:world*=.04/speed
        if np.linalg.norm(position_error)<=self.position_tolerance:world[:]=0.
        yaw=0. if abs(yaw_error)<=self.yaw_tolerance else float(np.clip(1.5*yaw_error,-cfg.max_yaw_rate,cfg.max_yaw_rate))
        command=motor_limits(np.r_[rotation(state[2]).T@world,yaw],state[3:],cfg)
        # Task-control forecast before Safety: do not drive the final pose servo into a circle.
        velocity=rotation(state[2])@command[:2]
        horizon=cfg.dt+cfg.sensor_timeout+np.linalg.norm(state[3:5])/cfg.acceleration
        for circle in circles:
            offset=circle[:2]-state[:2]
            relative=circle[3:]-velocity
            denom=float(relative@relative)
            t=float(np.clip(-(offset@relative)/denom,0.,horizon)) if denom>1e-12 else 0.
            if body_gaps(offset+t*relative,state[2],circle[2],cfg) <= cfg.margin:
                return motor_limits(np.zeros(3),state[3:],cfg),'precision_blocked'
        return command,'precision'

    def command(self, state, circles, *, stamp, now=None, perception_valid=False, hold=False):
        """hold: something moves close by; stop at once (3 cm of drift on the floor) and wait, however long it takes."""
        if self.resources is not None and self.goal is not None and not self.navigation.estop:
            with self.resources.job('navigation'):
                return self._command(state,circles,stamp=stamp,now=now,perception_valid=perception_valid,hold=hold)
        return self._command(state,circles,stamp=stamp,now=now,perception_valid=perception_valid,hold=hold)

    def stalled(self, state, elapsed, distance=.25, angle=.4):
        """Commanded to travel but the measured pose stays put: NIMO pushes against something the LiDAR cannot see.
        Floor run 2026-12-25: 3 s at 0.16 m/s against a low object. state[3:] is the last command sent.
        0.15 m is only 0.3 s at 0.5 m/s, the lag of the pose itself: it stopped two runs that were moving."""
        speed,rate=float(np.linalg.norm(state[3:5])),abs(float(state[5]))
        if speed<.08 and rate<.15:  # below this RF2O and the motors have a dead band
            self.pushed=[];return False
        self.pushed.append((state[:3].copy(),speed*elapsed if speed>=.08 else 0.,rate*elapsed if rate>=.15 else 0.))
        while len(self.pushed)>2 and (sum(p[1] for p in self.pushed[1:])>=distance or sum(p[2] for p in self.pushed[1:])>=angle):self.pushed.pop(0)
        moved=np.linalg.norm(state[:2]-self.pushed[0][0][:2]);turned=abs(math.remainder(state[2]-self.pushed[0][0][2],2*math.pi))
        return bool((sum(p[1] for p in self.pushed)>=distance or sum(p[2] for p in self.pushed)>=angle) and moved<.2*distance and turned<.2*angle)

    def _command(self, state, circles, *, stamp, now=None, perception_valid=False, hold=False):
        if self.navigation.estop:return np.zeros(3),self.snapshot()
        if self.goal is None:return np.zeros(3),self.snapshot()
        try:
            now=time.monotonic() if now is None else float(now)
            stamp=float(stamp)
            if not math.isfinite(now) or now<self.last_now:raise ValueError('Task clock went backwards or is invalid')
            elapsed,self.last_now=min(now-self.last_now,.3),now
            if perception_valid is not True or not math.isfinite(stamp):
                return np.zeros(3),{**self.snapshot(),'reason':'stale_or_invalid_perception'}
            state=vector(state,6,'task feedback')
            circles=obstacles(circles)
            # started in contact (LiDAR points are inflated): leaving is allowed, getting closer is not
            gap=clearance(state,circles,self.config);self.entry_gap=min(0.,max(gap,self.entry_gap))
            if gap<=0 and gap<=self.entry_gap-(.015 if self.entry_gap<0 else 0.):
                self.cancel();self.status='collision'
                return np.zeros(3),self.snapshot()
            if self.stalled(state,elapsed):
                self.cancel();self.status='stuck'
                return np.zeros(3),self.snapshot()
            self.rotation_progress+=math.atan2(math.sin(state[2]-self.last_yaw),math.cos(state[2]-self.last_yaw))
            self.last_yaw=state[2]
            if hold and self.turn_angle is None:
                self.rest,self.best_time,self.settled=[state[:3].copy(),0.],now,0
                return np.zeros(3),{**self.snapshot(),'reason':'waiting_for_passer_by'}
            position_error=self.goal[:2]-state[:2]
            yaw_error=(self.turn_angle-self.rotation_progress) if self.turn_angle is not None else math.atan2(math.sin(self.goal[2]-state[2]),math.cos(self.goal[2]-state[2]))
            if np.linalg.norm(state[:2]-self.rest[0][:2])>.03 or abs(math.remainder(state[2]-self.rest[0][2],2*math.pi))>.1:self.rest=[state[:3].copy(),0.]
            self.rest[1]+=elapsed
            if self.rest[1]>=3.:  # not a time limit: it has not moved at all, so the caller must try another way
                # The last centimetres need commands below the motors' dead band: standing this close is arrival
                # (floor run 2026-12-25: 9 of 10 standstills were 0.2-5 cm and under 0.07 rad from the goal).
                close=np.linalg.norm(position_error)<=.05 and abs(yaw_error)<=.08
                self.cancel();self.status='complete' if close else 'no_progress'
                if close:self.phase='complete'
                return np.zeros(3),{**self.snapshot(),'stopped_short_m':float(np.linalg.norm(position_error))}
            reached=(np.linalg.norm(position_error)<=self.position_tolerance and abs(yaw_error)<=self.yaw_tolerance
                     and np.linalg.norm(state[3:5])<.015 and abs(state[5])<.03)
            self.settled=self.settled+1 if reached else 0
            if self.settled>=3:
                goal=self.goal.copy()
                self.cancel();self.status,self.phase='complete','complete'
                return np.zeros(3),{**self.snapshot(),'completed_goal':goal.tolist()}
            # No time limit on a motion, ever (owner decision 2026-12-25); only progress and safety checks may end it.
            # A goal that LiDAR later shows inside an obstacle cannot be reached: once no 2 cm of progress came in
            # 2 s, stop where we are (the MPC has already brought us as close as is safe) and report it. Only within
            # 0.6 m: farther away LiDAR circles grow with range and a narrow but open gap can look closed.
            distance=float(np.linalg.norm(position_error))
            if distance<self.best_distance-.02:
                self.best_distance,self.best_time=distance,now
            elif now-self.best_time>=2. and self.turn_angle is None and distance<.6 and \
                    clearance(np.r_[self.goal,0.,0.,0.],circles,self.config)<=self.config.margin+self.position_tolerance:
                self.cancel();self.status='goal_blocked'
                return np.zeros(3),{**self.snapshot(),'stopped_short_m':distance}
            if self.phase=='navigation' and np.linalg.norm(position_error)>self.config.waypoint_radius:
                command,info=self.navigation.command(state,circles,stamp=stamp,now=now,perception_valid=True,
                                                     heading_target=self.goal[2])
                self.policy_steps+=1
                if info['reason'] not in ('ok','motor_limited'):
                    self.cancel();self.status='controller_failed'
                return command,{**self.snapshot(),'navigation':info}
            if self.phase=='navigation':
                self.navigation.cancel()
                self.phase='precision'
            command,reason=self._precision(state,circles,position_error,yaw_error)
            command,motor_reason=protect(command,state,circles,self.config)
            return command,{**self.snapshot(),'reason':reason,'motor_reason':motor_reason,
                            'position_error_m':float(np.linalg.norm(position_error)),'yaw_error_rad':float(yaw_error)}
        except (ValueError,TypeError,RuntimeError) as error:
            self.cancel();self.status='invalid_feedback'
            return np.zeros(3),{**self.snapshot(),'error':str(error)}


def load_motion_bundle(path, *, resources=None):
    """Load frozen numerical controllers; no ROS2, Rust execution or actuator transport."""
    path=Path(path)
    bundle=json.loads(path.read_text())
    cfg=Config(**bundle['config'])
    execution=bundle['runtime_execution']
    if execution['control'] is None or execution['control'].get('kind')!='finite_shooting_mpc_v1':
        raise ValueError('Accepted navigation bundle must retain MPC')
    agents={}
    for name in ('pf','oa','coordinator'):
        item=bundle['components'][name]
        if sha256(item['path'])!=item['sha256']:raise ValueError(f'{name} checkpoint hash mismatch')
        agents[name]=SAC.load(item['path'],name,asdict(cfg),reward_profile=item['reward_profile'],execution=item['policy_execution'])
    for name in ('pf','oa'):
        if agents[name].execution!={'fusion':'axis','control':None}:raise ValueError('Expected frozen raw expert advice')
    if agents['coordinator'].execution['fusion']!=execution['fusion']:
        raise ValueError('Coordinator fusion mismatch')
    if agents['coordinator'].execution!=execution and bundle.get('explicit_control_transfer') is not True:
        raise ValueError('Unlabelled control transfer')
    navigation=NavigationController(agents['pf'].act,agents['oa'].act,agents['coordinator'].act,cfg,execution=execution)
    return MotionTasks(navigation,resources=resources),bundle
