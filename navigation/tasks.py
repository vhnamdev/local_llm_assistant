"""Numerical navigation-task adapter for simulation/integration; not a Rust Skills engine."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np

from .controller import NavigationController
from .core import Config, vector, obstacles, rotation, clearance, motor_limits, protect
from .sac import SAC
from .train import sha256


class MotionTasks:
    """Coarse RL+MPC navigation plus explicit pose completion for move/turn requests."""
    position_tolerance = .01
    yaw_tolerance = math.pi / 180

    def __init__(self, navigation, resources=None):
        mpc = navigation.execution['control'] is not None
        # Either MPC plans with motor-only Safety, or RL drives alone behind the predictive collision guard.
        if navigation.config.safety_mode != ('motor_only' if mpc else 'predictive'):
            raise ValueError('Motion integration requires MPC with motor-only Safety, or RL with predictive Safety')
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
        target_state = np.r_[goal[:2],0.,0.,0.,0.]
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
        self.deadline = now+self.config.task_timeout
        self.last_now = now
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
            if np.linalg.norm(offset+t*relative)-circle[2]-cfg.robot_radius <= cfg.margin:
                return motor_limits(np.zeros(3),state[3:],cfg),'precision_blocked'
        return command,'precision'

    def command(self, state, circles, *, stamp, now=None, perception_valid=False):
        if self.resources is not None and self.goal is not None and not self.navigation.estop:
            with self.resources.job('navigation'):
                return self._command(state,circles,stamp=stamp,now=now,perception_valid=perception_valid)
        return self._command(state,circles,stamp=stamp,now=now,perception_valid=perception_valid)

    def _command(self, state, circles, *, stamp, now=None, perception_valid=False):
        if self.navigation.estop:return np.zeros(3),self.snapshot()
        if self.goal is None:return np.zeros(3),self.snapshot()
        try:
            now=time.monotonic() if now is None else float(now)
            stamp=float(stamp)
            if not math.isfinite(now) or now<self.last_now:raise ValueError('Task clock went backwards or is invalid')
            self.last_now=now
            if perception_valid is not True or not math.isfinite(stamp):
                return np.zeros(3),{**self.snapshot(),'reason':'stale_or_invalid_perception'}
            state=vector(state,6,'task feedback')
            circles=obstacles(circles)
            if clearance(state,circles,self.config)<=0:
                self.cancel();self.status='collision'
                return np.zeros(3),self.snapshot()
            self.rotation_progress+=math.atan2(math.sin(state[2]-self.last_yaw),math.cos(state[2]-self.last_yaw))
            self.last_yaw=state[2]
            position_error=self.goal[:2]-state[:2]
            yaw_error=(self.turn_angle-self.rotation_progress) if self.turn_angle is not None else math.atan2(math.sin(self.goal[2]-state[2]),math.cos(self.goal[2]-state[2]))
            reached=(np.linalg.norm(position_error)<=self.position_tolerance and abs(yaw_error)<=self.yaw_tolerance
                     and np.linalg.norm(state[3:5])<.015 and abs(state[5])<.03)
            self.settled=self.settled+1 if reached else 0
            if self.settled>=3:
                goal=self.goal.copy()
                self.cancel();self.status,self.phase='complete','complete'
                return np.zeros(3),{**self.snapshot(),'completed_goal':goal.tolist()}
            if self.phase=='navigation' and np.linalg.norm(position_error)>self.config.waypoint_radius:
                command,info=self.navigation.command(state,circles,stamp=stamp,now=now,perception_valid=True,
                                                     heading_target=self.goal[2])
                self.policy_steps+=1
                # collision_guard only brakes this step (RL alone has no MPC to replan); the task timeout ends a standoff
                if info['reason'] not in ('ok','motor_limited','collision_guard'):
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


# RL (PF/OA/Coordinator on LiDAR free sectors, 1 m/s) drives alone behind predictive Safety; no MPC.
DEFAULT_BUNDLE=Path(__file__).parent/'runs/side_choice_fast_v1/rl_shield_bundle.json'


def load_motion_bundle(path, *, resources=None):
    """Load frozen numerical controllers; no ROS2, Rust execution or actuator transport."""
    path=Path(path)
    bundle=json.loads(path.read_text())
    cfg=Config(**bundle['config'])
    runtime=Config(**bundle.get('runtime_config',bundle['config']))  # policies see cfg; control/safety use runtime
    execution=bundle['runtime_execution']
    if execution['control'] is not None and execution['control'].get('kind')!='finite_shooting_mpc_v1':
        raise ValueError('Navigation bundle control must be MPC or none')
    agents={}
    for name in ('pf','oa','coordinator'):
        item=bundle['components'][name]
        checkpoint=path.parent/item['path']  # relative paths resolve beside the bundle (same on workstation and Pi)
        if sha256(checkpoint)!=item['sha256']:raise ValueError(f'{name} checkpoint hash mismatch')
        agents[name]=SAC.load(checkpoint,name,asdict(cfg),reward_profile=item['reward_profile'],execution=item['policy_execution'])
    for name in ('pf','oa'):
        if agents[name].execution!={'fusion':'axis','control':None}:raise ValueError('Expected frozen raw expert advice')
    if agents['coordinator'].execution['fusion']!=execution['fusion']:
        raise ValueError('Coordinator fusion mismatch')
    if agents['coordinator'].execution!=execution and bundle.get('explicit_control_transfer') is not True:
        raise ValueError('Unlabelled control transfer')
    navigation=NavigationController(agents['pf'].act,agents['oa'].act,agents['coordinator'].act,runtime,execution=execution,policy_config=cfg)
    return MotionTasks(navigation,resources=resources),bundle
