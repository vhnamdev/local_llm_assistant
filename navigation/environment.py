"""Bounded mecanum kinematics; headless simulation, not a calibrated robot model."""
import math

import numpy as np

from copy import deepcopy
from .core import Config, Route, vector, obstacles, rotation, observations, scale_action, fuse, protect, clearance, motor_limits
from .rewards import RewardModel, RewardEvent, MOTOR, LEGACY, ANTICIPATORY, WARM, RECOVERY, predicted_risk
from .core import coordinator_observation
from .control import execution_control
from .core import advance_kinematics


class NavigationEnvironment:
    def __init__(self, stage='pf', *, config=None, path_policy=None, avoidance_policy=None, max_steps=300, reward_profile=MOTOR, execution=None, runtime_config=None):
        if stage not in ('pf', 'oa', 'coordinator') or max_steps < 1:
            raise ValueError('Invalid stage/horizon')
        if stage == 'coordinator' and (path_policy is None or avoidance_policy is None):
            raise ValueError('Coordinator requires both frozen expert policies')
        self.stage, self.config = stage, config or Config()
        # Hardware runs policies on `config` but MPC/safety/kinematics on a runtime config (NavigationController).
        self.runtime = runtime_config or self.config
        self.execution = deepcopy(execution) if execution is not None else {'fusion':'axis','control':None}
        self.control = execution_control(self.execution)
        self.path_policy, self.avoidance_policy = path_policy, avoidance_policy
        self.max_steps = max_steps
        self.reward_model = RewardModel(stage, reward_profile)
        self.finished = True

    def reset(self, seed=42, *, route=None, circles=None, state=None):
        if self.control is not None and hasattr(self.control,'reset'):
            self.control.reset()
        rng = np.random.default_rng(seed)
        self.state = np.zeros(6) if state is None else vector(state, 6, 'initial state')
        if route is None:
            y = rng.uniform(-.6, .6)
            route = [[1.2, y], [2.4, rng.uniform(-.6, .6)]]
        self.route = Route(route, self.state[:2])
        if circles is None:
            circles = []
            if self.stage != 'pf':
                # Keep mandatory targets reachable instead of rewarding an impossible collision.
                for _ in range(100):
                    candidate = [rng.uniform(.6, 1.8), rng.uniform(-.8, .8), .15, 0., 0.]
                    anchors = np.vstack((self.state[:2], self.route.points))
                    gaps = np.linalg.norm(anchors - candidate[:2], axis=1) - candidate[2] - self.config.robot_radius
                    if (gaps > self.config.margin + self.config.waypoint_radius).all():
                        circles = [candidate]
                        break
                if not circles:
                    raise ValueError('Could not sample an obstacle clear of start/mandatory waypoints')
        self.circles = obstacles(circles)
        if clearance(self.state, self.circles, self.config) <= 0:
            raise ValueError('Initial robot overlaps an obstacle')
        self.route.advance(self.state[:2], self.runtime.waypoint_radius)
        self.steps, self.interventions = 0, 0
        self.reward_model.reset()
        self.minimum_clearance = clearance(self.state, self.circles, self.config)
        self.finished = self.route.complete
        self._advice = None
        return self.observe(), self.info()

    def observe(self):
        pf, oa = observations(self.state, self.route, self.circles, self.config)
        if self.stage == 'coordinator':
            path = vector(self.path_policy(pf), 3, 'path advice')
            avoidance = vector(self.avoidance_policy(oa), 3, 'avoidance advice')
            self._advice = path, avoidance
            return coordinator_observation(self.state, self.circles, self.config, oa, path, avoidance)
        return pf if self.stage == 'pf' else oa

    def step(self, action, *, navigation_action=None):
        if self.finished:
            raise ValueError('Reset required after terminal/truncated episode')
        previous_target = self.route.points[self.route.index].copy()
        previous_distance = np.linalg.norm(previous_target - self.state[:2])
        previous_velocity = self.state[3:].copy()
        weights = None
        reward_mode = 'central'
        if navigation_action is not None:
            action = vector(navigation_action, 3, 'ablation navigation action')
            weights = np.full((3, 3), 1. / 3.)
            reward_mode = 'direct'
        elif self.stage == 'coordinator':
            action, weights = fuse(action, *self._advice, mode=self.execution['fusion'])
        proposed = scale_action(action, self.config)
        control_info = {'status':'disabled'}
        if self.control is not None:
            proposed, control_info = self.control.refine(proposed,self.state,self.route,self.circles,self.runtime)
        if self.reward_model.profile == RECOVERY:
            applied = motor_limits(proposed,self.state[3:],self.config)
            action = applied / [self.config.max_speed,self.config.max_speed,self.config.max_yaw_rate]
        risks = {}
        if self.reward_model.profile in (ANTICIPATORY, WARM, RECOVERY):
            risks['command_risk'] = predicted_risk(action, self.state, self.circles, self.config)
            if self._advice is not None:
                risks['path_risk'], risks['avoidance_risk'] = [predicted_risk(a, self.state, self.circles, self.config) for a in self._advice]
        command, reason = protect(proposed, self.state, self.circles, self.runtime)
        self.interventions += reason != 'ok'
        next_state, next_circles, gap = advance_kinematics(self.state,command,self.circles,self.runtime)
        self.state[:], self.circles[:] = next_state, next_circles
        self.minimum_clearance = min(self.minimum_clearance, gap)
        collision = gap <= 0
        progress = previous_distance - np.linalg.norm(previous_target - self.state[:2])
        # Credit the target just acted on, not the next segment after a waypoint switch.
        _, target_cte, target_heading = self.route.geometry(self.state)
        target_heading = (target_heading + math.pi) % (2. * math.pi) - math.pi
        current_clearance = clearance(self.state, self.circles, self.config)
        obstacle_bearing = 0.
        if len(self.circles):
            nearest = np.argmin(np.linalg.norm(self.circles[:, :2] - self.state[:2], axis=1) - self.circles[:, 2])
            delta = self.circles[nearest, :2] - self.state[:2]
            obstacle_bearing = (math.atan2(delta[1], delta[0]) - self.state[2] + math.pi) % (2. * math.pi) - math.pi
        previous_index = self.route.index
        self.route.advance(self.state[:2], self.runtime.waypoint_radius)
        self.steps += 1
        success = self.route.complete and not collision
        terminated = bool(collision or success)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self.finished = terminated or truncated
        _, cte, _ = self.route.geometry(self.state)
        advice = self._advice
        if self.reward_model.profile == RECOVERY and advice is not None:
            advice = tuple(motor_limits(scale_action(a,self.config),previous_velocity,self.config) /
                           [self.config.max_speed,self.config.max_speed,self.config.max_yaw_rate] for a in advice)
        event = RewardEvent(progress=float(progress), distance=float(np.linalg.norm(previous_target - self.state[:2])),
                            heading=float(target_heading),
                            cte=float(cte if self.reward_model.profile == LEGACY else target_cte),
                            clearance=float(gap if self.reward_model.profile == LEGACY else current_clearance),
                            obstacle_bearing=obstacle_bearing, speed=float(np.linalg.norm(self.state[3:5])),
                            action=np.asarray(action), waypoints_reached=self.route.index - previous_index,
                            success=success, collision=bool(collision),
                            path=advice[0] if advice is not None else None,
                            avoidance=advice[1] if advice is not None else None,
                            authorities=weights, mode=reward_mode, **risks)
        reward, terms = self.reward_model.compute(event)
        info = self.info()
        info.update(collision=bool(collision), success=bool(success), safety_reason=reason,
                    command=command.tolist(), cte=float(cte), progress=float(progress),
                    reward_profile=self.reward_model.profile, reward_terms=terms,
                    reward_counters={'stall': self.reward_model.stall_steps, 'pf_recovery': self.reward_model.recovery_steps,
                                     'stop_authority': self.reward_model.stop_steps})
        if risks:
            info['reward_predictions'] = risks
        info['control'] = control_info
        return self.observe(), float(reward), terminated, truncated, info

    def info(self):
        return {'waypoint_index': self.route.index, 'steps': self.steps,
                'minimum_clearance': self.minimum_clearance, 'safety_interventions': self.interventions}
