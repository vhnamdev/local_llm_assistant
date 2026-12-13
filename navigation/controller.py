"""Offline controller seam; emits body velocities only, never writes actuators."""
import time
import math
from copy import deepcopy

import numpy as np

from .core import Config, Route, vector, obstacles, observations, fuse, scale_action, protect
from .core import coordinator_observation
from .control import execution_control


class NavigationController:
    def __init__(self, path_policy, avoidance_policy, coordinator, config=None, *, execution=None, policy_config=None):
        self.path_policy = path_policy
        self.avoidance_policy = avoidance_policy
        self.coordinator = coordinator
        self.config = config or Config()
        self.policy_config = policy_config or self.config
        self.execution = deepcopy(execution) if execution is not None else {'fusion':'axis','control':None}
        self.control = execution_control(self.execution)
        self.route = None
        self.estop = False

    def set_route(self, waypoints, start):
        if self.control is not None and hasattr(self.control,'reset'):
            self.control.reset()
        self.route = Route(waypoints, start)
        self.deadline = time.monotonic() + self.config.task_timeout

    def cancel(self):
        self.route = None
        if self.control is not None and hasattr(self.control,'reset'):
            self.control.reset()
        return np.zeros(3)

    def emergency_stop(self):
        self.estop = True
        return self.cancel()

    def clear_emergency_stop(self):
        self.estop = False  # a new route must still be explicitly supplied

    def command(self, state, circles, *, stamp, now=None, perception_valid=False, heading_target=None):
        started = time.monotonic()
        if self.estop or self.route is None:
            return np.zeros(3), {'reason': 'estop' if self.estop else 'idle'}
        if started >= self.deadline:
            return self.cancel(), {'reason': 'task_timeout'}
        try:
            now = started if now is None else float(now)
            stamp = float(stamp)
            if not np.isfinite([stamp, now]).all() or not 0 <= now - stamp <= self.config.sensor_timeout or perception_valid is not True:
                return np.zeros(3), {'reason': 'stale_or_invalid_perception'}
            state = vector(state, 6, 'state')
            circles = obstacles(circles)
            route = self.route
            route.advance(state[:2], self.config.waypoint_radius)
            if route.complete:
                return np.zeros(3), {'reason': 'complete'}
            pf_obs, oa_obs = observations(state, route, circles, self.policy_config)
            pf = vector(self.path_policy(pf_obs), 3, 'PF output')
            oa = vector(self.avoidance_policy(oa_obs), 3, 'OA output')
            authority = self.coordinator(coordinator_observation(state, circles, self.policy_config, oa_obs, pf, oa))
            proposed, weights = fuse(authority, pf, oa, mode=self.execution['fusion'])
            proposed = scale_action(proposed,self.policy_config)
            if heading_target is not None:
                heading_target=float(heading_target)
                if not math.isfinite(heading_target):raise ValueError('Invalid task heading target')
                error=math.atan2(math.sin(heading_target-state[2]),math.cos(heading_target-state[2]))
                proposed[2]=np.clip(1.5*error,-self.config.max_yaw_rate,self.config.max_yaw_rate)
            control_info = {'status':'disabled'}
            if self.control is not None:
                proposed, control_info = self.control.refine(proposed,state,route,circles,self.config)
            if self.estop or self.route is not route:
                return np.zeros(3), {'reason': 'cancelled_during_inference'}
            finished = time.monotonic()
            if finished >= self.deadline:
                return self.cancel(), {'reason': 'task_timeout'}
            if now + finished - started - stamp > self.config.sensor_timeout:
                return np.zeros(3), {'reason': 'inference_deadline'}
            command, reason = protect(proposed, state, circles, self.config)
            return command, {'reason': reason, 'waypoint_index': route.index,
                             'path': pf.tolist(), 'avoidance': oa.tolist(), 'authority': weights.tolist(),
                             'control':control_info, 'heading_target':heading_target}
        except (ValueError, RuntimeError, TypeError) as error:
            return np.zeros(3), {'reason': 'invalid_policy_or_state', 'error': str(error)}
