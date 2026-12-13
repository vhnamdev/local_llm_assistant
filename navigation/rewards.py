"""Policy-specific USV reward equations mapped to NIMO surface clearance/body twist.

Source: path_following/environment.py, obstacle_avoidance/environment.py and
coordinator/integrated_training_environment.py in usv_multi_policy_rl.
Coefficients are retained; source metres become NIMO metres / 0.1. Angles,
normalized actions and patience in environment steps retain source semantics.
"""
from dataclasses import dataclass
import math

import numpy as np

from .core import vector, obstacles, rotation, scale_action, motor_limits

LEGACY = 'legacy_shared_v1'
POLICY = 'usv_policy_v1'
MOTOR = 'motor_arbitration_v1'
ANTICIPATORY = 'motor_anticipatory_v2'
WARM = 'motor_anticipatory_v3'
RECOVERY = 'motor_progress_recovery_v4'
PROFILES = (LEGACY, POLICY, MOTOR, ANTICIPATORY, WARM, RECOVERY)
LENGTH_SCALE = .1  # simulator mapping only, not hardware calibration


def predicted_risk(action, state, circles, cfg):
    """Training reward cue only: constant-velocity footprint risk, no command override."""
    state = vector(state, 6, 'risk state')
    circles = obstacles(circles)
    command = motor_limits(scale_action(action, cfg), state[3:], cfg)
    velocity = rotation(state[2]) @ command[:2]
    horizon = cfg.sensor_timeout + max(1., np.linalg.norm(command[:2]) / cfg.acceleration)
    risk = 0.
    for circle in circles:
        offset = circle[:2] - state[:2]
        relative = circle[3:] - velocity
        denom = float(relative @ relative)
        t = float(np.clip(-(offset @ relative) / denom, 0., horizon)) if denom > 1e-12 else 0.
        gap = np.linalg.norm(offset + t * relative) - circle[2] - cfg.robot_radius
        risk = max(risk, float(np.clip((cfg.margin + .12 - gap) / (cfg.margin + .12), 0., 1.)))
    return risk


@dataclass(frozen=True)
class RewardEvent:
    progress: float
    distance: float
    heading: float
    cte: float
    clearance: float
    obstacle_bearing: float
    speed: float
    action: np.ndarray
    waypoints_reached: int = 0
    success: bool = False
    collision: bool = False
    path: np.ndarray | None = None
    avoidance: np.ndarray | None = None
    authorities: np.ndarray | None = None
    mode: str = 'central'
    command_risk: float = 0.
    path_risk: float = 0.
    avoidance_risk: float = 0.

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.progress, self.distance, self.heading,
                                             self.cte, self.clearance, self.obstacle_bearing, self.speed)):
            raise ValueError('Reward measurements must be finite')
        if self.distance < 0 or self.speed < 0 or self.waypoints_reached < 0:
            raise ValueError('Distance/speed/waypoint count must be nonnegative')
        if (np.abs(vector(self.action, 3, 'reward action')) > 1.000001).any():
            raise ValueError('Reward action must be normalized body twist')
        if self.mode not in ('central', 'direct', 'blend'):
            raise ValueError('Invalid coordinator reward mode')
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (self.command_risk, self.path_risk, self.avoidance_risk)):
            raise ValueError('Predicted reward risks must be finite scores in [0,1]')


def finish(terms):
    reward = sum(v if name.endswith(('reward', 'bonus')) else -v for name, v in terms.items())
    if not math.isfinite(reward):
        raise FloatingPointError('Nonfinite reward')
    return float(reward), {**terms, 'total': float(reward)}


class RewardModel:
    def __init__(self, stage, profile=POLICY, *, enable_pf_recovery=True, enable_risk_oa=False):
        if stage not in ('pf', 'oa', 'coordinator') or profile not in PROFILES:
            raise ValueError('Unknown reward stage/profile')
        self.stage, self.profile = stage, profile
        self.enable_pf_recovery, self.enable_risk_oa = enable_pf_recovery, enable_risk_oa
        self.reset()

    def reset(self):
        self.stall_steps = self.recovery_steps = self.stop_steps = 0
        self.safe_stall_steps = 0

    def recovery_terms(self, e, progress):
        safe = e.command_risk < .1 and e.distance > .12
        stalled = safe and e.speed < .03 and progress < .01
        self.safe_stall_steps = self.safe_stall_steps + 1 if stalled else 0
        return {'safe_progress_reward': .5 * max(0.,progress) if safe else 0.,
                'recovery_stall_penalty': .3 if self.safe_stall_steps >= 10 else 0.}

    def compute(self, e):
        if self.profile == LEGACY:
            reward = (20. * e.progress - .02 - .03 * abs(e.cte) - .01 * float(np.square(e.action).sum())
                      - .1 * max(0., .5 - e.clearance) + 3. * e.waypoints_reached
                      + 20. * e.success - 50. * e.collision)
            return float(reward), {'legacy_reward': float(reward), 'total': float(reward)}
        progress, distance, cte = e.progress / LENGTH_SCALE, e.distance / LENGTH_SCALE, e.cte / LENGTH_SCALE
        # Source collision distance is 1m; NIMO clearance=0 is footprint contact.
        obstacle_distance = 1. + e.clearance / LENGTH_SCALE
        if self.stage == 'pf':
            return finish({'progress_reward': 2. * progress, 'cte_penalty': .1 * abs(cte),
                           'heading_penalty': .1 * abs(e.heading), 'step_penalty': .01,
                           'waypoint_reward': 10. * e.waypoints_reached, 'success_bonus': 50. * e.success})
        if self.stage == 'oa':
            terms = {'goal_progress_reward': 4. * progress,
                           'obstacle_turn_reward': .1 * max(0., 8. - obstacle_distance) / 8.
                           * max(0., 1. - abs(e.obstacle_bearing) / (.5 * np.pi)) * abs(float(e.action[2])),
                           'proximity_penalty': .5 * max(0., 5. - obstacle_distance) / 5.,
                           'goal_heading_penalty': .15 * abs(e.heading),
                           'action_penalty': .005 * float(np.square(e.action).sum()),
                           'step_penalty': .005, 'collision_penalty': 100. * e.collision,
                           'success_bonus': 200. * e.success}
            if self.profile in (ANTICIPATORY, WARM, RECOVERY):
                terms['command_prediction_penalty'] = (.5 if self.profile == RECOVERY else 1. if self.profile == WARM else 8.) * e.command_risk**2
                terms['extra_collision_penalty'] = (100. if self.profile in (WARM,RECOVERY) else 200.) * e.collision
                if self.profile in (WARM,RECOVERY):
                    terms['step_penalty'] = .02
                if self.profile == RECOVERY:
                    terms.update(self.recovery_terms(e,progress))
            return finish(terms)
        return self.coordinator(e, progress, distance, cte, obstacle_distance)

    def coordinator(self, e, progress, distance, cte, obstacle_distance):
        path = vector(e.path, 3, 'PF reward advice')
        avoidance = vector(e.avoidance, 3, 'OA reward advice')
        if max(np.abs(path).max(), np.abs(avoidance).max()) > 1.000001:
            raise ValueError('Expert reward advice must be normalized')
        weights = np.asarray(e.authorities, dtype=np.float64)
        if weights.shape != (3, 3) or not np.isfinite(weights).all() or (weights < 0).any() or not np.allclose(weights.sum(1), 1.):
            raise ValueError('Reward authorities must be three [PF,OA,STOP] probability rows')
        # Holonomic translation replaces source surge-only recovery authority.
        importance = np.abs(path[:2])
        importance = importance / importance.sum() if importance.sum() > 1e-9 else np.array([.5, .5])
        pf_translation = float(importance @ weights[:2, 0])
        stop_translation = float(importance @ weights[:2, 2])
        low_progress = abs(progress) < .01
        unfinished = distance > 2.
        safe = obstacle_distance > 4.5
        stall = obstacle_distance >= 3.5 and unfinished and e.speed / LENGTH_SCALE < .05 and low_progress
        self.stall_steps = self.stall_steps + 1 if stall else 0
        recovery = self.enable_pf_recovery and e.mode == 'central' and safe and unfinished and low_progress and pf_translation < .35
        self.recovery_steps = self.recovery_steps + 1 if recovery else 0
        stopped = e.mode == 'central' and safe and unfinished and low_progress and stop_translation > .35
        self.stop_steps = self.stop_steps + 1 if stopped else 0
        risk = float(np.clip((4. - obstacle_distance) / 3., 0., 1.))
        disagreement = abs(float(path[2] - avoidance[2]))
        pf_yaw = float(weights[2, 0])
        reference_active = e.mode == 'direct' and safe and progress > .01 and np.linalg.norm(path[:2]) > .2
        conflict = (2. * risk * np.clip(disagreement / 2., 0., 1.)
                    * np.clip((abs(avoidance[2]) - .5) / .5, 0., 1.)
                    * np.clip((pf_yaw - .5) / .5, 0., 1.)) if e.mode == 'blend' else 0.
        risk_oa = (.25 * risk * np.clip((disagreement - .5) / 1.5, 0., 1.)
                   * np.clip((abs(avoidance[2]) - .5) / .5, 0., 1.)
                   * np.clip((pf_yaw - .6) / .4, 0., 1.)) if self.enable_risk_oa and e.mode == 'central' else 0.
        terms = {'progress_reward': 6. * progress,
                       'distance_penalty': .05 * distance,
                       'tracking_penalty': .1 * (abs(e.heading) + abs(cte)),
                       'clearance_penalty': 20. * risk**2, 'step_penalty': .02,
                       'waypoint_reward': 40. * e.waypoints_reached, 'success_bonus': 200. * e.success,
                       'collision_penalty': 300. * e.collision,
                       'stall_penalty': .15 if self.stall_steps >= 10 else 0.,
                       'pf_reference_penalty': .1 * float(np.square(e.action - path).sum()) if reference_active else 0.,
                       'avoidance_conflict_penalty': float(conflict), 'risk_oa_penalty': float(risk_oa),
                       'pf_recovery_penalty': .05 * float(np.clip((.35 - pf_translation) / .35, 0., 1.)) if self.recovery_steps >= 10 else 0.,
                       # STOP can reach 1 in NIMO; source NONE was capped at .5.
                       'stop_authority_penalty': .05 * float(np.clip((stop_translation - .35) / .65, 0., 1.)) if self.stop_steps >= 10 else 0.}
        if self.profile == MOTOR and e.mode == 'central':
            # Soft arbitration targets shape learning, never replace a command at inference.
            terms['oa_alignment_penalty'] = .5 * risk * float(np.square(e.action - avoidance).mean())
            terms['pf_alignment_penalty'] = .1 * (1. - risk) * float(np.square(e.action - path).mean())
        if self.profile in (ANTICIPATORY, WARM, RECOVERY):
            terms['command_prediction_penalty'] = (.5 if self.profile == RECOVERY else 1. if self.profile == WARM else 8.) * e.command_risk**2
            if e.mode == 'central':
                # Prefer the less risky expert only when the forecast distinguishes them.
                terms['oa_alignment_penalty'] = 2. * max(0., e.path_risk - e.avoidance_risk) * float(np.square(e.action - avoidance).mean())
                pf_weight = 2. * max(0., e.avoidance_risk - e.path_risk) + .1 * (1. - max(e.path_risk, e.avoidance_risk))
                terms['pf_alignment_penalty'] = pf_weight * float(np.square(e.action - path).mean())
            if self.profile == RECOVERY:
                terms.update(self.recovery_terms(e,progress))
        return finish(terms)
