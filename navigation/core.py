"""Body-velocity contracts, waypoint geometry and simulation-only safety scales."""
from dataclasses import dataclass
import math

import numpy as np


def vector(value, size, name):
    out = np.asarray(value, dtype=np.float64)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ValueError(f'{name} must be a finite {size}-vector')
    return out.copy()


@dataclass(frozen=True)
class Config:
    # shortcut: uncalibrated simulator values, measure footprint/braking/latency before hardware integration.
    dt: float = .1
    max_speed: float = .3
    max_yaw_rate: float = .8
    acceleration: float = .4
    yaw_acceleration: float = 1.6
    robot_radius: float = .2
    margin: float = .08
    waypoint_radius: float = .12
    sensor_timeout: float = .25
    sensor_range: float = 5.
    task_timeout: float = 30.
    safety_mode: str = 'motor_only'
    # (half_length, half_width) of a rectangular body; None keeps the circle of robot_radius.
    half_extents: tuple | None = None

    def __post_init__(self):
        if self.safety_mode not in ('motor_only', 'predictive'):
            raise ValueError('Invalid safety mode')
        if not all(math.isfinite(v) and v > 0 for k, v in self.__dict__.items() if k not in ('safety_mode', 'half_extents')):
            raise ValueError('All simulation scales must be finite and positive')
        if self.half_extents is not None:
            h = tuple(float(v) for v in self.half_extents)
            # the circle radius stays the conservative bound used by planners and policies
            if len(h) != 2 or not all(math.isfinite(v) and v > 0 for v in h) or math.hypot(*h) > self.robot_radius + 1e-9:
                raise ValueError('half_extents must be two positive lengths inside robot_radius')
            object.__setattr__(self, 'half_extents', h)


def obstacles(value):
    """World-frame circles: [x_m,y_m,radius_m,vx_mps,vy_mps]. Empty means observed clear."""
    out = np.asarray(value, dtype=np.float64)
    if out.shape == (0,):
        out = out.reshape(0, 5)
    if out.ndim != 2 or out.shape[1] != 5 or not np.isfinite(out).all() or (out[:, 2] <= 0).any():
        raise ValueError('Obstacles must be finite Nx5 circles with positive radii')
    return out.copy()


def rotation(yaw):
    return np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])


def bounded_velocity(command, cfg):
    out = vector(command, 3, 'body velocity')
    speed = np.linalg.norm(out[:2])
    if speed > cfg.max_speed:
        out[:2] *= cfg.max_speed / speed
    out[2] = np.clip(out[2], -cfg.max_yaw_rate, cfg.max_yaw_rate)
    return out


def scale_action(action, cfg):
    action = vector(action, 3, 'normalized action')
    if (np.abs(action) > 1.000001).any():
        raise ValueError('Normalized actions must be in [-1,1]')
    return bounded_velocity(action * [cfg.max_speed, cfg.max_speed, cfg.max_yaw_rate], cfg)


def body_gaps(offsets, yaw, radii, cfg):
    """Gap between obstacle circles (world offsets from the body centre) and the footprint at heading `yaw`."""
    offsets = np.asarray(offsets, float)
    if cfg.half_extents is None:
        return np.linalg.norm(offsets, axis=-1) - radii - cfg.robot_radius
    c, s = np.cos(yaw), np.sin(yaw)  # yaw broadcasts over offsets[..., 0]
    local = np.stack((c * offsets[..., 0] + s * offsets[..., 1], -s * offsets[..., 0] + c * offsets[..., 1]), axis=-1)
    q = np.abs(local) - np.asarray(cfg.half_extents, float)
    # signed distance to the rectangle: outside part plus (negative) inside depth
    return np.linalg.norm(np.maximum(q, 0.), axis=-1) + np.minimum(q.max(axis=-1), 0.) - radii


def clearance(state, circles, cfg):
    return float(np.min(body_gaps(circles[:, :2] - state[:2], state[2], circles[:, 2], cfg))) if len(circles) else cfg.sensor_range


def advance_kinematics(state, command, circles, cfg):
    """Shared simulator physics; caller supplies the already motor-limited velocity."""
    state = vector(state, 6, 'simulation state')
    command = vector(command, 3, 'applied velocity')
    circles = obstacles(circles)
    previous_position = state[:2].copy()
    previous_obstacles = circles[:, :2].copy()
    state[:2] += (rotation(state[2]) @ command[:2]) * cfg.dt
    state[2] = (state[2] + command[2] * cfg.dt + math.pi) % (2 * math.pi) - math.pi
    state[3:] = command
    circles[:, :2] += circles[:, 3:] * cfg.dt
    gap = clearance(state, circles, cfg)
    for old, new, circle in zip(previous_obstacles, circles[:, :2], circles):
        offset = old - previous_position
        delta = new - state[:2] - offset
        denom = delta @ delta
        t = np.clip(-(offset @ delta) / denom, 0., 1.) if denom > 1e-12 else 0.
        gap = min(gap, float(body_gaps(offset + t * delta, state[2], circle[2], cfg)))
    return state, circles, float(gap)


class Route:
    """Ordered mandatory waypoints; being near a later waypoint never skips the active one."""
    def __init__(self, points, start):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all():
            raise ValueError('Route must contain finite Nx2 waypoints')
        self.points = points.copy()
        self.start = vector(start, 2, 'route start')
        self.index = 0

    @property
    def complete(self):
        return self.index == len(self.points)

    def advance(self, position, radius):
        while not self.complete and np.linalg.norm(self.points[self.index] - position) <= radius:
            self.index += 1

    def geometry(self, state):
        target = self.points[min(self.index, len(self.points) - 1)]
        start = self.start if self.index == 0 else self.points[min(self.index - 1, len(self.points) - 1)]
        delta = target - state[:2]
        segment = target - start
        length = np.linalg.norm(segment)
        relative = state[:2] - start
        cte = (segment[0] * relative[1] - segment[1] * relative[0]) / length if length > 1e-9 else 0.
        heading = math.atan2(delta[1], delta[0]) - state[2]
        return rotation(state[2]).T @ delta, cte, heading


def observations(state, route, circles, cfg):
    state = vector(state, 6, 'pose/body velocity')
    circles = obstacles(circles)
    delta, cte, heading = route.geometry(state)
    pf = np.array([delta[0] / cfg.sensor_range, delta[1] / cfg.sensor_range, cte,
                   math.sin(heading), math.cos(heading), state[3] / cfg.max_speed,
                   state[4] / cfg.max_speed, state[5] / cfg.max_yaw_rate,
                   route.index / len(route.points)], dtype=np.float32)
    nearest = np.zeros((3, 5), dtype=np.float32)
    nearest[:, 0] = 1.  # no-return sentinel at normalized sensor range
    if len(circles):
        order = np.argsort(np.linalg.norm(circles[:, :2] - state[:2], axis=1) - circles[:, 2])[:3]
        for i, circle in enumerate(circles[order]):
            nearest[i, :2] = (rotation(state[2]).T @ (circle[:2] - state[:2])) / cfg.sensor_range
            nearest[i, 2:4] = (rotation(state[2]).T @ circle[3:] - state[3:5]) / cfg.max_speed
            nearest[i, 4] = circle[2] / cfg.sensor_range
    return pf, np.concatenate((pf, nearest.ravel()))


COORDINATOR_SCHEMA = 'oa_advice_environment_v2'
COORDINATOR_DIM = 47


def coordinator_observation(state, circles, cfg, oa_observation, path, avoidance):
    """OA24 + advice6 + three [present,gap,closing,TTC,braking reserve] + braking2."""
    state = vector(state, 6, 'pose/body velocity')
    circles = obstacles(circles)
    horizon = cfg.sensor_range / cfg.max_speed
    speed = np.linalg.norm(state[3:5])
    stopping_distance = speed * cfg.sensor_timeout + speed ** 2 / (2 * cfg.acceleration)
    features = np.tile([0., 1., 0., 1., 1.], (3, 1))
    if len(circles):
        offsets = circles[:, :2] - state[:2]
        order = np.argsort(np.linalg.norm(offsets, axis=1) - circles[:, 2])[:3]
        for i, index in enumerate(order):
            offset = offsets[index]
            relative = circles[index, 3:] - rotation(state[2]) @ state[3:5]
            distance = np.linalg.norm(offset)
            radius = circles[index, 2] + cfg.robot_radius
            gap = distance - radius
            closing = -float(offset @ relative) / max(distance, 1e-9)
            a = float(relative @ relative)
            b = float(offset @ relative)
            discriminant = b * b - a * (distance ** 2 - radius ** 2)
            ttc = horizon
            if gap <= 0:
                ttc = 0.
            elif a > 1e-12 and b < 0 and discriminant >= 0:
                ttc = (-b - math.sqrt(discriminant)) / a
            # Radial closing is a cue, not a guarantee that a moving obstacle can be stopped.
            approach = max(closing, 0.)
            reserve = gap - cfg.margin - approach * cfg.sensor_timeout - approach ** 2 / (2 * cfg.acceleration)
            features[i] = [1., gap / cfg.sensor_range, closing / cfg.max_speed,
                           ttc / horizon, reserve / cfg.sensor_range]
    braking = [stopping_distance / cfg.sensor_range, speed / cfg.acceleration / horizon]
    return np.concatenate((vector(oa_observation, 24, 'OA observation'),
                           vector(path, 3, 'PF advice'), vector(avoidance, 3, 'OA advice'),
                           np.clip(features, -1., 1.).ravel(), np.clip(braking, 0., 1.))).astype(np.float32)


def fuse(authority, path, avoidance, mode='axis'):
    """Raw9 = independent [PF,OA,STOP] logits for vx,vy,wz; no residual branch."""
    logits = vector(authority, 9, 'coordinator authority').reshape(3, 3)
    if (np.abs(logits) > 1.000001).any():
        raise ValueError('Coordinator action must be in [-1,1]')
    for value in (path, avoidance):
        if (np.abs(vector(value, 3, 'expert advice')) > 1.000001).any():
            raise ValueError('Expert advice must be normalized')
    if mode == 'whole':
        # Same nine-score actor; aggregate expert votes, then execute one complete proposal.
        index = int(np.argmax(logits.mean(axis=0)))
        weights = np.tile(np.eye(3)[index], (3, 1))
        return (vector(path,3,'PF advice') if index == 0 else vector(avoidance,3,'OA advice') if index == 1 else np.zeros(3)), weights
    if mode != 'axis':
        raise ValueError('Unknown authority mode')
    logits = 3. * (logits - logits.max(axis=1, keepdims=True))
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights[:, 0] * path + weights[:, 1] * avoidance, weights


def motor_limits(command, current_velocity, cfg):
    """Deterministic motor-command limits only; no policy, map or obstacle input."""
    current_velocity = vector(current_velocity, 3, 'current body velocity')
    command = bounded_velocity(command, cfg)
    delta = command[:2] - current_velocity[:2]
    length = np.linalg.norm(delta)
    if length > cfg.acceleration * cfg.dt:
        command[:2] = current_velocity[:2] + delta * cfg.acceleration * cfg.dt / length
    command[2] = np.clip(command[2], current_velocity[2] - cfg.yaw_acceleration * cfg.dt, current_velocity[2] + cfg.yaw_acceleration * cfg.dt)
    return bounded_velocity(command, cfg)


def protect(command, state, circles, cfg):
    """Default motor-only gate; predictive mode exists solely for historical replay."""
    state = vector(state, 6, 'pose/body velocity')
    proposed = vector(command, 3, 'body velocity')
    command = motor_limits(proposed, state[3:], cfg)
    if cfg.safety_mode == 'motor_only':
        return command, 'motor_limited' if not np.allclose(command, proposed) else 'ok'
    circles = obstacles(circles)
    horizon = cfg.dt + cfg.sensor_timeout + max(np.linalg.norm(state[3:5]), np.linalg.norm(command[:2])) / cfg.acceleration
    velocity = rotation(state[2]) @ command[:2]
    for circle in circles:
        offset = circle[:2] - state[:2]
        relative = circle[3:] - velocity
        denom = float(relative @ relative)
        t = float(np.clip(-(offset @ relative) / denom, 0., horizon)) if denom > 1e-12 else 0.
        gap = body_gaps(offset + t * relative, state[2], circle[2], cfg)
        if gap <= cfg.margin:
            return np.zeros(3), 'collision_guard'
    return command, 'ok'
