"""Finite-shooting receding-horizon control, separate from motor-only Safety."""
from dataclasses import dataclass, asdict
import math

import numpy as np

from .core import vector, obstacles, rotation, bounded_velocity, motor_limits, body_gaps


@dataclass
class VelocityPID:
    """Body-velocity feedback seam; wheel RPM/actuator calibration is still external."""
    kp: float = .5
    ki: float = .1
    kd: float = 0.

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in (self.kp,self.ki,self.kd)):
            raise ValueError('PID gains must be finite and nonnegative')
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)
        self.previous = None

    def contract(self):
        return {'kind':'body_velocity_pid_v1','kp':self.kp,'ki':self.ki,'kd':self.kd}

    def refine(self, reference, state, route, circles, cfg):
        reference = bounded_velocity(reference,cfg)
        state = vector(state,6,'PID state')
        error = reference-state[3:]
        derivative = np.zeros(3) if self.previous is None else (error-self.previous)/cfg.dt
        limits = np.array([cfg.max_speed,cfg.max_speed,cfg.max_yaw_rate])
        integral = np.clip(self.integral+cfg.dt*error,-limits,limits)
        raw = reference+self.kp*error+self.ki*integral+self.kd*derivative
        bounded = bounded_velocity(raw,cfg)
        self.integral = np.where((raw-bounded)*error <= 0,integral,self.integral)
        self.previous = error
        output = bounded_velocity(reference+self.kp*error+self.ki*self.integral+self.kd*derivative,cfg)
        return output, {'status':'ok','velocity_error':error.tolist()}


@dataclass(frozen=True)
class ShootingMPC:
    horizon: int = 20
    directions: int = 16
    reference_weight: float = .12
    progress_weight: float = 4.
    cost_to_go: bool = False  # score progress by obstacle-aware path length, not straight-line distance

    def __post_init__(self):
        if type(self.horizon) is not int or not 2 <= self.horizon <= 60 or type(self.directions) is not int or not 4 <= self.directions <= 64:
            raise ValueError('Invalid MPC horizon/direction count')
        if not all(math.isfinite(v) and v > 0 for v in (self.reference_weight, self.progress_weight)):
            raise ValueError('MPC costs must be finite and positive')

    def contract(self):
        return {'kind': 'finite_shooting_mpc_v1', **asdict(self)}

    def refine(self, reference, state, route, circles, cfg, *, only_reference=False):
        """only_reference: forecast just the reference and a brake, to check one proposal (≈ 1/25 of the work)."""
        reference = bounded_velocity(reference, cfg)
        state = vector(state, 6, 'MPC state')
        circles = obstacles(circles)
        if np.linalg.norm(state[3:5]) > cfg.max_speed+1e-9 or abs(state[5]) > cfg.max_yaw_rate+1e-9:
            return motor_limits(np.zeros(3),state[3:],cfg), {'status':'state_limits_braking'}
        if route.complete:
            return motor_limits(np.zeros(3), state[3:], cfg), {'status': 'complete'}
        # Candidate0 tracks RL; alternatives hold world directions before returning toward the goal.
        angles = np.arange(self.directions) * (2 * math.pi / self.directions)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        # quarter speed lets narrow gaps stay feasible over the whole horizon instead of only standing still
        targets = np.zeros((2, 2)) if only_reference else np.vstack(([0., 0.], directions * cfg.max_speed,
                             directions * (.5 * cfg.max_speed), directions * (.25 * cfg.max_speed), [0., 0.]))
        count = len(targets)
        positions = np.tile(state[:2], (count, 1))
        yaw = np.full(count, state[2])
        velocity = np.tile(state[3:5], (count, 1))
        wz = np.full(count, state[5])
        indices = np.full(count, route.index, dtype=int)
        invalid = np.zeros(count, dtype=bool)
        cost = np.zeros(count)
        first = None
        # Already inside the margin (e.g. stopped beside a box): forecasts that do not close the gap further may escape.
        allowed = cfg.margin if not len(circles) else min(cfg.margin, float(body_gaps(circles[:, :2]-state[:2], state[2], circles[:, 2], cfg).min()) - .005)
        for step in range(self.horizon):
            c, s = np.cos(yaw), np.sin(yaw)
            world_target = targets.copy()
            if step >= (3 * self.horizon) // 4:
                delta = route.points[np.minimum(indices, len(route.points)-1)] - positions
                lengths = np.linalg.norm(delta, axis=1)
                world_target[1:-1] = delta[1:-1] * (cfg.max_speed / np.maximum(lengths[1:-1], cfg.waypoint_radius))[:, None]
            # Speed every alternative can still brake from before the final goal: keeps slow candidates near the target.
            speeds = np.linalg.norm(world_target[1:-1], axis=1)
            # Largest v with v*T + v^2/(2a) <= d (core stopping-distance model, T = sensor_timeout latency);
            # half the waypoint radius is left for the precision servo, which finishes inside it.
            room = np.maximum(np.linalg.norm(route.points[-1] - positions, axis=1) - .5 * cfg.waypoint_radius, 0.)
            T = cfg.sensor_timeout
            brake = cfg.acceleration * (np.sqrt(T * T + 2 * room / cfg.acceleration) - T)
            world_target[1:-1] *= np.minimum(1., brake[1:-1] / np.maximum(speeds, 1e-12))[:, None]
            body_target = np.column_stack((c * world_target[:, 0] + s * world_target[:, 1],
                                           -s * world_target[:, 0] + c * world_target[:, 1]))
            # The RL-tracking candidate obeys the same braking speed as the alternatives.
            body_target[0] = reference[:2] * min(1., brake[0] / max(float(np.linalg.norm(reference[:2])), 1e-12))
            body_target[indices == len(route.points)] = 0.
            delta_v = body_target - velocity
            lengths = np.linalg.norm(delta_v, axis=1)
            velocity += delta_v * np.minimum(1., cfg.acceleration * cfg.dt / np.maximum(lengths, 1e-12))[:, None]
            target_wz = np.full(count, reference[2])
            target_wz[indices == len(route.points)] = 0.
            wz += np.clip(target_wz-wz, -cfg.yaw_acceleration*cfg.dt, cfg.yaw_acceleration*cfg.dt)
            world_v = np.column_stack((c * velocity[:, 0] - s * velocity[:, 1], s * velocity[:, 0] + c * velocity[:, 1]))
            previous = positions.copy()
            positions += cfg.dt * world_v
            yaw += cfg.dt * wz
            if first is None:
                first = np.column_stack((velocity.copy(), wz.copy()))
                cost += .03 * np.square((first-state[3:]) / [cfg.max_speed,cfg.max_speed,cfg.max_yaw_rate]).sum(axis=1)
            cost += self.reference_weight * np.square((velocity-reference[:2]) / cfg.max_speed).sum(axis=1) / self.horizon
            if len(circles):
                old_circles = circles[:, :2] + step * cfg.dt * circles[:, 3:]
                offsets = old_circles[None, :, :] - previous[:, None, :]
                changes = cfg.dt * (circles[None, :, 3:] - world_v[:, None, :])
                denom = np.square(changes).sum(axis=2)
                t = np.clip(-(offsets*changes).sum(axis=2) / np.maximum(denom,1e-12),0.,1.)
                gaps = body_gaps(offsets+t[:,:,None]*changes,yaw[:,None],circles[None,:,2],cfg)
                gap = gaps.min(axis=1)
                invalid |= gap < allowed
                cost += .02 * np.square(np.clip((cfg.margin+.12-gap)/.12,0.,1.)) / self.horizon
            for _ in range(len(route.points)):
                near = (indices < len(route.points)) & (np.linalg.norm(route.points[np.minimum(indices,len(route.points)-1)]-positions,axis=1) <= cfg.waypoint_radius)
                if not near.any():
                    break
                indices[near] += 1
        remaining = np.zeros(count)
        for i in range(len(route.points)):
            active = indices == i
            tail = np.linalg.norm(np.diff(route.points[i:],axis=0),axis=1).sum()
            if self.cost_to_go and not only_reference and i == route.index and active.any():
                remaining[active] = path_length(route.points[i], state[:2], positions[active], circles, cfg)+tail
            else:
                remaining[active] = np.linalg.norm(route.points[i]-positions[active],axis=1)+tail
        cost += self.progress_weight * remaining / cfg.max_speed
        cost[invalid] = np.inf
        if not np.isfinite(cost).any():
            # Infeasible forecasts do not bypass finite braking capability.
            return motor_limits(np.zeros(3),state[3:],cfg), {'status':'infeasible_braking','candidates':count}
        selected = int(np.argmin(cost))
        return first[selected].copy(), {'status':'ok','candidate':selected,'candidates':count,
                                       'tracking_rl':selected==0,'cost':float(cost[selected])}


def student_observation(state, route, circles, cfg, sectors=36, reach=3.):
    """Distilled-MPC input: waypoint and goal in the body frame, body velocity, and the body-to-obstacle gap
    in `sectors` bearings (all circles, rectangle footprint), each scaled to about [-1, 1]."""
    rot = rotation(state[2]).T
    def body(point):
        v = rot @ (point - state[:2]); n = np.linalg.norm(v)
        return v / max(n, reach) if n > reach else v / reach
    ranges = np.full(sectors, reach)
    if len(circles):
        offsets = circles[:, :2] - state[:2]
        local = offsets @ rot.T
        bins = ((np.arctan2(local[:, 1], local[:, 0]) + math.pi) * (sectors / (2 * math.pi))).astype(int) % sectors
        np.minimum.at(ranges, bins, np.clip(body_gaps(offsets, state[2], circles[:, 2], cfg), 0., reach))
    return np.concatenate((body(route.points[min(route.index, len(route.points) - 1)]), body(route.points[-1]),
                           state[3:5] / cfg.max_speed, [state[5] / cfg.max_yaw_rate], ranges / reach)).astype(np.float32)


class StudentPolicy:
    """Two-layer tanh MLP in NumPy (no torch on the control path); weights from navigation/distill.py."""
    def __init__(self, path):
        data = np.load(path)
        self.layers = [(data[f'w{i}'], data[f'b{i}']) for i in range(len([k for k in data.files if k.startswith('w')]))]
        self.mean, self.std = data['mean'], data['std']

    def __call__(self, observation):
        x = (np.asarray(observation, np.float64) - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            x = np.tanh(x)
        return x


class ExpertsPolicy:
    """Three RL experts in NumPy (navigation/train_rl_experts.py): PF sees only the route and velocity (first 7
    student inputs), OA sees route + obstacle gaps (all 43), the Coordinator sees those 43 plus both advices and
    scores [PF, OA, STOP] per axis; the command is the softmax-weighted blend of the two advices."""
    PF_INPUTS = 7

    def __init__(self, path):
        self.w = dict(np.load(path))
        self.weights = None

    def net(self, prefix, x):
        x = (np.asarray(x, np.float64) - self.w[prefix + 'mean']) / self.w[prefix + 'std']
        for i in range(3):
            x = np.tanh(x @ self.w[f'{prefix}w{i}'] + self.w[f'{prefix}b{i}'])
        return x

    def blend(self, logits, pf, oa):
        z = 3. * np.reshape(logits, (2, 3)); z = np.exp(z - z.max(axis=1, keepdims=True))
        self.weights = z / z.sum(axis=1, keepdims=True)
        return self.weights[:, 0] * pf + self.weights[:, 1] * oa

    def __call__(self, observation):
        pf, oa = self.net('pf_', observation[:self.PF_INPUTS]), self.net('oa_', observation)
        return self.blend(self.net('co_', np.concatenate((observation, pf, oa))), pf, oa)


@dataclass
class DistilledMPC:
    """A student policy imitates the MPC; the MPC only checks the student's proposal and solves in full
    (with the RL reference, exactly as before) when that proposal is infeasible."""
    mpc: ShootingMPC
    policy: object
    fallback_to_proposal: bool = False  # RL driver: MPC replans around the RL command, not the expert fusion
    checked: int = 0
    fallbacks: int = 0
    stall_ticks: int = 30  # no 5 cm of path progress for this many ticks: RL is in a local minimum (e.g. a wall
    escape_ticks: int = 30  # with a narrow gap off to the side) -> the full cost-to-go MPC drives this many ticks
    best: float = float('inf')
    since: int = 0
    escape: int = 0
    follow: bool = False  # when stalled, follow one planned path past the obstacle instead of the full MPC
    follow_speed: float = .2
    following: bool = False
    path: object = None

    def contract(self):
        return {'kind': 'distilled_mpc_v1', 'mpc': self.mpc.contract()}

    def reset(self):
        self.best, self.since, self.escape = float('inf'), 0, 0
        self.following, self.path = False, None

    def refine(self, reference, state, route, circles, cfg):
        state = vector(state, 6, 'MPC state')
        circles = obstacles(circles)
        # policy=None: check the RL command itself (RL drives, MPC only steps in when it is unsafe)
        proposal = bounded_velocity(reference, cfg) if self.policy is None else \
            np.r_[self.policy(student_observation(state, route, circles, cfg)) * cfg.max_speed, bounded_velocity(reference, cfg)[2]]
        self.checked += 1
        if self.following and not route.complete:
            result = self._follow(proposal[2], state, route, circles, cfg)
            if result is not None:
                self.fallbacks += 1
                return result
        if not route.complete:
            left = float(np.linalg.norm(route.points[min(route.index, len(route.points) - 1)] - state[:2]))
            self.since = 0 if left < self.best - .05 else self.since + 1
            self.best = min(self.best, left) if self.since else left
            if self.since >= self.stall_ticks:
                self.escape, self.since, self.best = self.escape_ticks, 0, float('inf')
                self.following = self.follow
        if self.escape > 0:
            self.escape -= 1
            self.fallbacks += 1
            out, info = self.mpc.refine(reference, state, route, circles, cfg)
            return out, {**info, 'student': False, 'escape': True}
        out, info = self.mpc.refine(proposal, state, route, circles, cfg, only_reference=True)
        if info.get('candidate') == 0 or info['status'] in ('complete', 'state_limits_braking'):
            return out, {**info, 'student': True}
        self.fallbacks += 1
        out, info = self.mpc.refine(proposal if self.fallback_to_proposal else reference, state, route, circles, cfg)
        return out, {**info, 'student': False}

    def _follow(self, yaw_rate, state, route, circles, cfg):
        """Next command along one planned path; None hands control back (the way is clear, or there is no path).
        The path is kept until something blocks it: replanning every tick made NIMO swing between two equal sides."""
        goal, here, turn = route.points[min(route.index, len(route.points) - 1)], state[:2], rotation(state[2])
        # LiDAR circles grow with range, so an open slot looks closed from afar: plan with their size close by.
        # The braking check below keeps the full circles.
        slim = circles.copy(); slim[:, 2] = np.minimum(slim[:, 2], .035)
        def gaps(points, circles=circles):
            return body_gaps(circles[None, :, :2] - points[:, None], state[2], circles[None, :, 2], cfg).min(axis=1) \
                if len(circles) else np.full(len(points), np.inf)
        away = float(np.linalg.norm(goal - here))
        if gaps(here + np.linspace(0, 1, max(2, int(away / .05)))[:, None] * (goal - here)).min() > cfg.margin + .02:
            self.reset()
            return None
        path, self.path = self.path, None
        if path is not None:
            nearest = int(np.linalg.norm(path - here, axis=1).argmin())
            if np.linalg.norm(path[nearest] - here) < .15 and np.linalg.norm(path[-1] - goal) < .05 \
                    and (len(path) - nearest < 2 or gaps(path[nearest:], slim).min() > cfg.margin):
                self.path = path[nearest:]
        if self.path is None:
            self.path = path_past(goal, state, slim, cfg)
        if self.path is None:
            self.escape = max(self.escape, 1)  # no path now (someone may stand in it): full MPC, look again next tick
            return None
        travelled = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.path, axis=0), axis=1))]
        aim = self.path[min(int(np.searchsorted(travelled, .12)), len(self.path) - 1)] - here
        aim = turn.T @ aim / max(float(np.linalg.norm(aim)), 1e-9)
        allowed = min(cfg.margin, float(gaps(here[None])[0]) - .005)
        for scale in (1., .5, .25):
            command = motor_limits(np.r_[aim * self.follow_speed * scale, yaw_rate], state[3:], cfg)
            # Safe if NIMO can still brake outside the margin after one tick at this command.
            velocity, point, points = command[:2].copy(), here.copy(), []
            while True:
                point = point + turn @ velocity * cfg.dt; points.append(point)
                speed = float(np.linalg.norm(velocity))
                if speed < 1e-6:
                    break
                velocity = velocity * max(0., 1 - cfg.acceleration * cfg.dt / speed)
            if gaps(np.array(points)).min() >= allowed:
                return command, {'status': 'ok', 'student': False, 'escape': True, 'path_points': len(self.path)}
        return motor_limits(np.zeros(3), state[3:], cfg), {'status': 'path_braking', 'student': False, 'escape': True}


def path_past(goal, state, circles, cfg, resolution=.03, comfort=2.):
    """Shortest comfortable path (points, robot to goal) for the body at its present heading, or None.

    The rectangle needs a 27 cm slot plus the LiDAR circles where the bounding circle in path_length needs 37 cm.
    `comfort` prices cells within 8 cm of the margin, so the path keeps to the middle of a passage."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    start = state[:2]
    lo, hi = np.minimum(goal, start) - 1., np.maximum(goal, start) + 1.
    while np.prod(np.ceil((hi - lo) / resolution) + 1) > 9000:
        resolution *= 1.1
    nx, ny = (np.ceil((hi - lo) / resolution) + 1).astype(int)
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    cells = lo + np.column_stack((gx.ravel(), gy.ravel())) * resolution
    gap = np.full(len(cells), 9.)
    near = circles[((circles[:, :2] > lo - .3) & (circles[:, :2] < hi + .3)).all(axis=1)]
    if len(near):
        # only cells near a circle: all pairs took ~0.3 s on the Pi
        reach = cfg.robot_radius + cfg.margin + .09 + float(near[:, 2].max())
        close = cKDTree(cells).query_ball_point(near[:, :2], reach)
        which, cell = np.repeat(np.arange(len(near)), [len(c) for c in close]), np.concatenate(close).astype(int)
        np.minimum.at(gap, cell, body_gaps(near[which, :2] - cells[cell], state[2], near[which, 2], cfg))
    free = gap > cfg.margin + .005
    price = 1 + comfort * np.clip((cfg.margin + .08 - gap) / .08, 0., 1.)
    ends = []
    for point, reach in ((start, .2), (goal, .1)):
        away = np.where(free, np.linalg.norm(cells - point, axis=1), np.inf)
        ends.append(int(away.argmin()))
        if away[ends[-1]] > reach:
            return None
    rows, cols, weights = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = (gx[max(0, -dx):nx - max(0, dx), max(0, -dy):ny - max(0, dy)] * ny
             + gy[max(0, -dx):nx - max(0, dx), max(0, -dy):ny - max(0, dy)]).ravel()
        b = a + dx * ny + dy
        keep = free[a] & free[b]
        rows.append(a[keep]); cols.append(b[keep])
        weights.append(resolution * math.hypot(dx, dy) * (price[a[keep]] + price[b[keep]]) / 2)
    rows, cols, weights = map(np.concatenate, (rows, cols, weights))
    field, previous = dijkstra(coo_matrix((weights, (rows, cols)), shape=(len(cells),) * 2).tocsr(),
                               directed=False, indices=ends[1], return_predecessors=True)
    if not np.isfinite(field[ends[0]]):
        return None
    cell, path = ends[0], [ends[0]]
    while cell != ends[1]:
        cell = previous[cell]; path.append(cell)
    return np.vstack((cells[path], goal))


def path_length(goal, start, points, circles, cfg, resolution=.1):
    """Obstacle-aware travel distance from `points` to `goal` on a local grid (8-connected Dijkstra).

    The 2 s shooting horizon cannot see a dead end beyond it; this lets progress prefer the side that
    actually leads to the goal. Cells inside an obstacle's footprint+margin are blocked; unreachable points
    cost their straight-line distance plus 5 m."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    goal, start = np.asarray(goal, float), np.asarray(start, float)
    lo = np.minimum(goal, start) - 1.
    hi = np.maximum(goal, start) + 1.
    while np.prod(np.ceil((hi - lo) / resolution) + 1) > 6400:
        resolution *= 1.5
    nx, ny = (np.ceil((hi - lo) / resolution) + 1).astype(int)
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    cells = lo + np.column_stack((gx.ravel(), gy.ravel())) * resolution
    free = np.ones(len(cells), bool)
    if len(circles):
        # Route-level choice keeps the conservative circle: rectangle-width slots look open but the 16-direction
        # shooting MPC cannot thread them (dead-end bench 54/60 circle vs 49/60 rectangle).
        gaps = np.linalg.norm(cells[:, None, :] - circles[None, :, :2], axis=2) - circles[None, :, 2] - cfg.robot_radius
        free = gaps.min(axis=1) > cfg.margin
    index = lambda p: np.clip(np.rint((np.atleast_2d(p) - lo) / resolution).astype(int), 0, [nx - 1, ny - 1])
    flat = lambda ij: ij[:, 0] * ny + ij[:, 1]
    g = flat(index(goal))[0]
    free[g] = True
    rows, cols, weights = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = (gx[max(0, -dx):nx - max(0, dx), max(0, -dy):ny - max(0, dy)] * ny
             + gy[max(0, -dx):nx - max(0, dx), max(0, -dy):ny - max(0, dy)]).ravel()
        b = a + dx * ny + dy
        keep = free[a] & free[b]
        rows.append(a[keep]); cols.append(b[keep]); weights.append(np.full(keep.sum(), resolution * math.hypot(dx, dy)))
    rows, cols, weights = map(np.concatenate, (rows, cols, weights))
    graph = coo_matrix((weights, (rows, cols)), shape=(len(cells), len(cells))).tocsr()
    field = dijkstra(graph, directed=False, indices=g)
    points = np.asarray(points, float)
    value = field[flat(index(points))]
    straight = np.linalg.norm(goal - points, axis=1)
    return np.where(np.isfinite(value), value, straight + 5.)


def execution_control(execution):
    if execution.get('fusion') not in ('axis','whole') or set(execution) != {'fusion','control'}:
        raise ValueError('Invalid execution contract')
    values = execution['control']
    if values is None:
        return None
    values = dict(values)
    kind = values.pop('kind',None)
    if kind == 'finite_shooting_mpc_v1':
        return ShootingMPC(**values)
    if kind == 'body_velocity_pid_v1':
        return VelocityPID(**values)
    raise ValueError('Unknown control contract')
