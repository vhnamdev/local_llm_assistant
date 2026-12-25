"""Area skills in simulated labs, driven by the controller stack that runs on the robot (hardware_service.deployed_tasks).

Labs have walls, cabinets, boxes, table and chair legs, a partition and a dead-end alcove. Scans have noise and
dropouts and pass through hardware_io.feedback; the odometry drifts, and only the simulator knows the true pose.
python -m navigation.explore_sim OUTDIR [--labs 10] [--workers 4] [--drift 1.0]
"""
import argparse, json, math
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .core import clearance, motor_limits, rotation
from . import explore
from .explore import COMFORT, Area, Trapped, wrap
from .hardware_io import feedback
from .route_planner import RoutePlanner

RAYS = 450


def box(x, y, w, h):
    c = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
    return [(*c[i], *c[(i + 1) % 4]) for i in range(4)]


class Lab:
    """Line segments and thin legs, in metres; the robot starts at the origin."""
    def __init__(self, seed, hidden=0, swivel=0):
        rng = np.random.default_rng(seed)
        x0, y0, self.w, self.h = -1., -rng.uniform(1.5, 2.5), rng.uniform(4.8, 5.6), rng.uniform(4., 5.)
        self.x0, self.y0 = x0, y0
        seg = box(x0, y0, self.w, self.h)
        px = x0 + self.w * rng.uniform(.55, .65)  # partition with one doorway
        door = y0 + rng.uniform(.8, self.h - 1.7)
        seg += [(px, y0, px, door), (px, door + rng.uniform(.75, .95), px, y0 + self.h)]
        gap, deep, ay = rng.uniform(.5, .7), rng.uniform(.9, 1.2), y0 + self.h - .02  # alcove open towards -y
        ax = x0 + .5 + rng.uniform(0., .4)
        seg += [(ax, ay, ax, ay - deep), (ax + gap, ay, ax + gap, ay - deep)]
        legs, keep = [], [(0., 0., .6), (px, door + .4, .8), (ax + gap / 2, ay - deep, .7)]
        def free(x, y, r):
            return all(math.hypot(x - a, y - b) > r + c for a, b, c in keep) and not (ax - .1 < x < ax + gap + .1 and y > ay - deep - .1)
        for kind in rng.permutation(['cabinet'] * 3 + ['table'] * 2 + ['chair'] * 3 + ['bin'] * 3):
            for _ in range(60):
                x, y = rng.uniform(x0 + .3, x0 + self.w - .3), rng.uniform(y0 + .3, y0 + self.h - .3)
                r = {'cabinet': .4, 'table': .5, 'chair': .3, 'bin': .15}[kind]
                if not free(x, y, r) or abs(x - px) < r + .05:
                    continue
                keep.append((x, y, r))
                if kind == 'cabinet':
                    seg += box(x - .3, y - .2, .6, .4)
                elif kind == 'bin':
                    legs.append((x, y, .13))
                else:
                    a, b = (.45, .3) if kind == 'table' else (.2, .2)
                    legs += [(x + i * a, y + j * b, .025) for i in (-1, 1) for j in (-1, 1)]
                break
        self.seg, self.legs = np.array(seg), np.array(legs).reshape(-1, 3)
        points = [np.column_stack((np.linspace(a, c, n), np.linspace(b, d, n))) for a, b, c, d in seg
                  for n in [max(2, int(math.hypot(c - a, d - b) / .02))]]
        points = np.vstack(points)
        self.truth = np.zeros((len(points) + len(self.legs), 5))
        self.truth[:len(points), :2] = points
        self.truth[len(points):, :3] = self.legs
        self.hidden = []  # chair bases, cables: below the scan plane, they stop the body and the LiDAR sees nothing
        for _ in range(300):
            p = np.array([rng.uniform(x0 + .4, x0 + self.w - .4), rng.uniform(y0 + .4, y0 + self.h - .4)])
            if len(self.hidden) < hidden and np.linalg.norm(p) > .7 and np.min(np.linalg.norm(self.truth[:, :2] - p, axis=1) - self.truth[:, 2]) > .45 \
                    and all(np.linalg.norm(p - q[:2]) > 1. for q in self.hidden):
                self.hidden.append((*p, .08, 0., 0.))
        columns = []
        for _ in range(600):  # swivel chairs: the LiDAR sees the column, five feet reach 0.3 m below it
            p = np.array([rng.uniform(x0 + .5, x0 + self.w - .5), rng.uniform(y0 + .5, y0 + self.h - .5)])
            if len(columns) < swivel and np.linalg.norm(p) > .8 and np.min(np.linalg.norm(self.truth[:, :2] - p, axis=1) - self.truth[:, 2]) > .4 \
                    and all(np.linalg.norm(p - q) > .9 for q in columns):
                columns.append(p)
                turn = rng.uniform(0., 2 * math.pi)
                self.hidden += [(*(p + d * np.array([math.cos(turn + k * 2 * math.pi / 5), math.sin(turn + k * 2 * math.pi / 5)])), .02, 0., 0.)
                                for k in range(5) for d in np.arange(.06, .29, .03)]
        if columns:
            posts = np.column_stack((columns, np.full(len(columns), .035)))
            self.legs = np.vstack((self.legs, posts))
            self.truth = np.vstack((self.truth, np.column_stack((posts, np.zeros((len(posts), 2))))))
        self.hidden = np.array(self.hidden).reshape(-1, 5)
        self.ball = None
        for _ in range(200):  # a red ball, hidden from the start pose
            p = np.array([rng.uniform(x0 + .3, x0 + self.w - .3), rng.uniform(y0 + .3, y0 + self.h - .3)])
            if self.ranges(np.zeros(3), np.array([math.atan2(p[1], p[0])]))[0] < np.linalg.norm(p) and np.min(np.linalg.norm(self.truth[:, :2] - p, axis=1) - self.truth[:, 2]) > .3:
                self.ball = p
                break

    def ranges(self, pose, angles):
        d = np.column_stack((np.cos(angles + pose[2]), np.sin(angles + pose[2])))
        best = np.full(len(angles), np.inf)
        a, e = self.seg[:, :2] - pose[:2], self.seg[:, 2:] - self.seg[:, :2]
        cross = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0])[None] / cross
            u = (a[None, :, 0] * d[:, None, 1] - a[None, :, 1] * d[:, None, 0]) / cross
        best = np.minimum(best, np.where((t > 0) & (u >= 0) & (u <= 1), t, np.inf).min(axis=1))
        o = self.legs[:, :2] - pose[:2]
        along = d @ o.T
        disc = along ** 2 - (o ** 2).sum(1) + self.legs[:, 2] ** 2
        t = along - np.sqrt(np.maximum(disc, 0.))
        return np.minimum(best, np.where((disc >= 0) & (t > 0), t, np.inf).min(axis=1, initial=np.inf))

    def reachable(self, radius=.2, res=.05):
        """Cells (map coordinates) the body can reach from the start with the controller's waypoint clearance."""
        nx, ny = int(self.w / res), int(self.h / res)
        xs, ys = self.x0 + (np.arange(nx) + .5) * res, self.y0 + (np.arange(ny) + .5) * res
        p = np.stack(np.meshgrid(xs, ys, indexing='ij'), -1)
        gap = np.full((nx, ny), np.inf)
        for chunk in np.array_split(np.vstack((self.truth, self.hidden)), 40):
            gap = np.minimum(gap, (np.linalg.norm(p[:, :, None] - chunk[None, None, :, :2], axis=-1) - chunk[:, 2]).min(axis=-1))
        start = int(-self.x0 / res), int(-self.y0 / res)
        seen, queue = {start}, deque([start])
        while queue:
            i, j = queue.popleft()
            for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= n[0] < nx and 0 <= n[1] < ny and n not in seen and gap[n] > radius:
                    seen.add(n)
                    queue.append(n)
        return p[tuple(np.array(list(seen)).T)]


class SimRobot:
    def __init__(self, lab, tasks, seed=0, drift=1.):
        self.lab, self.tasks, self.rng, self.drift = lab, tasks, np.random.default_rng(seed), drift
        self.true, self.odom, self.velocity = np.zeros(3), np.zeros(3), np.zeros(3)
        self.clock, self.min_gap, self.collisions, self.path = 1000., 9., 0, [np.zeros(3)]
        self.refused = self.stuck = self.pushes = self.bumped = self.longest = 0
        self.scale = 1. + drift * self.rng.normal(0., .02)
        self.angles = np.arange(RAYS) * 2 * math.pi / RAYS - math.pi

    def now(self):
        return self.clock

    def _scan(self):
        r = self.lab.ranges(self.true, self.angles) + self.rng.normal(0., .008, RAYS)
        r[self.rng.random(RAYS) < .02] = np.nan  # dark or shiny spots
        return r

    def observe(self):
        self.clock += .1
        return self.odom.copy(), self.angles, self._scan()

    def _feedback(self):
        r = self._scan()
        reply = {'stamp': self.clock, 'odom': {'frame': 'odom', 'child': 'base_footprint', 'xy': self.odom[:2].tolist(), 'velocity': [0., 0., 0.],
                                              'q': [0., 0., math.sin(self.odom[2] / 2), math.cos(self.odom[2] / 2)]},
                 'laser_to_base': {'q': [0., 0., 0., 1.], 'translation': [0., 0., 0.]},
                 'scan': {'angle_min': float(self.angles[0]), 'increment': 2 * math.pi / RAYS, 'minimum': .03, 'maximum': 12.,
                          'ranges': [None if math.isnan(v) else 'clear' if math.isinf(v) else float(v) for v in r]}}
        state, circles, _ = feedback(reply, now=self.clock, unknown_m=1.5)
        state[3:] = self.velocity  # as in Vehicle.loop: the last command, not the noisy RF2O velocity
        return state, circles

    def run(self, command):
        cfg = self.tasks.config
        state, circles = self._feedback()
        try:
            if command['kind'] == 'move':
                self.tasks.move(command['distance_m'], state, circles, now=self.clock)
            elif command['kind'] == 'turn':
                self.tasks.turn(command['angle_rad'], state, circles, now=self.clock)
            else:
                goal = np.asarray(command['goal'], float)
                planner = RoutePlanner([-5., -5., 5., 5.], radius=cfg.robot_radius, margin=cfg.margin + self.tasks.position_tolerance)
                if not planner.clear(state[:2], goal, circles):
                    raise ValueError('Direct waypoint is blocked or outside the navigation map')
                self.tasks.navigate_to(goal, state, circles, now=self.clock, planner=planner)
        except ValueError as error:
            self.refused += 1
            return f'rejected: {error}'
        began, before = self.clock, self.pushes
        while True:
            if self.clock - began > 300.:  # simulator only: report a motion that would never end instead of hanging
                self.tasks.cancel()
                self.stuck += 1
                self.velocity = np.zeros(3)
                return 'sim_stuck'
            self.clock += cfg.dt
            state, circles = self._feedback()
            wanted, info = self.tasks.command(state, circles, stamp=self.clock, now=self.clock, perception_valid=True)
            if info['status'] != 'running':
                self.velocity = np.zeros(3)
                self.bumped += info['status'] == 'stuck'
                self.longest = max(self.longest, self.pushes - before)
                return info['status']
            self.velocity = motor_limits(wanted, state[3:], cfg)
            step = self.velocity * cfg.dt
            following = np.r_[self.true[:2] + rotation(self.true[2]) @ step[:2], wrap(self.true[2] + step[2]), 0., 0., 0.]
            if len(self.lab.hidden) and clearance(following, self.lab.hidden, cfg) <= 0:
                self.pushes += 1  # wheels slip, the body stays
                continue
            self.true = following[:3]
            travel = np.linalg.norm(step[:2])
            self.odom[:2] += rotation(self.odom[2]) @ step[:2] * self.scale + self.drift * self.rng.normal(0., .02, 2) * travel
            self.odom[2] = wrap(self.odom[2] + step[2] * (1. + self.drift * .01) + self.drift * self.rng.normal(0., .03) * travel)
            self.path.append(self.true.copy())
            near = self.lab.truth[np.linalg.norm(self.lab.truth[:, :2] - self.true[:2], axis=1) < .8]
            gap = clearance(np.r_[self.true, 0., 0., 0.], near, cfg)
            self.min_gap = min(self.min_gap, gap)
            if gap <= 0:
                self.collisions += 1
                self.tasks.cancel()
                self.velocity = np.zeros(3)
                return 'true_collision'

    def look(self, color):
        self.clock += .3
        if color != 'red' or self.lab.ball is None:
            return None
        d = rotation(self.true[2]).T @ (self.lab.ball - self.true[:2])
        distance, angle = np.linalg.norm(d), math.atan2(d[1], d[0])
        visible = .25 < distance < 3. and abs(angle) < math.radians(30) and self.lab.ranges(self.true, np.array([angle]))[0] > distance
        return d.round(2).tolist() if visible else None


def seen_fraction(area, robot):
    """Share of the truly reachable floor that is free in the map. Both frames start at the same pose."""
    floor = robot.lab.reachable()
    labels = area.grid.labels()
    i, j = area.grid.cell(floor).T
    ok = (i >= 0) & (j >= 0) & (i < area.grid.n) & (j < area.grid.n)
    near = np.array([ok[k] and (labels[max(i[k] - 1, 0):i[k] + 2, max(j[k] - 1, 0):j[k] + 2] == 1).any() for k in range(len(i))])
    return float(near.mean())


def pocket(tasks):
    """Nose first in a 46 cm wide dead end, tight for a turn: it must back out, then turn."""
    lab = Lab(0)
    lab.seg = np.array(box(-3., -2., 4., 4.) + [(-.7, -.23, .3, -.23), (-.7, .23, .3, .23), (.3, -.23, .3, .23)])
    lab.legs = np.empty((0, 3))
    lab.truth = np.zeros((2400, 5))
    lab.truth[:, :2] = np.vstack([np.linspace(q[:2], q[2:], 2400 // len(lab.seg) + 1) for q in lab.seg])[:2400]
    robot = SimRobot(lab, tasks)
    area = Area(robot)
    area.observe()
    event = area.leave_dead_end() if area.dead_end() and not area.can_turn(COMFORT) else {'error': 'pocket not recognised'}
    return {'pocket': event, 'end_pose': robot.true.round(2).tolist(), 'collisions': robot.collisions, 'min_gap_cm': round(100 * robot.min_gap, 1)}


TASKS = None


def trial(job):
    try:
        return _trial(job)
    except Trapped:
        return {'trapped': job[0]}  # stopped and asked for help, no further pushing


def _trial(job):
    global TASKS
    seed, drift, hidden, out, swivel, rule = job
    if not rule:
        explore.COLUMN_RANGE = 0.
    if TASKS is None:
        from .hardware_service import deployed_tasks
        TASKS = deployed_tasks()
    if seed == 'pocket':
        return pocket(TASKS)
    robot = SimRobot(Lab(seed, hidden, swivel), TASKS, seed, drift)
    area = Area(robot)
    result = area.explore()
    row = {'lab': seed, 'refused': robot.refused, 'reason': result['reason'], 'time_s': round(robot.clock - 1000.), 'reached': result['frontiers_reached'],
           'coverage': round(seen_fraction(area, robot), 3), 'dead_ends': [(e['backed_m'], e['turned']) for e in area.events if e['skill'] == 'leave_dead_end'],
           'failed': [e['status'] for e in area.events if e['skill'] == 'frontier' and e['status'] != 'complete']}
    row['home'] = area.home()['status']
    row['home_error_m'] = round(float(np.linalg.norm(robot.true[:2])), 3)
    row['odom_error_m'] = round(float(np.linalg.norm(robot.odom[:2] - robot.true[:2])), 3)
    area.remember('start')
    row['open_space'] = area.open_space()['status']
    area.remember('open')
    row['patrol'] = area.patrol()['status']
    hunter = SimRobot(Lab(seed, hidden, swivel), TASKS, seed + 1, drift)
    found = Area(hunter).search('red')
    row['search'], row['search_s'] = found['status'], round(hunter.clock - 1000.)
    row['stuck'] = robot.stuck + hunter.stuck
    row['bumps'], row['longest_push_s'] = robot.bumped + hunter.bumped, max(robot.longest, hunter.longest) / 10
    row['collisions'] = robot.collisions + hunter.collisions
    row['min_gap_cm'] = round(100 * min(robot.min_gap, hunter.min_gap), 1)
    area.save(Path(out) / f'lab{seed}')
    area.draw(Path(out) / f'lab{seed}/map.png')
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out')
    p.add_argument('--labs', type=int, default=10)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--hidden', type=int, default=0, help='low objects the LiDAR cannot see')
    p.add_argument('--swivel', type=int, default=0, help='swivel chairs: visible column, invisible feet')
    p.add_argument('--no-chair-rule', action='store_true', help='comparison: treat a column as nothing but a column')
    p.add_argument('--drift', type=float, default=1.)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(trial, [(s, a.drift, a.hidden, a.out, a.swivel, not a.no_chair_rule) for s in ('pocket', *range(a.first, a.first + a.labs))]):
            print(json.dumps(row), flush=True)
            if 'lab' in row:
                rows.append(row)
    (Path(a.out) / 'report.json').write_text(json.dumps(rows, indent=1))
    print('mean coverage', np.mean([r['coverage'] for r in rows]).round(3), 'collisions', sum(r['collisions'] for r in rows), 'stuck', sum(r['stuck'] for r in rows),
          'home', sum(r['home'] == 'complete' for r in rows), 'found', sum(r['search'] == 'complete' for r in rows), 'of', len(rows))


if __name__ == '__main__':
    main()
