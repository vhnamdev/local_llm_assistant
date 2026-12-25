"""Area skills: map the surroundings with the LiDAR, explore every open space, remember places, patrol, search.

Tools (shared by all skills)
  Grid.update            LiDAR scan -> occupancy grid (unknown / free / occupied), 5 cm cells, +-7.2 m
  columns                small isolated object in a scan -> treated as a swivel chair: its base is below the LiDAR
  Area.localise          scan-to-map matching: corrects the odometry drift against the map (SLAM front end)
  Area.route             shortest known-free path on the inflated map, cut into straight legs
  Area.open_distance     free length of the body-wide lane in any direction
  Area.can_turn          every return clears the circle swept by the body corners

Skills (Area.<name>; SKILLS maps the names used by the robot CLI and the voice phrases)
  surroundings           free distance ahead / left / right / behind, and whether there is room to turn
  open_space             drive to the roomiest known spot
  explore                visit frontiers (free space next to unknown space) until none is reachable
  retreat                after a contact or a stall: mark the spot as an obstacle, back away, turn to the open side, go on
  leave_dead_end         room to turn: turn around. No room: back out up to 1 m, stop as soon as it can turn, turn
  search                 explore while looking for a coloured object with the camera
  remember / go_place    name the current spot; drive back to it later
  patrol                 visit all remembered places in turn
  home                   drive back to where the map was started

All motion uses the motion service's move / turn / navigate_to, so the RL experts, the MPC safety layer and the
motor-limit stop stay in charge. The map only chooses where to go.
shortcut: no loop closure, so a map can bend over long loops; switch to slam_toolbox beyond one room.

Robot interface (navigation/explore_sim.py, deployment/area_skills_pi.py):
  observe() -> (pose[3], angles, ranges)   body frame; inf = nothing within range, nan = invalid ray
  run(command) -> 'complete', 'rejected: ...', 'stopped' (user stop: every skill ends) or another failure
  look(color) -> [forward, left] metres or None;  now() -> seconds
"""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
HALF_LENGTH, HALF_WIDTH, MARGIN = .105, .085, .05  # measured body and the controller's margin
EIGHT = np.ones((3, 3), bool)
PASS = .28  # obstacle distance a planned path keeps: the service's radius + margin + tolerance + LiDAR point size
TIGHT = .24  # tried only when no path keeps PASS
LEG = .6  # short legs keep the top speed near 0.35 m/s, so thin chair legs seen late can still be avoided
BASE = .30  # reach of a swivel chair's feet from its column: floor runs 3 and 4 stalled 0.36-0.43 m from the column centre
COLUMN_RANGE = 2.5  # columns are looked for this far away; 0 turns the rule off
COMFORT = .25  # a dead end with less room than this is left backwards before turning


class Stopped(Exception):
    """The user said stop."""


class Trapped(Exception):
    """Touched something and cannot back away: a person must free NIMO."""


def wrap(angle):
    return (np.asarray(angle) + math.pi) % (2 * math.pi) - math.pi


def columns(angles, ranges, size=.25):
    """Centres (body frame) of small objects standing free in the scan, such as the column of a swivel chair.
    shortcut: a table leg looks the same and gets the same berth; use the depth camera if that closes real passages."""
    ok = ~np.isnan(ranges)
    a, r = angles[ok], np.where(np.isinf(ranges[ok]), 20., ranges[ok])
    edges, out = np.flatnonzero(np.abs(r - np.roll(r, 1)) > .12), []
    for i, j in zip(edges, np.roll(edges, -1)):
        k = np.arange(i, j if j > i else j + len(r)) % len(r)
        if len(k) < 3 or r[k].min() > COLUMN_RANGE or r[i - 1] < r[i] or r[j] < r[k[-1]]:  # a nearer object hides its edge
            continue
        p = r[k, None] * np.column_stack((np.cos(a[k]), np.sin(a[k])))
        if np.linalg.norm(p - p[:, None], axis=-1).max() <= size:
            out.append(p.mean(axis=0))
    return np.array(out).reshape(-1, 2)


class Grid:
    def __init__(self, half=7.2, res=.05, max_range=4.):
        self.half, self.res, self.max_range, self.n = half, res, max_range, int(round(2 * half / res))
        self.logodds = np.zeros((self.n, self.n), np.float32)
        self.seen, self.chairs = np.empty((0, 3)), np.empty((0, 2))  # column candidates (x, y, views) and accepted columns, map frame
        self.bumps = []  # places where NIMO touched something the LiDAR does not see

    def cell(self, xy):
        return np.floor((np.asarray(xy) + self.half) / self.res).astype(int)

    def point(self, ij):
        return (np.asarray(ij) + .5) * self.res - self.half

    def _add(self, points, value):
        cells = self.cell(points)
        cells = np.unique(cells[np.all((cells >= 0) & (cells < self.n), axis=1)], axis=0)
        self.logodds[cells[:, 0], cells[:, 1]] += value

    def update(self, pose, angles, ranges):
        """Free along each ray, occupied at its end; an invalid ray (nan) says nothing about the space there."""
        world = angles + pose[2]
        d = np.column_stack((np.cos(world), np.sin(world)))
        length = np.where(np.isnan(ranges), 0., np.minimum(ranges, self.max_range))
        steps = np.arange(0., self.max_range, self.res / 2)
        inside = steps[None] < (length - self.res)[:, None]
        self._add((pose[:2] + steps[None, :, None] * d[:, None])[inside], -.5)
        hit = ranges < self.max_range
        self._add(pose[:2] + ranges[hit, None] * d[hit], 1.5)
        self._add(pose[:2] + np.stack(np.meshgrid([-.1, -.05, 0., .05, .1], [-.05, 0., .05]), -1).reshape(-1, 2), -1.)  # where it stands
        np.clip(self.logodds, -4., 4., out=self.logodds)

    def add_chairs(self, found):
        """Remember columns; `chairs` keeps those seen twice that also stand alone on the map (not a piece of a wall)."""
        for c in found:
            near = np.linalg.norm(self.seen[:, :2] - c, axis=1) < .2
            self.seen = np.vstack((self.seen[~near], [*c, 1 + self.seen[near, 2].sum()]))  # the newest view gives the place
        labels, offsets = self.labels(), np.argwhere(np.ones((15, 15), bool)) - 7
        away = np.linalg.norm(offsets, axis=1) * self.res
        core, ring = offsets[away <= .16], offsets[(away > .2) & (away <= .33)]
        keep = []
        for x, y, votes in self.seen:
            c = np.clip(self.cell((x, y)), 7, self.n - 8)
            keep.append(votes > 1 and (labels[tuple((c + core).T)] == OCCUPIED).any() and (labels[tuple((c + ring).T)] == OCCUPIED).mean() < .08)
        self.chairs = self.seen[np.array(keep, bool), :2]

    def labels(self):
        out = np.where(self.logodds > .6, OCCUPIED, np.where(self.logodds < -.3, FREE, UNKNOWN))
        for bump in self.bumps:
            i, j = np.clip(self.cell(bump), 1, self.n - 2)
            out[i - 1:i + 2, j - 1:j + 2] = OCCUPIED
        return out


class Area:
    def __init__(self, robot, *, folder=None, log=None):
        self.robot, self.folder = robot, None if folder is None else Path(folder)
        self.grid, self.places, self.events, self.trail, self.visited = Grid(), {}, [], [], []
        self.correction = np.zeros(3)  # map pose of the odometry frame
        self.pose = self.scan = None
        self.log = log or (lambda event: None)

    # -- tools ---------------------------------------------------------------------------------------------
    def observe(self):
        odom, angles, ranges = self.robot.observe()
        self.scan = np.asarray(angles, float), np.asarray(ranges, float)
        self.pose = self._to_map(np.asarray(odom, float)[:3])
        if self.trail:
            self.localise(np.asarray(odom, float)[:3])
        else:
            self.places.setdefault('home', self.pose[:2].tolist())
        self.grid.update(self.pose, *self.scan)
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.grid.add_chairs(columns(*self.scan) @ np.array([[c, s], [-s, c]]) + self.pose[:2])
        self.trail.append(self.pose.tolist())
        return self.pose

    def _to_map(self, odom):
        c, s = math.cos(self.correction[2]), math.sin(self.correction[2])
        x, y = odom[:2]
        return np.array([c * x - s * y + self.correction[0], s * x + c * y + self.correction[1], wrap(odom[2] + self.correction[2])])

    def _to_odom(self, xy):
        d = np.asarray(xy, float) - self.correction[:2]
        c, s = math.cos(self.correction[2]), math.sin(self.correction[2])
        return [round(float(c * d[0] + s * d[1]), 3), round(float(-s * d[0] + c * d[1]), 3)]

    def match(self, pose, field=None):
        """Mean closeness (0..1) of the scan's end points to occupied cells of the map."""
        field = self._field() if field is None else field
        a, r = self.scan
        hit = r < self.grid.max_range
        if hit.sum() < 30:
            return 0.
        world = a[hit] + pose[2]
        cells = self.grid.cell(pose[:2] + r[hit, None] * np.column_stack((np.cos(world), np.sin(world))))
        cells = np.clip(cells, 0, self.grid.n - 1)
        return float(field[cells[:, 0], cells[:, 1]].mean())

    def _field(self):
        distance = ndimage.distance_transform_edt(self.grid.labels() != OCCUPIED) * self.grid.res
        return np.exp(-(distance / .07) ** 2)

    def localise(self, odom):
        field, best = self._field(), self.pose
        start = score = self.match(best, field)
        for xy_step, yaw_step in ((.06, .035), (.02, .01), (.01, .004)):
            centre = best
            for dyaw in yaw_step * np.arange(-3, 4):
                for dx in xy_step * np.arange(-2, 3):
                    for dy in xy_step * np.arange(-2, 3):
                        pose = centre + [dx, dy, dyaw]
                        value = self.match(pose, field)
                        if value > score + 1e-6:
                            best, score = pose, value
        if score > .4 and score > start + .01:  # otherwise the view is too new to correct against: trust odometry
            yaw = wrap(best[2] - odom[2])
            c, s = math.cos(yaw), math.sin(yaw)
            self.correction = np.array([best[0] - (c * odom[0] - s * odom[1]), best[1] - (s * odom[0] + c * odom[1]), yaw])
            self.pose = np.array([best[0], best[1], wrap(best[2])])

    def lane(self, bearing):
        """Scan points in a frame whose x axis points along `bearing` (body frame)."""
        a, r = self.scan
        ok = np.isfinite(r)
        return r[ok] * np.cos(a[ok] - bearing), r[ok] * np.sin(a[ok] - bearing)

    def open_distance(self, bearing=0., limit=4.):
        x, y = self.lane(bearing)
        x = x[(x > 0) & (np.abs(y) < HALF_WIDTH + MARGIN + .045)]  # .045: LiDAR point size and tolerance, as the service adds
        free = min(limit, float(x.min()) - HALF_LENGTH - MARGIN - .045) if len(x) else limit
        side = self.grid.chairs - self.pose[:2]
        way = np.array([math.cos(self.pose[2] + bearing), math.sin(self.pose[2] + bearing)])
        along, across = side @ way, np.abs(side @ [-way[1], way[0]])
        ahead = along[(along > .15) & (across < BASE + HALF_WIDTH)]  # beside or behind: moving on leaves it
        return max(0., min(free, float(ahead.min()) - BASE - HALF_LENGTH) if len(ahead) else free)

    def can_turn(self, room=math.hypot(HALF_LENGTH, HALF_WIDTH) + MARGIN + .02, chairs=True):
        r = self.scan[1]
        if chairs and (np.linalg.norm(self.grid.chairs - self.pose[:2], axis=1) < BASE + math.hypot(HALF_LENGTH, HALF_WIDTH)).any():
            return False
        return bool(np.nanmin(np.where(np.isinf(r), 9., r)) > room)

    def dead_end(self):
        return all(self.open_distance(b) < .4 for b in (0., math.pi / 2, -math.pi / 2))

    def _known(self, keep=PASS):
        """(labels, distance to the nearest obstacle, path length from the robot, parent cells) on the current map."""
        labels = self.grid.labels()
        gap = ndimage.distance_transform_edt(labels != OCCUPIED) * self.grid.res
        for chair in self.grid.chairs:  # PASS then means 0.47 m from the column, TIGHT 0.43 m
            ci, cj = np.ogrid[:self.grid.n, :self.grid.n]
            gap = np.minimum(gap, np.hypot(self.grid.point(ci) - chair[0], self.grid.point(cj) - chair[1]) - BASE + .11)
        passable = (labels == FREE) & (gap > keep)
        start = tuple(self.grid.cell(self.pose[:2]))
        i, j = np.ogrid[:self.grid.n, :self.grid.n]
        passable |= (labels == FREE) & (np.hypot(i - start[0], j - start[1]) * self.grid.res < .3)  # may start beside a wall
        cost, parent, queue = {start: 0.}, {}, deque([start])
        while queue:
            node = queue.popleft()
            for di, dj, w in ((1, 0, 1.), (-1, 0, 1.), (0, 1, 1.), (0, -1, 1.), (1, 1, 1.42), (1, -1, 1.42), (-1, 1, 1.42), (-1, -1, 1.42)):
                nxt = node[0] + di, node[1] + dj
                if not (0 <= nxt[0] < self.grid.n and 0 <= nxt[1] < self.grid.n) or not passable[nxt]:
                    continue
                new = cost[node] + w * self.grid.res * (1. + 2. * max(0., .35 - gap[nxt]))  # prefer the middle of a gap
                if new < cost.get(nxt, math.inf) - 1e-9:
                    cost[nxt], parent[nxt] = new, node
                    queue.append(nxt)
        return labels, gap, cost, parent

    def route(self, goal, keep=PASS):
        """Straight legs (at most LEG) to the reachable cell nearest `goal`; None if none lies within 0.3 m."""
        _, gap, cost, parent = self._known(keep)
        cells = np.array(list(cost))
        away = np.linalg.norm(self.grid.point(cells) - goal, axis=1)
        if away.min() > .3:
            return None
        chain = [tuple(cells[int(np.argmin(away))])]
        while chain[-1] in parent:
            chain.append(parent[chain[-1]])
        points = [self.pose[:2]] + [self.grid.point(c) for c in chain[-2::-1]]
        legs, i = [], 0
        while i < len(points) - 1:
            j = i + 1
            while j + 1 < len(points) and np.linalg.norm(points[j + 1] - points[i]) <= LEG and self._clear(points[i], points[j + 1], gap, keep):
                j += 1
            legs.append(points[j])
            i = j
        return legs

    def _clear(self, a, b, gap, keep):
        cells = self.grid.cell(a + np.linspace(0., 1., max(2, int(np.linalg.norm(b - a) / .025)))[:, None] * (b - a))
        near = np.linalg.norm(self.grid.point(cells) - self.pose[:2], axis=1) < .3  # `accepted` judges the start itself
        return bool(((gap[cells[:, 0], cells[:, 1]] > keep) | near).all())

    def accepted(self, leg, bumps=True):
        """Would the service take this leg? Same rule as hardware_io.feedback + RoutePlanner.clear, on the latest scan."""
        a, r = self.scan
        r = np.where(np.isnan(r), 1.5, r)  # the service treats an invalid ray as an obstacle at 1.5 m (--unknown-ray-m)
        ok = r < 3.
        points = r[ok, None] * np.column_stack((np.cos(a[ok] + self.pose[2]), np.sin(a[ok] + self.pose[2])))
        for bump in self.grid.bumps if bumps else ():  # may leave the place it touched, never go back towards it
            side = np.asarray(bump) - self.pose[:2]
            if side @ (np.asarray(leg) - self.pose[:2]) > 0 and np.linalg.norm(side - np.clip(side @ (d := np.asarray(leg) - self.pose[:2]) / max(float(d @ d), 1e-9), 0., 1.) * d) < .25:
                return False
        d = np.asarray(leg) - self.pose[:2]
        for side in self.grid.chairs - self.pose[:2]:  # beside a chair already: any leg that does not get closer
            nearest = np.linalg.norm(side - np.clip(side @ d / max(float(d @ d), 1e-9), 0., 1.) * d)
            if nearest < min(BASE + .11, np.linalg.norm(side) - .02):
                return False
        t = np.clip(points @ d / max(float(d @ d), 1e-9), 0., 1.)
        need = .136 + MARGIN + .02 + .03 + r[ok] * math.sin(3 * 2 * math.pi / len(a))
        return bool((np.linalg.norm(points - t[:, None] * d, axis=1) > need).all())

    def _run(self, command):
        heading = self.pose[2] + (math.pi if command.get('distance_m', 0.) < 0 else 0.)
        if command['kind'] == 'navigate_to':
            heading = self.correction[2] + math.atan2(*(np.asarray(command['goal']) - self._to_odom(self.pose[:2]))[::-1])
        status = self.robot.run(command)
        if status == 'stopped':
            raise Stopped
        self.observe()
        if status == 'stuck' and command['kind'] != 'turn':  # nothing on the LiDAR there: remember it as an obstacle
            self.grid.bumps.append((self.pose[:2] + .2 * np.array([math.cos(heading), math.sin(heading)])).tolist())
        return status

    def _event(self, skill, **data):
        event = {'skill': skill, 't': round(self.robot.now(), 1), 'pose': [round(float(v), 2) for v in self.pose], **data}
        self.events.append(event)
        self.log(event)
        if self.folder is not None:
            self.save(self.folder)  # after every step: a spoken stop kills this process
        return event

    # -- motion --------------------------------------------------------------------------------------------
    def face(self, bearing):
        """Point the nose (and camera) where NIMO is about to go, if there is room to turn."""
        turn = float(wrap(bearing))
        if abs(turn) < math.radians(25) or not self.can_turn():
            return
        self._run({'kind': 'turn', 'angle_rad': turn})

    def go_to(self, goal, reach=.15):
        """Drive to a map point, replanning after every leg because each scan can reveal new obstacles."""
        goal, failures = np.asarray(goal, float), 0
        for _ in range(40):
            legs = self.route(goal)
            if legs is None:
                legs = self.route(goal, TIGHT)
            if legs is None:
                return 'no_path'
            if not legs or np.linalg.norm(legs[-1] - self.pose[:2]) < reach:
                return 'complete'
            step = legs[0] - self.pose[:2]
            ahead = math.atan2(step[1], step[0])
            tries = [f * step for f in (1., .75, .5, .3) if f * np.linalg.norm(step) > .08]
            tries += [.25 * np.array([math.cos(ahead + o), math.sin(ahead + o)]) for o in (.4, -.4, .8, -.8, 1.2, -1.2)]  # sidestep
            step = next((t for t in tries if self.accepted(self.pose[:2] + t)), None)
            status = 'blocked'
            if step is not None:
                leg = self.pose[:2] + step
                self.face(math.atan2(step[1], step[0]) - self.pose[2])
                status = self._run({'kind': 'navigate_to', 'goal': self._to_odom(leg)})
                if status in ('collision', 'stuck', 'no_progress'):
                    self.retreat(status, math.atan2(step[1], step[0]))
                    return status
            if status != 'complete':
                failures += 1
                if failures > 2:
                    return status
                self.unstick()  # beside an obstacle every waypoint is refused; a short straight move is not
        return 'too_many_legs'

    def retreat(self, cause, heading):
        """Back away from what it touched, then turn towards the most open side; the next leg starts from there."""
        hit_ahead = math.cos(heading - self.pose[2]) >= 0
        backed = turned = None
        known = len(self.grid.bumps) - (cause == 'stuck')
        for distance in (.25, .15, .08):
            backed = self._run({'kind': 'move', 'distance_m': -distance if hit_ahead else distance})
            if not backed.startswith('rejected'):
                break
        if self.can_turn(chairs=backed == 'complete'):  # held: turning is worth a try
            options = [b for b in np.arange(-math.pi, math.pi, math.pi / 8) if math.cos(b + self.pose[2] - heading) < .7]
            bearing = float(max(options, key=lambda b: min(self.open_distance(b), 1.5) - .1 * abs(b)))
            turned = 'complete' if abs(bearing) < .1 else self._run({'kind': 'turn', 'angle_rad': bearing})
        slid = None
        if 'complete' not in (backed, turned):  # held on both: the mecanum wheels can still slide sideways
            for offset in (1.57, -1.57, 2.36, -2.36, math.pi, .79, -.79):
                way = np.array([math.cos(heading + offset), math.sin(heading + offset)])
                here, step = self.pose[:2].copy(), self.pose[:2] + .2 * way
                if self.accepted(step, bumps=False):
                    slid = self._run({'kind': 'navigate_to', 'goal': self._to_odom(step)})
                    if slid == 'complete':
                        self.grid.bumps[known:] = [(here - .18 * way).tolist()]  # it came free this way, so the object is opposite
                        break
        self._event('retreat', cause=cause, backed=backed, turned=turned, slid=slid)
        if 'complete' not in (backed, turned, slid):
            raise Trapped

    def unstick(self):
        """Step straight away from the nearest obstacle: the service refuses every waypoint that starts too close to one."""
        a, r = self.scan
        nearest = a[int(np.nanargmin(r))]
        options = np.arange(-math.pi, math.pi, math.pi / 8) if self.can_turn() else np.array([0., math.pi])
        bearing = max(options, key=lambda b: min(self.open_distance(b), .5) - .3 * math.cos(b - nearest))
        distance = min(.25, self.open_distance(bearing))
        if distance < .05:
            return
        backwards = abs(wrap(bearing)) > math.pi / 2  # turn as little as possible: back away if that is nearer
        turn = float(wrap(bearing + math.pi)) if backwards else float(wrap(bearing))
        if abs(turn) > .05:
            self._run({'kind': 'turn', 'angle_rad': turn})
        self._run({'kind': 'move', 'distance_m': round(-distance if backwards else distance, 2)})

    def leave_dead_end(self):
        backed = 0.
        while not self.can_turn(COMFORT) and backed < 1.:
            step = min(.25, 1. - backed, self.open_distance(math.pi))
            if step < .05 or self._run({'kind': 'move', 'distance_m': -round(step, 2)}) != 'complete':
                break
            backed += step
        turned = self.can_turn()
        if turned:
            left, right = self.open_distance(math.pi / 2), self.open_distance(-math.pi / 2)
            turned = self._run({'kind': 'turn', 'angle_rad': math.pi if left >= right else -math.pi}) == 'complete'
        return self._event('leave_dead_end', backed_m=round(backed, 2), turned=turned)

    # -- skills --------------------------------------------------------------------------------------------
    def surroundings(self):
        self.observe()
        sides = {name: round(self.open_distance(b), 2) for name, b in
                 (('ahead', 0.), ('left', math.pi / 2), ('right', -math.pi / 2), ('behind', math.pi))}
        return self._event('surroundings', status='complete', open_m=sides, room_to_turn=self.can_turn(), dead_end=self.dead_end())

    def open_space(self):
        self.observe()
        _, gap, cost, _ = self._known()
        cell = max(cost, key=lambda c: min(gap[c], 1.) - .03 * cost[c])
        return self._event('open_space', status=self.go_to(self.grid.point(cell)), clearance_m=round(float(gap[cell]), 2))

    def frontiers(self, known):
        """Groups of free cells beside unknown ones: (centre, path cost, width), nearest reachable first."""
        labels, _, cost, _ = known
        edge = (labels == FREE) & ndimage.binary_dilation(labels == UNKNOWN, structure=EIGHT)
        groups, count = ndimage.label(edge, structure=EIGHT)
        cells, costs, out = np.array(list(cost)), np.array(list(cost.values())), []
        for box, g in zip(ndimage.find_objects(groups), range(1, count + 1)):
            members = np.argwhere(groups[box] == g) + [box[0].start, box[1].start]
            if len(members) * self.grid.res < .3:  # narrower than the body plus margins: a gap in the returns
                continue
            points = self.grid.point(members)
            centre = points[np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1))]
            if any(np.linalg.norm(centre - v) < .4 for v in self.visited):
                continue
            near = np.linalg.norm(self.grid.point(cells) - centre, axis=1) < .3
            if near.any():
                out.append((centre, float(costs[near].min()), len(members) * self.grid.res))
        return out

    def explore(self, seek=None):
        """Visit frontiers until none is left. `seek()` may end the tour early by returning something true."""
        reached, found = 0, None
        self.observe()
        while True:  # no time limit; ends because every frontier is visited at most once
            found = seek() if seek else None
            if found:
                reason = 'found'
                break
            options = self.frontiers(self._known())
            if not options:
                reason = 'nothing_left'
                break

            def price(option):  # path length, with a preference for wide openings and for going straight on
                centre, cost, width = option
                bearing = math.atan2(*(centre - self.pose[:2])[::-1]) - self.pose[2]
                return cost - .3 * min(width, 2.) + .3 * (1. - math.cos(bearing))
            centre, cost, _ = min(options, key=price)
            status = self.go_to(centre, reach=.25)
            self.visited.append(centre)  # seen from as close as NIMO gets, or unreachable: never twice
            reached += status == 'complete'
            self._event('frontier', at=centre.round(2).tolist(), path_m=round(cost, 2), status=status)
            if self.dead_end():
                self.leave_dead_end()
        free = float((self.grid.labels() == FREE).sum() * self.grid.res ** 2)
        return self._event('explore', status='complete', reason=reason, frontiers_reached=reached, mapped_m2=round(free, 1), found=found)

    def search(self, color):
        """Explore until the camera sees `color`; the caller can then run the existing approach skill."""
        looked = []

        def seek():
            looked.append(self.pose[:2].copy())
            for _ in range(6):  # the camera sees about 60 degrees ahead: look around once at every stop
                target = self.robot.look(color)
                if target is not None:
                    return target
                if not self.can_turn():
                    return None
                self._run({'kind': 'turn', 'angle_rad': math.pi / 3})
        found = self.explore(seek)['found']
        while not found:
            # the LiDAR maps corners the camera never faced: also look from known floor far from every earlier look
            _, _, cost, _ = self._known()
            cells = np.array(list(cost))
            points = self.grid.point(cells)
            fresh = np.min([np.linalg.norm(points - v, axis=1) for v in looked], axis=0) > .9
            if not fresh.any():
                break
            goal = points[fresh][int(np.argmin(np.array(list(cost.values()))[fresh]))]
            looked.append(goal)
            if self.go_to(goal) == 'complete':
                found = seek()
        return self._event('search', color=color, status='complete' if found else 'not_found', target=found)

    def remember(self, name):
        self.observe()
        self.places[name] = self.pose[:2].tolist()
        return self._event('remember', status='complete', place=name)

    def go_place(self, name):
        self.observe()
        if name not in self.places:
            return self._event('go_place', status='unknown_place', place=name, known=sorted(self.places))
        return self._event('go_place', place=name, status=self.go_to(self.places[name]))

    def home(self):
        return self.go_place('home')

    def patrol(self, rounds=1):
        results = [self.go_place(name)['status'] for _ in range(rounds) for name in self.places]
        return self._event('patrol', status='complete' if set(results) == {'complete'} else 'incomplete', legs=results)

    # -- storage -------------------------------------------------------------------------------------------
    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'map.tmp').open('wb') as out:
            np.savez_compressed(out, logodds=self.grid.logodds, correction=self.correction, trail=np.asarray(self.trail),
                                bumps=np.asarray(self.grid.bumps).reshape(-1, 2), seen=self.grid.seen, visited=np.asarray(self.visited).reshape(-1, 2), places=json.dumps(self.places))
        (folder / 'map.tmp').replace(folder / 'map.npz')
        (folder / 'log.json').write_text(json.dumps(self.events, indent=1))

    def load(self, folder):
        """Reuse a saved map only if the current scan fits it (the odometry may have restarted since). True if reused."""
        data = np.load(Path(folder) / 'map.npz')
        odom, angles, ranges = self.robot.observe()
        self.scan, fresh = (np.asarray(angles, float), np.asarray(ranges, float)), (self.grid.logodds, self.correction)
        if data['logodds'].shape != self.grid.logodds.shape:  # saved with another map size
            return False
        self.grid.logodds, self.correction = data['logodds'], data['correction']
        if self.match(self._to_map(np.asarray(odom, float)[:3])) < .4:
            self.grid.logodds, self.correction = fresh
            return False
        self.grid.bumps = data['bumps'].tolist() if 'bumps' in data else []
        self.grid.seen = data['seen'] if 'seen' in data else self.grid.seen
        self.grid.add_chairs(())
        self.trail, self.visited, self.places = data['trail'].tolist(), list(data['visited']), json.loads(str(data['places']))
        return True

    def draw(self, path):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(np.array([.75, 1., .1])[self.grid.labels().T], cmap='gray', origin='lower', vmin=0, vmax=1, extent=[-self.grid.half, self.grid.half] * 2)
        trail = np.asarray(self.trail)
        ax.plot(trail[:, 0], trail[:, 1], '.-', color='#2a78d6', lw=1, ms=3)
        for name, (x, y) in self.places.items():
            ax.plot(x, y, '*', color='#eb6834', ms=11)
            ax.annotate(name, (x, y), fontsize=8, color='#eb6834')
        ax.set_title('grey unknown, white free, black obstacle, blue path', fontsize=8)
        fig.savefig(path, dpi=130, bbox_inches='tight')
        plt.close(fig)


SKILLS = ('surroundings', 'open_space', 'explore', 'search', 'remember', 'go_place', 'patrol', 'home')
