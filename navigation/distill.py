"""Distil the deployed RL + MPC stack into a student policy (behaviour cloning + DAgger) on simulated LiDAR.

Scenes are rooms with clutter, a blocker with one cluttered side, dead ends and corridors; obstacles reach the
controller only through a 450-ray LiDAR converted to circles exactly as on the robot (2-ray sectors, unknown
rays at 1.5 m). The teacher is the runtime configuration of navigation/hardware_service.py.
Usage: python -m navigation.distill OUTDIR [--workers 14]"""
import argparse, json, math, os, time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .control import ShootingMPC, DistilledMPC, StudentPolicy, student_observation, path_length
from .core import advance_kinematics, motor_limits

BUNDLE = Path('navigation/runs/control_campaign_v4/candidate_bundle.json')
RAYS, UNKNOWN_M, KINDS = 450, 1.5, ('room', 'side', 'trap', 'corridor')
SECTOR_SPAN = 3.  # circle radius = 3 cm + range * sin(SECTOR_SPAN ray steps): hardware_io.feedback uses 2 rays + 1


def scan(pose, circles, box, rng=None, dropout=0.):
    """Ranges from the pose to true circles and the room walls (axis-aligned box), robot frame."""
    angles = np.arange(RAYS) * (2 * math.pi / RAYS) - math.pi
    world = angles + pose[2]
    d = np.column_stack((np.cos(world), np.sin(world)))
    with np.errstate(divide='ignore'):
        tx = np.where(d[:, 0] > 0, (box[1] - pose[0]) / d[:, 0], (box[0] - pose[0]) / d[:, 0])
        ty = np.where(d[:, 1] > 0, (box[3] - pose[1]) / d[:, 1], (box[2] - pose[1]) / d[:, 1])
    best = np.minimum(np.abs(tx), np.abs(ty))
    for cx, cy, r in circles:
        o = pose[:2] - [cx, cy]
        b = d @ o
        disc = b * b - (o @ o - r * r)
        hit = disc >= 0
        t = -b - np.sqrt(np.where(hit, disc, 0.))
        best = np.where(hit & (t > 0) & (t < best), t, best)
    best = np.where(best < 8., best, np.inf)
    if rng is not None and dropout:
        best[rng.random(RAYS) < dropout] = np.inf  # dark / shiny surfaces return nothing
    return angles, best


def lidar_circles(pose, circles, box, rng=None, dropout=0.):
    """hardware_io conversion: 2-ray sectors -> one circle; no return -> obstacle at UNKNOWN_M."""
    angles, ranges = scan(pose, circles, box, rng, dropout)
    ranges = np.where(np.isfinite(ranges), ranges, UNKNOWN_M)
    idx = np.arange(RAYS).reshape(-1, 2)
    dist = ranges[idx].min(axis=1)
    a = angles[idx].mean(axis=1) + pose[2]
    out = np.zeros((len(dist), 5))
    out[:, 0] = pose[0] + dist * np.cos(a)
    out[:, 1] = pose[1] + dist * np.sin(a)
    out[:, 2] = .03 + dist * math.sin((angles[1] - angles[0]) * SECTOR_SPAN)
    return out


def scene(kind, rng):
    """(true circles [(x, y, r)], room box [xmin, xmax, ymin, ymax], goal xy) in the robot's start frame."""
    goal = np.array([rng.uniform(1.2, 3.), 0.])
    circles = []
    if kind == 'side':  # blocker ahead, clutter on one side, the other side open
        crowded, bx = rng.choice((-1., 1.)), rng.uniform(.8, 1.4)
        circles.append((bx, rng.uniform(-.08, .08), rng.uniform(.12, .2)))
        circles += [(rng.uniform(bx - .6, bx + .8), crowded * rng.uniform(.25, .8), rng.uniform(.03, .1)) for _ in range(rng.integers(6, 12))]
        goal[0] = max(goal[0], bx + .7)
    elif kind == 'trap':  # the cluttered side looks free for ~2 s, then closes
        crowded, bx = rng.choice((-1., 1.)), rng.uniform(1., 1.4)
        circles.append((bx, -crowded * rng.uniform(.05, .2), rng.uniform(.15, .22)))
        circles += [(rng.uniform(bx + .3, bx + 1.1), crowded * rng.uniform(.25, .9), rng.uniform(.03, .08)) for _ in range(rng.integers(8, 14))]
        circles += [(rng.uniform(bx - .4, bx + .2), crowded * rng.uniform(.5, .9), rng.uniform(.03, .08)) for _ in range(rng.integers(2, 5))]
        goal[0] = max(goal[0], bx + 1.)
    elif kind == 'corridor':
        w = rng.uniform(.32, .6)
        box = [-rng.uniform(.4, 1.), goal[0] + rng.uniform(.5, 2.), -w, w]
        circles += [(rng.uniform(.6, goal[0] - .3), rng.choice((-1., 1.)) * (w - .05), rng.uniform(.03, .08)) for _ in range(rng.integers(0, 3))]
        return circles, box, goal
    elif kind == 'gap':  # a wall of obstacles across the way with one 40-55 cm opening
        bx, y0, width = rng.uniform(.8, 1.4), rng.uniform(-.6, .6), rng.uniform(.40, .55)
        for y in np.arange(-2.4, 2.4, .12):
            if abs(y - y0) > width / 2 + .05:
                circles.append((bx + rng.uniform(-.03, .03), y, .05))
        goal = np.array([bx + rng.uniform(.7, 1.6), rng.uniform(-.8, .8)])
        return circles, [-1., goal[0] + 1., -2.5, 2.5], goal
    elif kind == 'open':  # no obstacles: what the path-following expert trains on
        goal = np.array([rng.uniform(.8, 3.), rng.uniform(-1.5, 1.5)])
        return circles, [-2., goal[0] + 2., min(-2., goal[1] - 2.), max(2., goal[1] + 2.)], goal
    else:  # room with random clutter, sometimes a sideways goal
        circles += [(rng.uniform(.4, 3.2), rng.uniform(-1.3, 1.3), rng.uniform(.03, .25)) for _ in range(rng.integers(2, 10))]
        if rng.random() < .4:
            goal = np.array([rng.uniform(.6, 2.5), rng.uniform(-1.2, 1.2)])
    box = [-rng.uniform(.4, 1.5), max(goal[0], max([c[0] for c in circles], default=0)) + rng.uniform(.6, 2.),
           -rng.uniform(1.1, 2.5), rng.uniform(1.1, 2.5)]
    box[2], box[3] = min(box[2], goal[1] - .5), max(box[3], goal[1] + .5)
    return circles, box, goal


def reachable(circles, box, goal, cfg):
    """Can the footprint (radius + 5 cm margin) reach the goal at all? Goal clear of every obstacle and a grid path
    from the start that does not detour around an enclosure (unreachable cells cost straight line + 5 m)."""
    walls = [(x, y, .01) for x in np.arange(box[0], box[1], .05) for y in (box[2], box[3])]
    walls += [(x, y, .01) for y in np.arange(box[2], box[3], .05) for x in (box[0], box[1])]
    allc = np.array([[x, y, r, 0., 0.] for x, y, r in list(circles) + walls])
    gap = np.linalg.norm(allc[:, :2] - goal, axis=1) - allc[:, 2] - cfg.robot_radius
    if gap.min() <= cfg.margin + .01:
        return False
    return float(path_length(goal, [0., 0.], [[0., 0.]], allc, cfg)[0]) < np.linalg.norm(goal) + 4.9


def make_tasks():
    import torch
    from .tasks import load_motion_bundle
    torch.set_num_threads(1)
    task, _ = load_motion_bundle(BUNDLE)
    task.navigation.policy_config = task.config
    task.config = replace(task.config, max_speed=1., max_yaw_rate=.5, waypoint_radius=.06, robot_radius=.136, margin=.05, half_extents=(.105, .085))
    task.navigation.config = task.config
    mpc = {k: v for k, v in task.navigation.execution['control'].items() if k != 'kind'}
    teacher = ShootingMPC(**{**mpc, 'cost_to_go': True, 'reference_weight': 1.})
    task.navigation.control = teacher
    return task, teacher


class Recorder:
    """Labels every visited state with the teacher's command; executes teacher (prob. beta) or student."""
    def __init__(self, teacher, student, beta, rng):
        self.teacher, self.student, self.beta, self.rng = teacher, student, beta, rng
        self.rows = []

    def reset(self):
        pass

    def refine(self, reference, state, route, circles, cfg):
        out, info = self.teacher.refine(reference, state, route, circles, cfg)
        if info['status'] == 'ok':
            self.rows.append((student_observation(state, route, circles, cfg), out[:2] / cfg.max_speed))
        if self.student is None or self.rng.random() < self.beta:
            return out, info
        return self.student.refine(reference, state, route, circles, cfg)


def episode(task, kind, seed, control, max_steps=301):  # benchmark horizon: the 30 s the published tables used; the robot itself has none
    rng = np.random.default_rng(seed)
    for _ in range(50):
        circles, box, goal = scene(kind, rng)
        truth = np.array([[x, y, r, 0., 0.] for x, y, r in circles]).reshape(-1, 5)
        state, now = np.zeros(6), 1000.
        task.navigation.control = control
        seen = lidar_circles(state[:3], circles, box, rng, .02)
        try:
            if kind in ('room', 'open', 'gap') and goal[1]:
                task.navigate_to(goal, state, seen, now=now)
            else:
                task.move(float(goal[0]), state, seen, now=now)
            break
        except ValueError:
            continue
    else:
        return {'status': 'rejected'}
    feasible = reachable(circles, box, goal, task.config)
    minimum, status, ticks = 9., 'timeout', []
    for i in range(max_steps):
        now += .1
        seen = lidar_circles(state[:3], circles, box, rng, .02)
        started = time.perf_counter()
        cmd, info = task.command(state, seen, stamp=now, now=now, perception_valid=True)
        ticks.append(time.perf_counter() - started)
        if info['status'] != 'running':
            status = info['status']; break
        state, _, gap = advance_kinematics(state, motor_limits(cmd, state[3:], task.config), truth, task.config)
        c, sn = abs(math.cos(state[2])), abs(math.sin(state[2])); hx, hy = task.config.half_extents
        ex, ey = c * hx + sn * hy, sn * hx + c * hy  # rotated rectangle's reach along the room axes
        gap = min(gap, state[0] - box[0] - ex, box[1] - state[0] - ex, state[1] - box[2] - ey, box[3] - state[1] - ey)
        minimum = min(minimum, gap)
        if gap <= 0:
            status = 'true_collision'; break
    return {'status': status, 'reachable': feasible, 'min_gap': minimum, 't': (i + 1) * .1, 'tick_ms': 1000 * float(np.median(ticks)) if ticks else 0., 'ticks_ms': [1000 * t for t in ticks]}


def collect(args):
    kind, seed, beta, student_path = args
    task, teacher = WORKER
    student = None if student_path is None else DistilledMPC(teacher, StudentPolicy(student_path))
    rec = Recorder(teacher, student, beta, np.random.default_rng(seed + 7))
    result = episode(task, kind, seed, rec)
    return result, rec.rows


def evaluate(args):
    kind, seed, student_path = args
    task, teacher = WORKER
    control = teacher if student_path is None else DistilledMPC(teacher, StudentPolicy(student_path))
    result = episode(task, kind, seed, control)
    if student_path is not None:
        result['fallback'] = control.fallbacks / max(control.checked, 1)
    return result


def init():
    global WORKER
    WORKER = make_tasks()


def train(x, y, out, epochs=60, hidden=128, seed=0):
    import torch
    torch.manual_seed(seed)
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    mean, std = x.mean(0), x.std(0) + 1e-3
    X, Y = torch.tensor((x - mean) / std), torch.tensor(np.clip(y, -.999, .999))
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
                              torch.nn.Linear(hidden, 2), torch.nn.Tanh())
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    order = np.random.default_rng(seed).permutation(len(X)); cut = int(.95 * len(X))
    tr, va = order[:cut], order[cut:]
    for epoch in range(epochs):
        perm = tr[np.random.default_rng(epoch).permutation(len(tr))]
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            loss = torch.nn.functional.mse_loss(net(X[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        val = float(torch.nn.functional.mse_loss(net(X[va]), Y[va]))
    linear = [m for m in net if isinstance(m, torch.nn.Linear)]
    np.savez(out, mean=mean, std=std, **{f'w{i}': m.weight.detach().numpy().T.astype(np.float64) for i, m in enumerate(linear)},
             **{f'b{i}': m.bias.detach().numpy().astype(np.float64) for i, m in enumerate(linear)})
    return val


def summary(rows):
    ok = [r for r in rows if r['status'] == 'complete']
    out = {s: sum(r['status'] == s for r in rows) for s in sorted({r['status'] for r in rows})}
    if all('reachable' in r for r in rows):
        feasible = [r for r in rows if r['reachable']]
        out['complete_of_reachable'] = f"{sum(r['status'] == 'complete' for r in feasible)}/{len(feasible)}"
        out['blocked_reported_of_unreachable'] = f"{sum(r['status'] == 'goal_blocked' for r in rows if not r['reachable'])}/{len(rows) - len(feasible)}"
    out['median_min_gap_cm'] = round(100 * float(np.median([r['min_gap'] for r in ok])), 1) if ok else None
    out['median_time_s'] = round(float(np.median([r['t'] for r in ok])), 1) if ok else None
    ticks = np.concatenate([r['ticks_ms'] for r in rows if r.get('ticks_ms')])
    out['tick_ms_median_p95_max'] = [round(float(v), 1) for v in np.percentile(ticks, [50, 95, 100])]
    if any('fallback' in r for r in rows):
        out['fallback_rate'] = round(float(np.mean([r['fallback'] for r in rows if 'fallback' in r])), 3)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--workers', type=int, default=14)
    parser.add_argument('--episodes', type=int, default=1600, help='teacher episodes; each DAgger round uses half')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--eval', type=int, default=100, help='held-out episodes per scene kind')
    a = parser.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    x, y, log = [], [], []
    with Pool(a.workers, initializer=init) as pool:
        student = None
        for r, beta in enumerate([1.] + [.5, .2, 0.][:a.rounds]):
            n = a.episodes if r == 0 else a.episodes // 2
            jobs = [(KINDS[i % len(KINDS)], 10_000 * (r + 1) + i, beta, student) for i in range(n)]
            started = time.time()
            results = pool.map(collect, jobs, chunksize=4)
            for _, rows in results:
                for o, l in rows:
                    x.append(o); y.append(l)
            student = str(out / f'student_r{r}.npz')
            val = train(x, y, student)
            log.append({'round': r, 'beta': beta, 'episodes': n, 'samples': len(x), 'val_mse': val,
                        'rollouts': summary([res for res, _ in results]), 'minutes': round((time.time() - started) / 60, 1)})
            print(json.dumps(log[-1]), flush=True)
        report = {'rounds': log}
        for name, path in (('teacher', None), ('student', student)):
            for kind in KINDS:
                rows = pool.map(evaluate, [(kind, 900_000 + i, path) for i in range(a.eval)], chunksize=2)
                report.setdefault(name, {})[kind] = summary(rows)
                print(name, kind, json.dumps(report[name][kind]), flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
