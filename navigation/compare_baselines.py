"""Navigation baselines on identical held-out simulated-LiDAR scenes (seeds 900000+, 100 per kind).

python -m navigation.compare_baselines OUTDIR [--n 100] [--workers 14] [--experts NPZ --arms experts_safety ...]
"""
import argparse, json, math
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from . import distill
from .control import DistilledMPC, ExpertsPolicy, StudentPolicy, student_observation, bounded_velocity

RUNS = Path(__file__).parent / 'runs'
KINDS = distill.KINDS + ('gap',)
W = None
EXPERTS = RUNS / 'rl_experts_v2/experts.npz'  # --experts swaps in another training seed


def goal_reference(reference, state, route, cfg):
    """Classical reference: full speed straight at the current waypoint (body frame); yaw from the heading controller."""
    if route.complete:
        return np.zeros(3)
    d = route.points[min(route.index, len(route.points) - 1)] - state[:2]
    c, s = math.cos(state[2]), math.sin(state[2])
    body = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    return np.r_[body / max(np.linalg.norm(body), 1e-9) * cfg.max_speed, reference[2]]


class GoalMPC:  # MPC with a naive go-to-goal reference: no learning at all
    def __init__(self, mpc): self.mpc = mpc
    def reset(self): pass
    def refine(self, reference, state, route, circles, cfg):
        return self.mpc.refine(goal_reference(reference, state, route, cfg), state, route, circles, cfg)


class Direct:  # command straight to motor-limit safety (no MPC)
    def __init__(self, policy): self.policy = policy
    def reset(self): pass
    def refine(self, reference, state, route, circles, cfg):
        if route.complete:
            return np.zeros(3), {'status': 'complete'}
        if self.policy is None:
            return bounded_velocity(goal_reference(reference, state, route, cfg), cfg), {'status': 'ok'}
        return np.r_[self.policy(student_observation(state, route, circles, cfg)) * cfg.max_speed, reference[2]], {'status': 'ok'}


def driver():
    from .train_rl_driver import Policy
    return Policy(dict(np.load(RUNS / 'rl_driver_v2/rl_driver.npz')), None, False)


ARMS = {
    'goal_direct': lambda mpc: Direct(None),
    'goal_mpc': lambda mpc: GoalMPC(mpc),
    'old_rl_mpc_every_tick': lambda mpc: mpc,
    'student_check': lambda mpc: DistilledMPC(mpc, StudentPolicy(RUNS / 'distill_v1/student.npz')),
    'single_rl_alone': lambda mpc: Direct(driver()),
    'single_rl_safety': lambda mpc: DistilledMPC(mpc, driver(), fallback_to_proposal=True),
    'experts_alone': lambda mpc: Direct(ExpertsPolicy(EXPERTS)),
    'experts_safety_no_escape': lambda mpc: DistilledMPC(mpc, ExpertsPolicy(EXPERTS),
                                                         fallback_to_proposal=True, stall_ticks=10**9),
    'experts_safety': lambda mpc: DistilledMPC(mpc, ExpertsPolicy(EXPERTS), fallback_to_proposal=True),
}


def init():
    global W
    W = distill.make_tasks()


def run(job):
    arm, kind, seed = job
    task, mpc = W
    control = ARMS[arm](mpc)
    r = distill.episode(task, kind, seed, control)
    r['fallback'] = control.fallbacks / max(control.checked, 1) if isinstance(control, DistilledMPC) else (1. if arm.endswith('mpc') or arm == 'old_rl_mpc_every_tick' else 0.)
    r.pop('ticks_ms', None)
    return arm, kind, seed, r


def table(rows):
    out = {}
    for arm in ARMS:
        for kind in KINDS + ('all',):
            rs = [r for a, k, _, r in rows if a == arm and (k == kind or kind == 'all')]
            reach = [r for r in rs if r['reachable']]
            done = [r for r in reach if r['status'] == 'complete']
            out.setdefault(arm, {})[kind] = {
                'complete_of_reachable': [len(done), len(reach)],
                'true_collision': sum(r['status'] == 'true_collision' for r in rs),
                'motor_safety_stop': sum(r['status'] == 'collision' for r in rs),
                'timeout': sum(r['status'] == 'timeout' for r in rs),
                'goal_blocked_of_unreachable': [sum(r['status'] == 'goal_blocked' for r in rs if not r['reachable']), len(rs) - len(reach)],
                'median_time_s': round(float(np.median([r['t'] for r in done])), 2) if done else None,
                'median_min_gap_cm': round(100 * float(np.median([r['min_gap'] for r in rs])), 1),
                'mpc_share': round(float(np.mean([r['fallback'] for r in rs])), 3),
                'tick_ms_median': round(float(np.median([r['tick_ms'] for r in rs])), 2)}
    return out


def main():
    global EXPERTS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--workers', type=int, default=14)
    p.add_argument('--experts', type=Path, default=EXPERTS)
    p.add_argument('--arms', nargs='+', choices=list(ARMS), default=list(ARMS))
    a = p.parse_args()
    EXPERTS = a.experts  # set before the Pool forks, so workers see it
    for arm in set(ARMS) - set(a.arms):
        del ARMS[arm]
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, k, 900000 + i) for arm in ARMS for k in KINDS for i in range(a.n)]
    with Pool(a.workers, initializer=init) as pool:
        rows = pool.map(run, jobs, chunksize=2)
    (a.out / 'episodes.json').write_text(json.dumps([[a_, k, s, {x: (bool(v) if isinstance(v, np.bool_) else v) for x, v in r.items()}] for a_, k, s, r in rows]))
    t = table(rows)
    (a.out / 'table.json').write_text(json.dumps(t, indent=1))
    for arm in ARMS:
        print(arm, json.dumps(t[arm]['all']), flush=True)


if __name__ == '__main__':
    main()
