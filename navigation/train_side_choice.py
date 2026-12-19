"""Retrain OA then Coordinator on LiDAR free sectors so avoidance passes on the clearer side.

Curriculum alternates the old nominal / braking-encounter resets with a new "side" scene: one blocker on
the route, a cluster of small LiDAR-like circles on one random side, the other side open.
python -m navigation.train_side_choice   (writes navigation/runs/side_choice_v1, never overwrites)
NIMO_FAST=1 python -m navigation.train_side_choice   (1 m/s robot config, retrains PF too: runs/side_choice_fast_v1)
"""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

from .control import ShootingMPC
from .core import Config
from .environment import NavigationEnvironment
from .rewards import ANTICIPATORY, MOTOR
from .sac import SAC
from .train import sha256

ROOT = Path(__file__).resolve().parent
FAST = os.environ.get('NIMO_FAST') == '1'
SEEDS = (42, 7, 123)
UPDATES = 150000
MPC = {'fusion': 'axis', 'control': ShootingMPC().contract()}
if FAST:
    # Policies trained directly on the robot's limits: 1 m/s, 0.5 rad/s, measured 17x21 cm body, 5 cm margin.
    OUT = ROOT / 'runs/side_choice_fast_v1'
    CFG = Config(max_speed=1., max_yaw_rate=.5, robot_radius=.135, margin=.05)
    PF = OUT / 'pf_selected.pt'
    RUNTIME = CFG
else:
    OUT = ROOT / 'runs/side_choice_v1'
    CFG = Config()
    PF = ROOT / 'runs/motor_role_campaign_v1/pf/final.pt'
    # MPC/safety/kinematics as on the robot (hardware_service runtime config); policies keep CFG.
    RUNTIME = replace(CFG, max_speed=1., max_yaw_rate=.5, waypoint_radius=.06, robot_radius=.135, margin=.01)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2))


def encounter_reset(env, rng, seed):
    """Old static braking encounter: one obstacle near the first segment, robot already moving."""
    route = np.array([[1.2, rng.uniform(-.6, .6)], [2.4, rng.uniform(-.6, .6)]])
    tangent = route[0] / np.linalg.norm(route[0])
    normal = np.array([-tangent[1], tangent[0]])
    speed = rng.uniform(.12, .35 if FAST else .28)
    state = np.array([0., 0, np.arctan2(tangent[1], tangent[0]), speed, 0, 0])
    stop = speed * CFG.sensor_timeout + speed**2 / (2 * CFG.acceleration)
    for _ in range(1000):
        center = rng.uniform(.4, .6) * route[0] + rng.uniform(-.25, .25) * normal
        gaps = np.linalg.norm(np.vstack(([0., 0.], route)) - center, axis=1) - .15 - CFG.robot_radius
        if (gaps > CFG.margin + CFG.waypoint_radius).all() and gaps[0] > stop + CFG.margin:
            return env.reset(seed, route=route, state=state, circles=[[*center, .15, 0., 0.]])
    raise ValueError('Could not sample a reachable braking encounter')


def side_scene(rng):
    """Blocker on the route, clutter on side `crowded` (+1 left, -1 right); returns (route, circles, crowded, x)."""
    crowded = rng.choice((-1., 1.))
    bx, by = rng.uniform(.9, 1.3), rng.uniform(-.08, .08)
    circles = [[bx, by, rng.uniform(.12, .18), 0., 0.]]
    for _ in range(rng.integers(6, 11)):  # LiDAR returns of furniture: many small circles
        circles.append([rng.uniform(bx - .5, bx + .6), crowded * rng.uniform(.3, .75), rng.uniform(.04, .08), 0., 0.])
    end = rng.uniform(-.15, .15)
    route = np.array([[2.3, end], [3.2, end]])
    return route, np.array(circles), crowded, bx


def side_reset(env, rng, seed):
    for _ in range(1000):
        route, circles, crowded, bx = side_scene(rng)
        anchors = np.vstack(([0., 0.], route))
        gaps = np.linalg.norm(anchors[:, None, :2] - circles[None, :, :2], axis=2) - circles[None, :, 2] - CFG.robot_radius
        if (gaps > CFG.margin + CFG.waypoint_radius).all():
            state = np.array([0., 0., 0., rng.uniform(0., .2), 0., 0.])
            return env.reset(seed, route=route, state=state, circles=circles), crowded, bx
    raise ValueError('Could not sample a reachable side scene')


def reset(env, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == 'side':
        return side_reset(env, rng, seed)
    return (encounter_reset(env, rng, seed) if kind == 'encounter' else env.reset(seed)), None, None


KINDS = ('nominal', 'encounter', 'side', 'side')  # half the episodes are side scenes


def experts(oa_path):
    pf = SAC.load(PF, 'pf', asdict(CFG), reward_profile=torch.load(PF, weights_only=True)['reward_profile']).act
    oa = SAC.load(oa_path, 'oa', asdict(CFG), reward_profile=ANTICIPATORY).act if oa_path else None
    return pf, oa


def worker(stage, seed):
    torch.set_num_threads(1)
    selected = json.loads((OUT / 'oa_selection.json').read_text())['checkpoint'] if stage == 'coordinator' else None
    pf, oa = experts(selected) if selected else (None, None)
    profile = MOTOR if stage == 'pf' else ANTICIPATORY  # PF keeps its original motor profile
    env = NavigationEnvironment(stage, config=CFG, path_policy=pf, avoidance_policy=oa, reward_profile=profile)
    agent = SAC(stage, seed=seed)
    agent.reward_profile = profile
    rng = np.random.default_rng(seed)
    run = OUT / f'{stage}_seed{seed}'
    run.mkdir()
    updates = steps = episode = 0
    base = 2000000 + seed * 100000
    kinds = ('nominal',) if stage == 'pf' else KINDS  # PF only follows routes, no obstacles
    (obs, _), _, _ = reset(env, kinds[0], base)
    with (run / 'episodes.jsonl').open('x') as log:
        while updates < UPDATES:
            action = rng.uniform(-1, 1, agent.action_dim) if steps < 256 else agent.act(obs, evaluate=False)
            next_obs, reward, terminal, truncated, info = env.step(action)
            agent.remember(obs, action, reward, next_obs, terminal)
            updates += agent.update(64) is not None
            steps += 1
            obs = next_obs
            if terminal or truncated:
                log.write(json.dumps({'episode': episode, 'kind': kinds[episode % len(kinds)], 'updates': updates,
                                      'success': info['success'], 'collision': info['collision'], 'timeout': truncated}) + '\n')
                log.flush()
                episode += 1
                (obs, _), _, _ = reset(env, kinds[episode % len(kinds)], base + episode)
            if updates and updates % 25000 == 0:
                print(stage, seed, updates, flush=True)
    metadata = {'training_seed': seed, 'gradient_updates': updates, 'environment_steps': steps,
                'completed_episodes': episode, 'curriculum': '/'.join(kinds), 'simulation_only': True,
                'expert_sha256': {'pf': sha256(PF), 'oa': sha256(selected)} if selected else {}}
    agent.save(run / 'final.pt', config=asdict(CFG), metadata=metadata)
    dump(run / 'training.json', metadata)


def assess(oa_path, coordinator_path, seeds, *, mpc=True, arm=None):
    """Episodes on nominal + side scenes. arm='pf' drives PF advice alone (no learned avoidance) as a baseline."""
    pf, oa = experts(oa_path)
    coordinator = SAC.load(coordinator_path, 'coordinator', asdict(CFG), reward_profile=ANTICIPATORY).act if coordinator_path else None
    records = []
    for seed in seeds:
        for kind in ('nominal', 'side'):
            env = NavigationEnvironment('coordinator', config=CFG, path_policy=pf, avoidance_policy=oa or (lambda o: np.zeros(3)),
                                        reward_profile=ANTICIPATORY, execution=MPC if mpc else None,
                                        runtime_config=RUNTIME if mpc else None)
            (obs, _), crowded, bx = reset(env, kind, seed)
            side = None
            while True:
                if arm == 'pf':
                    obs, _, terminal, truncated, info = env.step(None, navigation_action=env._advice[0])
                elif coordinator is None:
                    obs, _, terminal, truncated, info = env.step(None, navigation_action=env._advice[1])
                else:
                    obs, _, terminal, truncated, info = env.step(coordinator(obs))
                if crowded is not None and side is None and env.state[0] >= bx:
                    side = 'open' if env.state[1] * crowded < 0 else 'crowded'
                if terminal or truncated:
                    break
            records.append({'seed': seed, 'kind': kind, 'success': info['success'], 'collision': info['collision'],
                            'timeout': truncated, 'side': side, 'minimum_clearance': info['minimum_clearance']})
    summary = {}
    for kind in ('nominal', 'side'):
        rows = [r for r in records if r['kind'] == kind]
        summary[kind] = {k: sum(r[k] for r in rows) for k in ('success', 'collision', 'timeout')}
        summary[kind]['cases'] = len(rows)
    side_rows = [r for r in records if r['kind'] == 'side' and r['side']]
    summary['side']['passed_open_side'] = sum(r['side'] == 'open' for r in side_rows)
    summary['side']['passed_blocker'] = len(side_rows)
    return {'oa': str(oa_path) if oa_path else None, 'coordinator': str(coordinator_path) if coordinator_path else None,
            'arm': arm or ('coordinator' if coordinator_path else 'oa_only'), 'mpc': mpc, **summary}


def assess_pf(path, seeds):
    pf = SAC.load(path, 'pf', asdict(CFG), reward_profile=MOTOR).act
    success, steps = 0, []
    for seed in seeds:
        env = NavigationEnvironment('pf', config=CFG, reward_profile=MOTOR)
        obs, _ = env.reset(seed)
        while True:
            obs, _, terminal, truncated, info = env.step(pf(obs))
            if terminal or truncated:
                break
        success += info['success']
        steps.append(info['steps'])
    return {'success': success, 'cases': len(seeds), 'median_steps': float(np.median(steps))}


def score(record):
    s, n = record['side'], record['nominal']
    return (s['success'] + n['success'], -(s['collision'] + n['collision']), s['passed_open_side'])


def train_stage(stage):
    jobs = []
    for seed in SEEDS:
        with (OUT / f'{stage}_seed{seed}.log').open('x') as log:
            jobs.append(subprocess.Popen([sys.executable, '-m', 'navigation.train_side_choice', '--worker', stage, str(seed)],
                                         stdout=log, stderr=subprocess.STDOUT))
    codes = [job.wait() for job in jobs]
    if any(codes):
        raise RuntimeError(f'{stage} training failed: {codes}; see logs in {OUT}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', nargs=2, metavar=('STAGE', 'SEED'))
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker[0], int(args.worker[1]))
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; preserve historical runs')
    dev, final = list(range(91001, 91065)), list(range(93001, 93129))
    OUT.mkdir(parents=True)
    dump(OUT / 'plan.json', {'seeds': SEEDS, 'updates_per_run': UPDATES, 'curriculum': KINDS, 'config': asdict(CFG),
                             'development_seeds': dev, 'final_seeds': final, 'reward_profile': ANTICIPATORY,
                             'selection': 'max successes, then fewest collisions, then open-side passes; dev seeds only (with MPC)',
                             'pf': str(PF), 'pf_sha256': None if FAST else sha256(PF)})  # fast mode trains PF below
    shutil.copytree(ROOT, OUT / 'source_snapshot', ignore=shutil.ignore_patterns('runs', '__pycache__', 'test_*'))
    if FAST:
        train_stage('pf')
        pf_dev = [{**assess_pf(OUT / f'pf_seed{seed}/final.pt', dev), 'checkpoint': str(OUT / f'pf_seed{seed}/final.pt')} for seed in SEEDS]
        for r in pf_dev:
            print('dev PF', json.dumps(r), flush=True)
        dump(OUT / 'pf_development.json', pf_dev)
        best = max(pf_dev, key=lambda r: (r['success'], -r['median_steps']))
        shutil.copy2(best['checkpoint'], PF)
    train_stage('oa')
    torch.set_num_threads(1)
    oa_dev = []
    for seed in SEEDS:
        record = assess(OUT / f'oa_seed{seed}/final.pt', None, dev)
        oa_dev.append({**record, 'checkpoint': str(OUT / f'oa_seed{seed}/final.pt')})
        print('dev OA', seed, json.dumps({k: record[k] for k in ('nominal', 'side')}), flush=True)
    dump(OUT / 'oa_development.json', oa_dev)
    dump(OUT / 'oa_selection.json', max(oa_dev, key=score))
    train_stage('coordinator')
    oa_path = Path(json.loads((OUT / 'oa_selection.json').read_text())['checkpoint'])
    co_dev = []
    for seed in SEEDS:
        record = assess(oa_path, OUT / f'coordinator_seed{seed}/final.pt', dev)
        co_dev.append(record)
        print('dev Coordinator', seed, json.dumps({k: record[k] for k in ('nominal', 'side')}), flush=True)
    dump(OUT / 'coordinator_development.json', co_dev)
    chosen = max(co_dev, key=score)
    dump(OUT / 'bundle_selection.json', chosen)
    coordinator = Path(chosen['coordinator'])
    results = {'pf_plus_mpc_baseline': assess(oa_path, None, final, arm='pf'),
               'oa_only_mpc': assess(oa_path, None, final),
               'selected_mpc': assess(oa_path, coordinator, final),
               'selected_no_mpc': assess(oa_path, coordinator, final, mpc=False)}
    for name, record in results.items():
        print('final', name, json.dumps({k: record[k] for k in ('nominal', 'side')}), flush=True)
    dump(OUT / 'final.json', results)
    components = {'pf': (PF, torch.load(PF, weights_only=True)['reward_profile']),
                  'oa': (oa_path, ANTICIPATORY), 'coordinator': (coordinator, ANTICIPATORY)}
    dump(OUT / 'candidate_bundle.json', {
        'scope': 'Simulation candidate: OA/Coordinator see LiDAR free sectors; not hardware validated.',
        'config': asdict(CFG), 'runtime_execution': MPC, 'explicit_control_transfer': True,
        'components': {name: {'path': str(path), 'sha256': sha256(path), 'reward_profile': profile,
                              'policy_execution': {'fusion': 'axis', 'control': None}}
                       for name, (path, profile) in components.items()},
        'final': results['selected_mpc']})


if __name__ == '__main__':
    main()
