"""Train OA then Coordinator with anticipatory rewards; freeze selection before tests."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

from .ablate_coordinator_state import dump
from .core import Config
from .environment import NavigationEnvironment
from .rewards import MOTOR, ANTICIPATORY, WARM
from .sac import SAC
from .train import expert_policies, sha256

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs/avoidance_authority_v2'
BASE = ROOT / 'runs/motor_role_campaign_v1'
INCUMBENT = ROOT / 'runs/coordinator_state_ablation_v1/full47_seed7/final.pt'
CFG = Config()
SEEDS = (42, 7, 123)
UPDATES = 80000


def encounter_reset(env, seed):
    """Training-only static encounter; no final-case mining or dynamics changes."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(-.6, .6)
    route = np.array([[1.2, y], [2.4, rng.uniform(-.6, .6)]])
    tangent = route[0] / np.linalg.norm(route[0])
    normal = np.array([-tangent[1], tangent[0]])
    speed = rng.uniform(.12, .28)
    state = np.array([0., 0, np.arctan2(tangent[1], tangent[0]), speed, 0, 0])
    stop = speed * CFG.sensor_timeout + speed**2 / (2 * CFG.acceleration)
    for _ in range(1000):
        center = rng.uniform(.4, .6) * route[0] + rng.uniform(-.25, .25) * normal
        gaps = np.linalg.norm(np.vstack(([0., 0.], route)) - center, axis=1) - .15 - CFG.robot_radius
        if (gaps > CFG.margin + CFG.waypoint_radius).all() and gaps[0] > stop + CFG.margin:
            return env.reset(seed, route=route, state=state, circles=[[*center, .15, 0., 0.]])
    raise ValueError('Could not sample a reachable braking encounter')


def choose(records):
    baseline = records[0]
    eligible = [r for r in records if r['success'] >= baseline['success'] and r['collision'] <= baseline['collision']]
    return max(eligible, key=lambda r: (r['success'], -r['collision'], -r['timeout']))


def load(path, stage):
    # Profile is explicit per checkpoint; only known motor reward profiles transfer.
    ck = torch.load(path, weights_only=True, map_location='cpu')
    if ck.get('reward_profile') not in (MOTOR, ANTICIPATORY, WARM):
        raise ValueError('Unexpected expert reward profile')
    return SAC.load(path, stage, asdict(CFG), reward_profile=ck['reward_profile'])


def worker(stage, seed):
    plan = json.loads((OUT/'plan.json').read_text())
    assert stage in ('oa', 'coordinator') and seed in SEEDS and plan['updates_per_run'] == UPDATES
    torch.set_num_threads(1)
    selected = json.loads((OUT/'oa_selection.json').read_text()) if stage == 'coordinator' else None
    oa_path = Path(selected['checkpoint']) if selected else None
    pf, oa = expert_policies(BASE/'pf/final.pt', oa_path, CFG, reward_profile=ANTICIPATORY) if selected else (None, None)
    env = NavigationEnvironment(stage, config=CFG, path_policy=pf, avoidance_policy=oa, reward_profile=ANTICIPATORY)
    agent = SAC(stage, seed=seed)
    agent.reward_profile = ANTICIPATORY
    rng = np.random.default_rng(seed)
    run = OUT/f'{stage}_seed{seed}'
    run.mkdir()
    updates = steps = episode = 0
    episode_seed = 1000000 + seed * 10000
    obs, _ = env.reset(episode_seed)
    with (run/'episodes.jsonl').open('x') as log:
        while updates < UPDATES:
            action = rng.uniform(-1, 1, agent.action_dim) if steps < 256 else agent.act(obs, evaluate=False)
            next_obs, reward, terminal, truncated, info = env.step(action)
            assert info['safety_reason'] != 'collision_guard'
            agent.remember(obs, action, reward, next_obs, terminal)
            updates += agent.update(64) is not None
            steps += 1
            obs = next_obs
            if terminal or truncated:
                log.write(json.dumps({'episode': episode, 'steps': steps, 'updates': updates,
                                      'success': info['success'], 'collision': info['collision'], 'timeout': truncated,
                                      'encounter': bool(episode % 2)})+'\n')
                log.flush()
                episode += 1
                episode_seed = 1000000 + seed * 10000 + episode
                obs, _ = encounter_reset(env, episode_seed) if episode % 2 else env.reset(episode_seed)
            if updates and updates % 10000 == 0:
                print(stage, seed, updates, flush=True)
    assert updates == UPDATES and steps == UPDATES + 63
    metadata = {'training_seed': seed, 'gradient_updates': updates, 'environment_steps': steps,
                'completed_episodes': episode, 'curriculum': 'alternating nominal/static-braking-encounter',
                'expert_sha256': {'pf': sha256(BASE/'pf/final.pt'), 'oa': sha256(oa_path)} if selected else {},
                'simulation_only': True}
    agent.save(run/'final.pt', config=asdict(CFG), metadata=metadata)
    dump(run/'training.json', metadata)
    print('complete', stage, seed, flush=True)


def assess(oa_path, coordinator_path, seeds, reward_profile=ANTICIPATORY):
    pf = load(BASE/'pf/final.pt', 'pf').act
    oa = load(oa_path, 'oa').act
    coordinator = load(coordinator_path, 'coordinator').act if coordinator_path else None
    records = []
    for seed in seeds:
        env = NavigationEnvironment('coordinator', config=CFG, path_policy=pf, avoidance_policy=oa, reward_profile=reward_profile)
        obs, _ = env.reset(seed)
        while True:
            action = coordinator(obs) if coordinator else np.zeros(9)
            obs, _, terminal, truncated, info = env.step(action, navigation_action=env._advice[1] if coordinator is None else None)
            assert info['safety_reason'] != 'collision_guard'
            if terminal or truncated:
                break
        records.append({'seed': seed, 'success': info['success'], 'collision': info['collision'], 'timeout': truncated,
                        'steps': info['steps'], 'minimum_clearance': info['minimum_clearance']})
    return {'oa_checkpoint': str(oa_path), 'oa_sha256': sha256(oa_path),
            'coordinator_checkpoint': str(coordinator_path) if coordinator_path else None,
            'coordinator_sha256': sha256(coordinator_path) if coordinator_path else None,
            **{k: sum(r[k] for r in records) for k in ('success', 'collision', 'timeout')}, 'cases': records}


def train_stage(stage):
    jobs = []
    for seed in SEEDS:
        with (OUT/f'{stage}_seed{seed}.log').open('x') as log:
            jobs.append(subprocess.Popen([sys.executable, '-m', 'navigation.improve_avoidance', '--worker', stage, str(seed)], stdout=log, stderr=subprocess.STDOUT))
    codes = [job.wait() for job in jobs]
    if any(codes):
        raise RuntimeError(f'Failed {stage} training: {codes}; inspect preserved logs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', nargs=2, metavar=('STAGE', 'SEED'))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker[0], int(args.worker[1]))
        return
    if OUT.exists():
        raise ValueError('Preserve historical runs: output already exists')
    plan = {'training_seeds': list(SEEDS), 'updates_per_run': UPDATES, 'batch_size': 64, 'warmup_steps': 256,
            'curriculum': 'alternating nominal and feasible static encounter with initial forward speed .12..28m/s',
            'development_seeds': list(range(91001, 91129)), 'final_seeds': list(range(93001, 93257)),
            'reward_profile': ANTICIPATORY, 'config': asdict(CFG),
            'selection': 'Include incumbent first; require >= baseline successes and <= baseline collisions; maximize success then minimize collisions/timeouts; insertion order breaks ties.',
            'stages': '3 OA runs -> select OA on development -> 3 Coordinator runs with selected frozen OA -> select bundle on development -> freeze -> final evaluation.',
            'scope': 'Rewards, curricula and compute differ from baseline; no causal attribution to reward alone. No collision shield or hardware.',
            'baseline_sha256': {'pf': sha256(BASE/'pf/final.pt'), 'oa': sha256(BASE/'oa/final.pt'), 'coordinator': sha256(INCUMBENT)},
            'source_sha256': {f.name: sha256(f) for f in ROOT.glob('*.py')}}
    OUT.mkdir(parents=True)
    dump(OUT/'plan.json', plan)
    snapshot = OUT/'source_snapshot'
    snapshot.mkdir()
    for f in ROOT.glob('*.py'):
        shutil.copy2(f, snapshot/f.name)
    train_stage('oa')
    torch.set_num_threads(1)
    development = [assess(BASE/'oa/final.pt', None, plan['development_seeds'])]
    development[0]['checkpoint'] = str(BASE/'oa/final.pt')
    for seed in SEEDS:
        path = OUT/f'oa_seed{seed}/final.pt'
        record = assess(path, None, plan['development_seeds'])
        record.update(training_seed=seed, checkpoint=str(path))
        development.append(record)
        print('dev OA', seed, record['success'], record['collision'], record['timeout'], flush=True)
    dump(OUT/'oa_development.json', development)
    selected_oa = choose(development)
    dump(OUT/'oa_selection.json', selected_oa)
    print('selected OA', selected_oa['checkpoint'], flush=True)
    train_stage('coordinator')
    oa_path = Path(selected_oa['checkpoint'])
    development = [assess(BASE/'oa/final.pt', INCUMBENT, plan['development_seeds'])]
    for seed in SEEDS:
        path = OUT/f'coordinator_seed{seed}/final.pt'
        record = assess(oa_path, path, plan['development_seeds'])
        record['training_seed'] = seed
        development.append(record)
        print('dev Coordinator', seed, record['success'], record['collision'], record['timeout'], flush=True)
    dump(OUT/'coordinator_development.json', development)
    selected_bundle = choose(development)
    dump(OUT/'bundle_selection.json', selected_bundle)  # Freeze both paths before final cases.
    final = {}
    arms = {'incumbent': (BASE/'oa/final.pt', INCUMBENT),
            'old_oa_only': (BASE/'oa/final.pt', None), 'selected_oa_only': (oa_path, None),
            'selected_oa_old_coordinator': (oa_path, INCUMBENT),
            'selected_bundle': (Path(selected_bundle['oa_checkpoint']), Path(selected_bundle['coordinator_checkpoint']))}
    for arm, paths in arms.items():
        final[arm] = assess(*paths, plan['final_seeds'])
        print('final', arm, final[arm]['success'], final[arm]['collision'], final[arm]['timeout'], flush=True)
    for name, digest in plan['source_sha256'].items():
        assert sha256(ROOT/name) == digest
    assert sha256(BASE/'pf/final.pt') == plan['baseline_sha256']['pf']
    assert sha256(BASE/'oa/final.pt') == plan['baseline_sha256']['oa']
    assert sha256(INCUMBENT) == plan['baseline_sha256']['coordinator']
    dump(OUT/'final.json', final)


if __name__ == '__main__':
    main()
