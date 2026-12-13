"""Fixed-budget, matched-network environmental-state ablation; simulation only."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

from .core import Config, COORDINATOR_SCHEMA
from .environment import NavigationEnvironment
from .model import Actor
from .rewards import MOTOR
from .sac import SAC, CONTRACT
from .train import expert_policies, sha256

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs/coordinator_state_ablation_v1'
BASE = ROOT / 'runs/motor_role_campaign_v1'
ARMS = ('masked30', 'full47')
SEEDS = (42, 7, 123)
UPDATES = 40440
MASKED_SCHEMA = 'oa_advice_environment_masked_ablation_v1'
CFG = Config()


def observation(obs, arm):
    if arm not in ARMS:
        raise ValueError('Unknown ablation arm')
    result = np.asarray(obs, dtype=np.float32).copy()
    if result.shape != (47,) or not np.isfinite(result).all():
        raise ValueError('Ablation requires finite47-vector')
    if arm == 'masked30':
        result[30:] = 0.
    return result


def choose(records):
    return max(records, key=lambda r: (r['success'], -r['collision'], -r['timeout'], -SEEDS.index(r['training_seed'])))


def dump(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2)


def train(arm, seed):
    plan = json.loads((OUT / 'plan.json').read_text())
    assert seed in SEEDS and arm in ARMS and plan['updates'] == UPDATES
    torch.set_num_threads(1)
    pf, oa = expert_policies(BASE / 'pf/final.pt', BASE / 'oa/final.pt', CFG, reward_profile=MOTOR)
    env = NavigationEnvironment('coordinator', config=CFG, path_policy=pf, avoidance_policy=oa, reward_profile=MOTOR)
    agent = SAC('coordinator', seed=seed)
    agent.reward_profile = MOTOR
    initial_hash = hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in agent.actor.parameters())).hexdigest()
    rng = np.random.default_rng(seed)
    run = OUT / f'{arm}_seed{seed}'
    run.mkdir()
    steps = updates = episode = 0
    obs, _ = env.reset(seed)
    with (run / 'episodes.jsonl').open('x') as log:
        while updates < UPDATES:
            current = observation(obs, arm)
            action = rng.uniform(-1, 1, 9) if steps < 256 else agent.act(current, evaluate=False)
            next_obs, reward, terminal, truncated, info = env.step(action)
            assert info['safety_reason'] != 'collision_guard'
            agent.remember(current, action, reward, observation(next_obs, arm), terminal)
            loss = agent.update(64)
            updates += loss is not None
            steps += 1
            obs = next_obs
            if terminal or truncated:
                log.write(json.dumps({'episode': episode, 'steps': steps, 'updates': updates,
                                      'success': info['success'], 'collision': info['collision'], 'timeout': truncated}) + '\n')
                log.flush()
                episode += 1
                obs, _ = env.reset(seed + episode)
            if updates and updates % 5000 == 0:
                print(arm, seed, updates, flush=True)
    assert updates == UPDATES and steps == UPDATES + 63
    metadata = {'arm': arm, 'seed': seed, 'environment_steps': steps, 'gradient_updates': updates,
                'completed_episodes': episode, 'initial_actor_sha256': initial_hash,
                'experts': plan['expert_sha256'], 'simulation_only': True}
    if arm == 'full47':
        agent.save(run / 'final.pt', config=asdict(CFG), metadata=metadata)
    else:
        # Research-only contract prevents accidental loading without the feature mask.
        with (run / 'final.pt').open('xb') as f:
            torch.save({'contract': CONTRACT, 'stage': 'coordinator_masked_ablation', 'hidden': 64,
                        'config': asdict(CFG), 'reward_profile': MOTOR, 'metadata': metadata,
                        'observation_schema': MASKED_SCHEMA, 'actor': agent.actor.state_dict()}, f)
    dump(run / 'training.json', metadata)
    print('complete', arm, seed, metadata, flush=True)


def policy(path, arm):
    if arm == 'full47':
        return SAC.load(path, 'coordinator', asdict(CFG), reward_profile=MOTOR).act
    ck = torch.load(path, weights_only=True, map_location='cpu')
    assert ck['contract'] == CONTRACT and ck['config'] == asdict(CFG) and ck['reward_profile'] == MOTOR
    expected_stage = 'coordinator' if arm == 'old30' else 'coordinator_masked_ablation'
    assert ck['stage'] == expected_stage
    if arm == 'masked30':
        assert ck['observation_schema'] == MASKED_SCHEMA
    else:
        assert arm == 'old30' and 'observation_schema' not in ck
    model = Actor(30 if arm == 'old30' else 47, 9, ck['hidden']).eval().requires_grad_(False)
    model.load_state_dict(ck['actor'], strict=True)
    def act(obs):
        value = obs[:30] if arm == 'old30' else observation(obs, arm)
        with torch.no_grad():
            return torch.tanh(model(torch.tensor(value)[None])[0])[0].numpy()
    return act


def evaluate(path, arm, seeds, pf, oa):
    act = policy(path, arm) if arm != 'oa_only' else None
    cases = []
    for seed in seeds:
        env = NavigationEnvironment('coordinator', config=CFG, path_policy=pf, avoidance_policy=oa, reward_profile=MOTOR)
        obs, _ = env.reset(seed)
        while True:
            action = act(obs) if act else np.zeros(9)
            obs, _, terminal, truncated, info = env.step(action, navigation_action=env._advice[1] if act is None else None)
            assert info['safety_reason'] != 'collision_guard'
            if terminal or truncated:
                break
        cases.append({'seed': seed, 'success': info['success'], 'collision': info['collision'],
                      'timeout': truncated, 'minimum_clearance': info['minimum_clearance'], 'steps': info['steps']})
    return {'arm': arm, 'checkpoint': str(path) if path else None,
            'checkpoint_sha256': sha256(path) if path else None,
            **{k: sum(c[k] for c in cases) for k in ('success', 'collision', 'timeout')}, 'cases': cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', nargs=2, metavar=('ARM', 'SEED'))
    args = p.parse_args()
    if args.worker:
        train(args.worker[0], int(args.worker[1]))
        return
    if OUT.exists():
        raise ValueError('Preserve historical experiments; output already exists')
    plan = {'arms': list(ARMS), 'training_seeds': list(SEEDS), 'updates': UPDATES,
            'warmup_steps': 256, 'batch_size': 64, 'development_seeds': list(range(81001, 81065)),
            'final_seeds': list(range(82001, 82129)), 'reward_profile': MOTOR, 'config': asdict(CFG),
            'selection': 'Best development successes, then fewer collisions/timeouts, then seed order42,7,123; final checkpoint only.',
            'control': 'Both47-input networks initialized identically per seed; masked30 zeros only indices30:47 in train/eval. Same update/step budgets, frozen experts, reward and motor-only safety.',
            'scope': 'Information ablation, not exact replication of the smaller historical30-input network. Training trajectories/reset counts can differ. No hardware.',
            'expert_sha256': {s: sha256(BASE / s / 'final.pt') for s in ('pf', 'oa')},
            'incumbent_sha256': sha256(BASE / 'coordinator/final.pt'),
            'source_sha256': {f.name: sha256(f) for f in ROOT.glob('*.py')}}
    OUT.mkdir(parents=True)
    dump(OUT / 'plan.json', plan)
    snapshot = OUT / 'source_snapshot'
    snapshot.mkdir()
    for f in ROOT.glob('*.py'):
        shutil.copy2(f, snapshot / f.name)
    jobs = []
    for arm in ARMS:
        for seed in SEEDS:
            with (OUT / f'{arm}_seed{seed}.log').open('x') as log:
                proc = subprocess.Popen([sys.executable, '-m', 'navigation.ablate_coordinator_state', '--worker', arm, str(seed)], stdout=log, stderr=subprocess.STDOUT)
            jobs.append(proc)
    codes = [proc.wait() for proc in jobs]
    if any(codes):
        raise RuntimeError(f'Training failures: {codes}; inspect preserved logs')
    for seed in SEEDS:
        a, b = [json.loads((OUT / f'{arm}_seed{seed}/training.json').read_text()) for arm in ARMS]
        assert a['initial_actor_sha256'] == b['initial_actor_sha256']
        assert a['gradient_updates'] == b['gradient_updates'] == UPDATES
        assert a['environment_steps'] == b['environment_steps'] == UPDATES + 63
    torch.set_num_threads(1)
    pf, oa = expert_policies(BASE / 'pf/final.pt', BASE / 'oa/final.pt', CFG, reward_profile=MOTOR)
    development = []
    selections = {}
    for arm in ARMS:
        records = []
        for seed in SEEDS:
            record = evaluate(OUT / f'{arm}_seed{seed}/final.pt', arm, plan['development_seeds'], pf, oa)
            record['training_seed'] = seed
            records.append(record)
            print('dev', arm, seed, record['success'], record['collision'], record['timeout'], flush=True)
        development.extend(records)
        selections[arm] = choose(records)
    dump(OUT / 'development.json', development)
    dump(OUT / 'selection.json', selections)  # Freeze before examining any final scenario.
    final = {}
    for arm in (*ARMS, 'old30', 'oa_only'):
        path = Path(selections[arm]['checkpoint']) if arm in ARMS else BASE / 'coordinator/final.pt' if arm == 'old30' else None
        final[arm] = evaluate(path, arm, plan['final_seeds'], pf, oa)
        print('final', arm, final[arm]['success'], final[arm]['collision'], final[arm]['timeout'], flush=True)
    for name, digest in plan['source_sha256'].items():
        assert sha256(ROOT / name) == digest
    for name, digest in plan['expert_sha256'].items():
        assert sha256(BASE / name / 'final.pt') == digest
    assert sha256(BASE / 'coordinator/final.pt') == plan['incumbent_sha256']
    dump(OUT / 'final.json', final)


if __name__ == '__main__':
    main()
