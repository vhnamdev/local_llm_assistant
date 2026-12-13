"""Bounded coordinator search; freeze choice on development before new evaluation."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import torch

from .core import Config
from .environment import NavigationEnvironment
from .rewards import POLICY
from .sac import SAC
from .train import expert_policies, sha256

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'runs/policy_reward_campaign_v1'
OUT = ROOT / 'runs/coordinator_improvement_v1'


def choose(records):
    baseline = records[0]
    eligible = [r for r in records if r['collisions'] <= baseline['collisions'] and r['successes'] >= baseline['successes']]
    # Baseline first: keep it on equal outcome counts rather than drifting on ties.
    return max(eligible, key=lambda r: (r['successes'], -r['collisions']))


def evaluate(path, seeds, pf, oa):
    cfg = Config(safety_mode='predictive')  # historical experiment contract
    model = SAC.load(path, 'coordinator', asdict(cfg), reward_profile=POLICY)
    records = []
    for seed in seeds:
        env = NavigationEnvironment('coordinator', path_policy=pf, avoidance_policy=oa, config=cfg, reward_profile=POLICY)
        obs, _ = env.reset(seed)
        for _ in range(300):
            obs, _, terminated, truncated, info = env.step(model.act(obs))
            if terminated or truncated:
                break
        records.append({'seed': seed, **info, 'timeout': truncated})
    return {'checkpoint': str(path), 'checkpoint_sha256': sha256(path), 'cases': records,
            'successes': sum(r['success'] for r in records), 'collisions': sum(r['collision'] for r in records),
            'timeouts': sum(r['timeout'] for r in records)}


def main():
    if OUT.exists():
        raise ValueError('Experiment exists; do not overwrite')
    torch.set_num_threads(1)
    pf_path, oa_path = BASE / 'pf/final.pt', BASE / 'oa/final.pt'
    baseline = BASE / 'coordinator/final.pt'
    plan = {'training_seeds': [42, 7, 123], 'episodes_per_seed': 300, 'horizon': 300,
            'batch_size': 64, 'warmup': 1000, 'reward_profile': POLICY,
            'development_seeds': list(range(40001, 40065)), 'final_seeds': list(range(50001, 50129)),
            'pf_sha256': sha256(pf_path), 'oa_sha256': sha256(oa_path), 'baseline_sha256': sha256(baseline),
            'source_sha256': {p.name: sha256(p) for p in sorted(ROOT.glob('*.py'))},
            'selection': 'Final checkpoint per new seed. Development only: no extra collisions or loss of successes; maximize successes then fewer collisions; baseline on ties, declared seed order on other ties.',
            'scope': 'Training-budget/seed optimization only; frozen experts, rewards, dynamics and Safety. One new final evaluation after frozen selection; no hardware.'}
    pf, oa = expert_policies(pf_path, oa_path, Config(safety_mode='predictive'), reward_profile=POLICY)
    OUT.mkdir()
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=2))
    for seed in plan['training_seeds']:
        run = OUT / f'seed{seed}'
        cmd = [sys.executable, '-u', '-m', 'navigation.train', '--stage', 'coordinator', '--run-dir', str(run),
               '--episodes', '300', '--max-steps', '300', '--batch-size', '64', '--warmup', '1000',
               '--seed', str(seed), '--pf', str(pf_path), '--oa', str(oa_path), '--reward-profile', POLICY]
        with (OUT / f'seed{seed}.log').open('x') as log:
            subprocess.run(cmd, cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT, check=True)
        print('Finished training seed', seed, flush=True)
    paths = [baseline] + [OUT / f'seed{seed}/final.pt' for seed in plan['training_seeds']]
    records = []
    for path in paths:
        record = evaluate(path, plan['development_seeds'], pf, oa)
        records.append(record)
        print('Development', path, record['successes'], '/', len(plan['development_seeds']), 'collisions', record['collisions'], flush=True)
    selected = choose(records)
    choice = {'selected': {k: v for k, v in selected.items() if k != 'cases'}, 'candidates': records,
              'plan_sha256': sha256(OUT / 'plan.json')}
    (OUT / 'selection.json').write_text(json.dumps(choice, indent=2))
    print('FROZEN SELECTION', selected['checkpoint'], flush=True)
    final_baseline = evaluate(baseline, plan['final_seeds'], pf, oa)
    final_selected = final_baseline if selected['checkpoint'] == str(baseline) else evaluate(Path(selected['checkpoint']), plan['final_seeds'], pf, oa)
    fixed = sum(not a['success'] and b['success'] for a, b in zip(final_baseline['cases'], final_selected['cases']))
    regressed = sum(a['success'] and not b['success'] for a, b in zip(final_baseline['cases'], final_selected['cases']))
    assert fixed - regressed == final_selected['successes'] - final_baseline['successes']
    if sha256(pf_path) != plan['pf_sha256'] or sha256(oa_path) != plan['oa_sha256'] or sha256(baseline) != plan['baseline_sha256']:
        raise ValueError('Frozen expert/baseline changed')
    result = {'baseline': final_baseline, 'selected': final_selected, 'fixed': fixed, 'regressed': regressed,
              'selection_sha256': sha256(OUT / 'selection.json'), 'scope': 'Independent seeded synthetic scenarios within the same simple simulator; not real-world or human-language accuracy.'}
    (OUT / 'final.json').write_text(json.dumps(result, indent=2))
    print('FINAL baseline', final_baseline['successes'], 'selected', final_selected['successes'], '/128', 'fixed', fixed, 'regressed', regressed, flush=True)


if __name__ == '__main__':
    main()
