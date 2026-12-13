"""Fixed-seed, paired navigation ablations; simulation outputs only."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .core import Config
from .environment import NavigationEnvironment
from .sac import SAC
from .train import expert_policies, sha256
from .rewards import PROFILES, MOTOR
from .control import ShootingMPC


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pf', type=Path, required=True)
    p.add_argument('--oa', type=Path, required=True)
    p.add_argument('--coordinator', type=Path, required=True)
    p.add_argument('--report-dir', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--max-steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=10001)
    p.add_argument('--reward-profile', choices=PROFILES, default=MOTOR)
    p.add_argument('--safety-mode', choices=('motor_only', 'predictive'), default='motor_only')
    p.add_argument('--fusion',choices=('axis','whole'),default='axis')
    p.add_argument('--mpc',action='store_true')
    a = p.parse_args()
    if a.report_dir.exists() or min(a.episodes, a.max_steps) < 1:
        p.error('Use a new report directory and positive evaluation budget')
    torch.set_num_threads(1)
    cfg = Config(safety_mode=a.safety_mode)
    pf, oa = expert_policies(a.pf, a.oa, cfg, reward_profile=a.reward_profile)
    execution = {'fusion':a.fusion,'control':ShootingMPC().contract() if a.mpc else None}
    coordinator = SAC.load(a.coordinator, 'coordinator', asdict(cfg), reward_profile=a.reward_profile,execution=execution)
    a.report_dir.mkdir(parents=True)
    manifest = {'config': asdict(cfg), 'execution':execution, 'reward_profile': a.reward_profile, 'seed': a.seed, 'episodes': a.episodes, 'max_steps': a.max_steps,
                'checkpoint_sha256': {name: sha256(path) for name, path in (('pf', a.pf), ('oa', a.oa), ('coordinator', a.coordinator))},
                'scope': 'Paired kinematic simulation, safety enabled in every arm, no disturbance. Not robot validation.'}
    (a.report_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    summaries = {}
    for mode in ('pf_only', 'oa_only', 'equal_fusion', 'learned_coordinator'):
        records = []
        with (a.report_dir / f'{mode}_traces.jsonl').open('x') as trace:
            for episode in range(a.episodes):
                # Same coordinator environment reset for identical routes/obstacles in all arms.
                env = NavigationEnvironment('coordinator', config=cfg, path_policy=pf, avoidance_policy=oa, max_steps=a.max_steps, reward_profile=a.reward_profile,execution=execution)
                obs, _ = env.reset(seed=a.seed + episode)
                ctes = []
                for _ in range(a.max_steps):
                    if mode == 'learned_coordinator':
                        action = coordinator.act(obs)
                    else:
                        # Finite tanh logit authority cannot express pure experts; bypass fusion below.
                        action = np.zeros(9)
                    if mode == 'pf_only':
                        normalized = env._advice[0]
                    elif mode == 'oa_only':
                        normalized = env._advice[1]
                    elif mode == 'equal_fusion':
                        normalized = .5 * (env._advice[0] + env._advice[1])
                    else:
                        normalized = None
                    obs, _, terminated, truncated, info = env.step(action, navigation_action=normalized)
                    ctes.append(info['cte'])
                    trace.write(json.dumps({'episode': episode, 'state': env.state.tolist(), **info}) + '\n')
                    if terminated or truncated:
                        break
                records.append({'success': info['success'], 'collision': info['collision'], 'timeout': truncated,
                                'duration_s': info['steps'] * cfg.dt, 'cte_rmse': float(np.sqrt(np.mean(np.square(ctes)))),
                                'waypoint_index': info['waypoint_index'], 'minimum_clearance': info['minimum_clearance'],
                                'safety_interventions': info['safety_interventions']})
        summaries[mode] = {'episodes': records,
                           'success_rate': float(np.mean([r['success'] for r in records])),
                           'collision_rate': float(np.mean([r['collision'] for r in records])),
                           'timeout_rate': float(np.mean([r['timeout'] for r in records]))}
        print(mode, {k: v for k, v in summaries[mode].items() if k != 'episodes'}, flush=True)
    (a.report_dir / 'summary.json').write_text(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
