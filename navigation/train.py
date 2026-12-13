"""Train one NIMO branch; PF/OA checkpoints are frozen inputs to Coordinator."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .core import Config
from .environment import NavigationEnvironment
from .sac import SAC
from .rewards import PROFILES, MOTOR, ANTICIPATORY, WARM, RECOVERY
from .control import ShootingMPC


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expert_policies(pf, oa, config, *, reward_profile=None):
    if pf is None or oa is None:
        raise ValueError('Coordinator needs explicit NIMO --pf and --oa checkpoints')
    # v2 deliberately supports frozen motor-v1 experts with unchanged input/action contracts.
    compatible = {ANTICIPATORY: (MOTOR, ANTICIPATORY), WARM: (MOTOR, ANTICIPATORY, WARM),
                  RECOVERY: (MOTOR,ANTICIPATORY,WARM,RECOVERY)}
    expected = None if reward_profile in compatible else reward_profile
    path = SAC.load(pf, 'pf', asdict(config), reward_profile=expected)
    avoidance = SAC.load(oa, 'oa', asdict(config), reward_profile=expected)
    if reward_profile in compatible and any(a.reward_profile not in compatible[reward_profile] for a in (path, avoidance)):
        raise ValueError('Anticipatory training requires compatible motor reward profiles')
    return path.act, avoidance.act


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('pf', 'oa', 'coordinator'), required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--max-steps', type=int, default=300)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--warmup', type=int, default=256)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--pf', type=Path)
    p.add_argument('--oa', type=Path)
    p.add_argument('--reward-profile', choices=PROFILES, default=MOTOR)
    p.add_argument('--safety-mode', choices=('motor_only', 'predictive'), default='motor_only')
    p.add_argument('--fusion',choices=('axis','whole'),default='axis')
    p.add_argument('--mpc',action='store_true')
    a = p.parse_args()
    if min(a.episodes, a.max_steps, a.batch_size) < 1 or a.warmup < 0:
        p.error('Invalid training budget')
    if a.run_dir.exists():
        p.error('Run directory exists; preserve historical runs')
    if a.stage != 'coordinator' and (a.pf is not None or a.oa is not None):
        p.error('Expert checkpoint arguments are only for Coordinator')
    torch.set_num_threads(1)
    cfg = Config(safety_mode=a.safety_mode)
    execution = {'fusion':a.fusion,'control':ShootingMPC().contract() if a.mpc else None}
    if a.stage != 'coordinator' and a.fusion != 'axis':
        p.error('Whole-command fusion requires Coordinator')
    experts = expert_policies(a.pf, a.oa, cfg, reward_profile=a.reward_profile) if a.stage == 'coordinator' else (None, None)
    env = NavigationEnvironment(a.stage, config=cfg, path_policy=experts[0], avoidance_policy=experts[1], max_steps=a.max_steps, reward_profile=a.reward_profile,execution=execution)
    agent = SAC(a.stage, seed=a.seed)
    agent.reward_profile = a.reward_profile
    agent.execution = execution
    rng = np.random.default_rng(a.seed)
    manifest = {'stage': a.stage, 'config': asdict(cfg), 'execution':execution, 'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                'source_sha256': {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                'expert_sha256': {name: sha256(path) for name, path in (('pf', a.pf), ('oa', a.oa)) if path is not None},
                'scope': 'Uncalibrated kinematic simulation only. Final checkpoint, not selected on test outcomes. No optimizer/replay resume.'}
    a.run_dir.mkdir(parents=True)
    (a.run_dir / 'config.json').write_text(json.dumps(manifest, indent=2))
    steps, updates = 0, 0
    with (a.run_dir / 'episodes.jsonl').open('x') as log:
        for episode in range(a.episodes):
            obs, _ = env.reset(seed=a.seed + episode)
            total = 0.
            for _ in range(a.max_steps):
                action = rng.uniform(-1, 1, agent.action_dim) if steps < a.warmup else agent.act(obs, evaluate=False)
                next_obs, reward, terminated, truncated, info = env.step(action)
                # Time limits bootstrap; only genuine collision/goal terminals zero the Bellman tail.
                agent.remember(obs, action, reward, next_obs, terminated)
                losses = agent.update(a.batch_size)
                updates += losses is not None
                obs = next_obs
                total += reward
                steps += 1
                if terminated or truncated:
                    break
            record = {'episode': episode + 1, 'reward': total, 'updates': updates,
                      'steps': info['steps'], 'success': info['success'], 'collision': info['collision'],
                      'timeout': truncated, 'minimum_clearance': info['minimum_clearance'],
                      'safety_interventions': info['safety_interventions']}
            record['reward_profile'] = a.reward_profile
            log.write(json.dumps(record) + '\n')
            log.flush()
            print(json.dumps(record), flush=True)
    metadata = {'episodes': a.episodes, 'environment_steps': steps, 'gradient_updates': updates,
                'seed': a.seed, 'experts': manifest['expert_sha256'], 'simulation_only': True}
    agent.save(a.run_dir / 'final.pt', config=asdict(cfg), metadata=metadata)
    if any(sha256(path) != manifest['expert_sha256'][name] for name, path in (('pf', a.pf), ('oa', a.oa)) if path is not None):
        raise ValueError('Expert checkpoint changed during coordinator training')
    print('Saved:', a.run_dir / 'final.pt', '| Simulation training, no physical robot execution.')


if __name__ == '__main__':
    main()
