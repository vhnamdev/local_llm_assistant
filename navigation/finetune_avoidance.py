"""Weights-only OA/Coordinator fine-tuning after the over-cautious v2 failure."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from .ablate_coordinator_state import dump
from .environment import NavigationEnvironment
from .improve_avoidance import ROOT, BASE, INCUMBENT, CFG, SEEDS, encounter_reset, choose, load, assess
from .rewards import WARM
from .train import expert_policies, sha256

OUT = ROOT/'runs/avoidance_authority_v3'
SNAPSHOTS = (10000, 30000, 60000)


def warm_start(path, stage, seed):
    agent = load(path, stage)
    agent.actor.requires_grad_(True).train()
    agent.reward_profile = WARM
    for group in agent.actor_opt.param_groups:
        group['lr'] = 1e-4
    with torch.no_grad():
        agent.log_alpha.fill_(math.log(.05))
    torch.manual_seed(seed)
    return agent


def worker(stage, seed):
    plan = json.loads((OUT/'plan.json').read_text())
    assert stage in ('oa', 'coordinator') and seed in SEEDS and plan['snapshots'] == list(SNAPSHOTS)
    torch.set_num_threads(1)
    selected = json.loads((OUT/'oa_selection.json').read_text()) if stage == 'coordinator' else None
    oa_path = Path(selected['oa_checkpoint']) if selected else None
    pf, oa = expert_policies(BASE/'pf/final.pt', oa_path, CFG, reward_profile=WARM) if selected else (None, None)
    env = NavigationEnvironment(stage, config=CFG, path_policy=pf, avoidance_policy=oa, reward_profile=WARM)
    initial = BASE/'oa/final.pt' if stage == 'oa' else INCUMBENT
    agent = warm_start(initial, stage, seed)
    run = OUT/f'{stage}_seed{seed}'
    run.mkdir()
    updates = steps = episode = 0
    def reset():
        value = 4000000 + seed * 10000 + episode
        return encounter_reset(env, value) if episode % 4 == 3 else env.reset(value)
    obs, _ = reset()
    with (run/'episodes.jsonl').open('x') as log:
        while updates < SNAPSHOTS[-1]:
            action = agent.act(obs, evaluate=False)
            next_obs, reward, terminal, truncated, info = env.step(action)
            assert info['safety_reason'] != 'collision_guard'
            agent.remember(obs, action, reward, next_obs, terminal)
            updates += agent.update(64) is not None
            steps += 1
            obs = next_obs
            if terminal or truncated:
                log.write(json.dumps({'episode':episode,'steps':steps,'updates':updates,'success':info['success'],
                                      'collision':info['collision'],'timeout':truncated,'encounter':episode%4==3})+'\n')
                log.flush()
                episode += 1
                obs, _ = reset()
            if updates in SNAPSHOTS:
                assert steps == updates + 63
                metadata = {'training_seed':seed,'gradient_updates':updates,'environment_steps':steps,
                            'completed_episodes':episode,'warm_start_checkpoint':str(initial),'warm_start_sha256':sha256(initial),
                            'resume':'Actor/critics/targets only; fresh replay/optimizers; entropy alpha reset0.05; actor LR0.0001.',
                            'experts':{'pf':sha256(BASE/'pf/final.pt'),'oa':sha256(oa_path)} if selected else {},
                            'simulation_only':True}
                agent.save(run/f'updates{updates}.pt',config=asdict(CFG),metadata=metadata)
                dump(run/f'updates{updates}.json',metadata)
                print(stage,seed,updates,flush=True)


def train_stage(stage):
    jobs=[]
    for seed in SEEDS:
        with (OUT/f'{stage}_seed{seed}.log').open('x') as log:
            jobs.append(subprocess.Popen([sys.executable,'-m','navigation.finetune_avoidance','--worker',stage,str(seed)],stdout=log,stderr=subprocess.STDOUT))
    codes=[job.wait() for job in jobs]
    if any(codes):
        raise RuntimeError(f'Failed {stage}: {codes}; preserve partial logs')


def evaluate(oa, coordinator, seeds):
    return assess(oa,coordinator,seeds,reward_profile=WARM)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',nargs=2,metavar=('STAGE','SEED'))
    args=parser.parse_args()
    if args.worker:
        worker(args.worker[0],int(args.worker[1]))
        return
    if OUT.exists():
        raise ValueError('Preserve existing experiment')
    assert not (ROOT/'runs/avoidance_authority_v2/final.json').exists()
    plan={'training_seeds':list(SEEDS),'snapshots':list(SNAPSHOTS),'batch_size':64,
          'warm_start':'Existing motor-v1 OA; full47 seed7 Coordinator. Weights only, not optimizer/replay resume.',
          'actor_lr':1e-4,'initial_alpha':.05,'replay_warmup':64,'random_action_warmup':0,
          'curriculum':'Three nominal resets then one feasible static encounter; entirely separate training seeds.',
          'reward_profile':WARM,'config':asdict(CFG),'development_seeds':list(range(91001,91129)),
          'final_seeds':list(range(93001,93257)),
          'selection':'Incumbent first; success>=incumbent and collision<=incumbent. Max success, min collisions/timeouts, insertion order ties. All9 snapshots per stage are predeclared; choose on development only.',
          'scope':'Development-driven retry after v2 stalling. Reward/curriculum/compute/initialization differ; no attribution to one factor. Final seeds not examined by v2. No motor execution.',
          'baseline_sha256':{'pf':sha256(BASE/'pf/final.pt'),'oa':sha256(BASE/'oa/final.pt'),'coordinator':sha256(INCUMBENT)},
          'source_sha256':{f.name:sha256(f) for f in ROOT.glob('*.py')}}
    OUT.mkdir(parents=True)
    dump(OUT/'plan.json',plan)
    snapshot=OUT/'source_snapshot'
    snapshot.mkdir()
    for f in ROOT.glob('*.py'):
        shutil.copy2(f,snapshot/f.name)
    train_stage('oa')
    torch.set_num_threads(1)
    development=[evaluate(BASE/'oa/final.pt',None,plan['development_seeds'])]
    for seed in SEEDS:
        for updates in SNAPSHOTS:
            record=evaluate(OUT/f'oa_seed{seed}/updates{updates}.pt',None,plan['development_seeds'])
            record.update(training_seed=seed,gradient_updates=updates)
            development.append(record)
            print('dev OA',seed,updates,record['success'],record['collision'],record['timeout'],flush=True)
    dump(OUT/'oa_development.json',development)
    selected_oa=choose(development)
    dump(OUT/'oa_selection.json',selected_oa)
    print('selected OA',selected_oa['oa_checkpoint'],flush=True)
    train_stage('coordinator')
    oa_path=Path(selected_oa['oa_checkpoint'])
    development=[evaluate(BASE/'oa/final.pt',INCUMBENT,plan['development_seeds']),evaluate(oa_path,INCUMBENT,plan['development_seeds'])]
    for seed in SEEDS:
        for updates in SNAPSHOTS:
            record=evaluate(oa_path,OUT/f'coordinator_seed{seed}/updates{updates}.pt',plan['development_seeds'])
            record.update(training_seed=seed,gradient_updates=updates)
            development.append(record)
            print('dev Coordinator',seed,updates,record['success'],record['collision'],record['timeout'],flush=True)
    dump(OUT/'coordinator_development.json',development)
    selected=choose(development)
    dump(OUT/'bundle_selection.json',selected)
    arms={'incumbent':(BASE/'oa/final.pt',INCUMBENT),'old_oa_only':(BASE/'oa/final.pt',None),
          'selected_oa_only':(oa_path,None),'selected_oa_old_coordinator':(oa_path,INCUMBENT),
          'selected_bundle':(Path(selected['oa_checkpoint']),Path(selected['coordinator_checkpoint']))}
    final={}
    for arm,paths in arms.items():
        final[arm]=evaluate(*paths,plan['final_seeds'])
        print('final',arm,final[arm]['success'],final[arm]['collision'],final[arm]['timeout'],flush=True)
    for name,digest in plan['source_sha256'].items():
        assert sha256(ROOT/name)==digest
    assert sha256(BASE/'pf/final.pt')==plan['baseline_sha256']['pf']
    assert sha256(BASE/'oa/final.pt')==plan['baseline_sha256']['oa']
    assert sha256(INCUMBENT)==plan['baseline_sha256']['coordinator']
    dump(OUT/'final.json',final)


if __name__=='__main__':
    main()
