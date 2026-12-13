"""Sequential arbitration/recovery/control campaign with a sealed1000-case test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from .ablate_coordinator_state import dump
from .control import ShootingMPC, VelocityPID, execution_control
from .core import Config
from .environment import NavigationEnvironment
from .improve_avoidance import encounter_reset, choose
from .rewards import WARM, RECOVERY
from .sac import SAC
from .train import sha256

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/control_campaign_v4'
PF=ROOT/'runs/motor_role_campaign_v1/pf/final.pt'
OA=ROOT/'runs/avoidance_authority_v3/oa_seed123/updates10000.pt'
CO=ROOT/'runs/avoidance_authority_v3/coordinator_seed42/updates60000.pt'
CFG=Config()
SEEDS=(42,7,123)
NONE={'fusion':'axis','control':None}


def load(path,stage):
    ck=torch.load(path,weights_only=True,map_location='cpu')
    return SAC.load(path,stage,asdict(CFG),reward_profile=ck['reward_profile'],
                    execution=ck.get('execution',NONE))


def progress(number,title,data):
    dump(OUT/f'step{number}.json',data)
    summary=f'\n### Control campaign v4 — step {number}: {title}\n\n'+data['summary']+'\nArtifacts: navigation/runs/control_campaign_v4/step'+str(number)+'.json.\n'
    for name in ('PROJECT_STATUS.md','GOAL.md'):
        with (ROOT.parent/name).open('a') as file:file.write(summary)
    print('STEP',number,title,data['summary'],flush=True)


def train_job(job):
    torch.set_num_threads(1)
    stage=job['stage']
    pf=load(PF,'pf').act if stage=='coordinator' else None
    oa=load(job['oa'],'oa').act if stage=='coordinator' else None
    env=NavigationEnvironment(stage,config=CFG,path_policy=pf,avoidance_policy=oa,
                              reward_profile=job['reward'],execution=job['execution'])
    agent=load(job['initial'],stage)
    initial_hash=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in agent.actor.parameters())).hexdigest()
    agent.actor.requires_grad_(True).train()
    agent.reward_profile=job['reward']
    agent.execution=job['execution']
    for group in agent.actor_opt.param_groups:group['lr']=1e-4
    with torch.no_grad():agent.log_alpha.fill_(np.log(.05))
    torch.manual_seed(job['seed'])
    agent.rng=np.random.default_rng(job['seed'])
    run=OUT/job['name']
    run.mkdir()
    episode=steps=updates=0
    def reset():
        seed=8000000+10000*job['seed']+episode
        return encounter_reset(env,seed) if episode%4==3 else env.reset(seed)
    obs,_=reset()
    with (run/'episodes.jsonl').open('x') as log:
        while updates<job['snapshots'][-1]:
            action=agent.act(obs,evaluate=False)
            next_obs,reward,terminal,truncated,info=env.step(action)
            assert info['safety_reason']!='collision_guard'
            agent.remember(obs,action,reward,next_obs,terminal)
            updates+=agent.update(64) is not None
            steps+=1
            obs=next_obs
            if terminal or truncated:
                log.write(json.dumps({'episode':episode,'updates':updates,'steps':steps,'success':info['success'],
                                      'collision':info['collision'],'timeout':truncated})+'\n')
                log.flush()
                episode+=1
                obs,_=reset()
            if updates in job['snapshots']:
                assert steps==updates+63
                metadata={'job':job,'gradient_updates':updates,'environment_steps':steps,'completed_episodes':episode,
                          'initial_actor_sha256':initial_hash,'initial_checkpoint_sha256':sha256(job['initial']),
                          'expert_sha256':{'pf':sha256(PF),'oa':sha256(job['oa'])} if stage=='coordinator' else {},
                          'weights_only_finetuning':True,'fresh_replay_optimizers':True,'initial_alpha':.05,'actor_lr':1e-4,
                          'simulation_only':True}
                agent.save(run/f'updates{updates}.pt',config=asdict(CFG),metadata=metadata)
                print(job['name'],updates,flush=True)


def spec(coordinator=CO,oa=OA,execution=None,mode='policy',transfer=False):
    if execution is None:
        execution=load(coordinator,'coordinator').execution if coordinator else NONE
    return {'coordinator':str(coordinator) if coordinator else None,'oa':str(oa),'execution':execution,
            'mode':mode,'explicit_control_transfer':transfer}


def evaluate(specification,seeds):
    torch.set_num_threads(1)
    mode=specification['mode']
    if mode=='goal':
        pf=oa=lambda obs:np.zeros(3)
    else:
        pf,oa=load(PF,'pf').act,load(specification['oa'],'oa').act
    model=load(specification['coordinator'],'coordinator') if mode=='policy' else None
    if model is not None and not specification['explicit_control_transfer']:
        assert model.execution==specification['execution']
    cases=[]
    started=time.monotonic()
    for seed in seeds:
        env=NavigationEnvironment('coordinator',config=CFG,path_policy=pf,avoidance_policy=oa,
                                  reward_profile=RECOVERY,execution=specification['execution'])
        obs,_=env.reset(seed)
        tracking=controlled=infeasible=0
        for _ in range(300):
            action=model.act(obs) if model is not None else np.zeros(9)
            nav=None
            if mode=='oa':nav=env._advice[1]
            elif mode=='goal':
                delta,_,_=env.route.geometry(env.state)
                nav=np.r_[delta/max(np.linalg.norm(delta),CFG.waypoint_radius),0.]
            obs,_,terminal,truncated,info=env.step(action,navigation_action=nav)
            assert info['safety_reason']!='collision_guard'
            c=info['control']
            controlled+=c['status']!='disabled'
            tracking+=bool(c.get('tracking_rl',False))
            infeasible+=c['status']=='infeasible_braking'
            if terminal or truncated:break
        cases.append({'seed':seed,'success':info['success'],'collision':info['collision'],'timeout':truncated,
                      'steps':info['steps'],'minimum_clearance':info['minimum_clearance'],
                      'control_steps':controlled,'tracking_rl_steps':tracking,'infeasible_steps':infeasible})
    hashes={name:sha256(path) for name,path in [('pf',PF),('oa',specification['oa']),('coordinator',specification['coordinator'])] if path}
    return {'spec':specification,'checkpoint_sha256':hashes,'elapsed_seconds':time.monotonic()-started,
            **{k:sum(r[k] for r in cases) for k in ('success','collision','timeout')},'cases':cases}


def run_tasks(tasks,kind):
    def execute(item):
        name,payload=item
        path=OUT/f'{name}_{kind}_job.json'
        dump(path,payload)
        with (OUT/f'{name}_{kind}.log').open('x') as log:
            code=subprocess.call([sys.executable,'-m','navigation.control_campaign','--'+kind+'-job',str(path)],stdout=log,stderr=subprocess.STDOUT)
        if code:raise RuntimeError(f'{name} failed; inspect preserved log')
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(execute,tasks))


def train_group(prefix,stage,initial,oa,fusion,reward,snapshots,control=None):
    jobs=[]
    for seed in SEEDS:
        name=f'{prefix}_seed{seed}'
        job={'name':name,'stage':stage,'seed':seed,'initial':str(initial),'oa':str(oa),
             'reward':reward,'execution':{'fusion':fusion,'control':control},'snapshots':snapshots}
        jobs.append((name,job))
    run_tasks(jobs,'train')
    return [OUT/name/f'updates{n}.pt' for name,_ in jobs for n in snapshots]


def assess_paths(paths,oa,seeds,stage='coordinator'):
    records=[]
    for path in paths:
        s=spec(path,oa) if stage=='coordinator' else spec(None,path,mode='oa')
        r=evaluate(s,seeds)
        records.append(r)
        print('DEV',str(path.relative_to(OUT)),r['success'],r['collision'],r['timeout'],flush=True)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-job',type=Path)
    p.add_argument('--eval-job',type=Path)
    a=p.parse_args()
    if a.train_job:
        train_job(json.loads(a.train_job.read_text()));return
    if a.eval_job:
        job=json.loads(a.eval_job.read_text())
        result=evaluate(job['spec'],job['seeds'])
        dump(Path(job['output']),result)
        print('EVAL',result['success'],result['collision'],result['timeout'],flush=True);return
    if OUT.exists():raise ValueError('Do not overwrite existing campaign')
    plan={'training_seeds':list(SEEDS),'config':asdict(CFG),'development_seeds':list(range(110001,110257)),
          'final_seeds':list(range(120001,121001)),
          'factorial':'axis/whole x warm-v3/recovery-v4; same initial weights, fixed PF/OA,20k updates, snapshots10k/20k.',
          'oa_stage':'recovery-v4 fine-tune3 seeds, snapshots10k/30k, incumbent fallback; adapt Coordinator only if OA changes.',
          'mpc_stage':'Same selected PF/OA;3 seeds trained with MPC in loop, snapshots5k/10k. Compare transfer and trained.',
          'selection':'Development only; incumbent first; >= incumbent successes and <= incumbent collisions; rank success,-collision,-timeout,insertion order. MPC-trained best also retained separately.',
          'control':ShootingMPC().contract(),'pid_control':VelocityPID().contract(),
          'training':'Weights-only fine-tune, fresh optimizers/replay, alpha0.05, actor LR0.0001, batch64, seed both torch and replay RNG. Alternating3 nominal/1 encounter; exact updates+63 steps.',
          'scope':'Uncalibrated static single-obstacle kinematic simulation; no hardware. Previous256-case cohort never used. Default original contracts preserved.',
          'baseline_sha256':{k:sha256(v) for k,v in [('pf',PF),('oa',OA),('coordinator',CO)]},
          'source_sha256':{f.name:sha256(f) for f in ROOT.glob('*.py')}}
    OUT.mkdir(parents=True)
    dump(OUT/'plan.json',plan)
    snap=OUT/'source_snapshot';snap.mkdir()
    for f in ROOT.glob('*.py'):shutil.copy2(f,snap/f.name)
    torch.set_num_threads(1)
    dev=plan['development_seeds']
    baseline=evaluate(spec(),dev)
    progress(1,'Frozen PF/OA and sealed cohorts',{'summary':f'PF/OA fixed by hash. New development256 and final1000 cases separated. Baseline dev={baseline["success"]}/{baseline["collision"]}/{baseline["timeout"]}.','baseline':baseline,'plan':plan})
    factors={}
    for reward,label,step in [(WARM,'warm',2),(RECOVERY,'recovery',3)]:
        for fusion in ('axis','whole'):
            paths=train_group(f'{fusion}_{label}','coordinator',CO,OA,fusion,reward,[10000,20000])
            factors[f'{fusion}_{label}']=assess_paths(paths,OA,dev)
        all_records=[baseline]+[r for group,records in factors.items() for r in records]
        best=choose(all_records)
        progress(step,'Fusion comparison' if step==2 else 'Applied-command progress/recovery rewards',
                 {'summary':f'Fixed experts,3 seeds/cell. Best dev={best["success"]}/{best["collision"]}/{best["timeout"]}; execution={best["spec"]["execution"]}.','factors':factors,'selected':best})
    oa_base=evaluate(spec(None,OA,mode='oa'),dev)
    oa_paths=train_group('oa_recovery','oa',OA,OA,'axis',RECOVERY,[10000,30000])
    oa_records=[oa_base]+assess_paths(oa_paths,OA,dev,stage='oa')
    oa_best=choose(oa_records)
    selected_oa=Path(oa_best['spec']['oa'])
    if sha256(selected_oa)!=sha256(OA):
        adaptation=train_group('adapt_oa','coordinator',best['spec']['coordinator'],selected_oa,best['spec']['execution']['fusion'],RECOVERY,[10000,20000])
        transfer=evaluate(spec(best['spec']['coordinator'],selected_oa),dev)
        candidates=[best,transfer]+assess_paths(adaptation,selected_oa,dev)
        best=choose(candidates)
    # A composition can retain old OA even when standalone OA improves; record both choices.
    rl_spec=best['spec']
    progress(4,'OA timeout recovery and composition adaptation',{'summary':f'OA dev old={oa_base["success"]}/{oa_base["collision"]}/{oa_base["timeout"]}, selected={oa_best["success"]}/{oa_best["collision"]}/{oa_best["timeout"]}. RL bundle dev={best["success"]}/{best["collision"]}/{best["timeout"]}.',
              'oa_candidates':oa_records,'oa_selected':oa_best,'rl_selected':best})
    fusion=rl_spec['execution']['fusion']
    mpc_execution={'fusion':fusion,'control':plan['control']}
    transfer_spec=spec(rl_spec['coordinator'],rl_spec['oa'],mpc_execution,transfer=True)
    mpc_transfer=evaluate(transfer_spec,dev)
    mpc_paths=train_group('mpc','coordinator',rl_spec['coordinator'],rl_spec['oa'],fusion,RECOVERY,[5000,10000],plan['control'])
    mpc_records=assess_paths(mpc_paths,rl_spec['oa'],dev)
    mpc_trained=max(mpc_records,key=lambda r:(r['success'],-r['collision'],-r['timeout']))
    controlled_best=choose([mpc_transfer]+mpc_records)
    primary=choose([best,controlled_best])
    progress(5,'MPC trained in loop and control ablations frozen',{'summary':f'MPC transfer dev={mpc_transfer["success"]}/{mpc_transfer["collision"]}/{mpc_transfer["timeout"]}; best trained={mpc_trained["success"]}/{mpc_trained["collision"]}/{mpc_trained["timeout"]}. Selections frozen before1000 final cases.',
              'mpc_transfer':mpc_transfer,'mpc_trained_candidates':mpc_records,'mpc_trained':mpc_trained,'primary':primary})
    arms={'baseline':spec(),'rl_selected':rl_spec,'oa_previous':spec(None,OA,mode='oa'),
          'oa_recovery':spec(None,selected_oa,mode='oa'),
          'rl_pid':spec(rl_spec['coordinator'],rl_spec['oa'],{'fusion':fusion,'control':plan['pid_control']},transfer=True),
          'rl_mpc_transfer':transfer_spec,'rl_mpc_trained':mpc_trained['spec'],
          'goal_mpc':spec(None,rl_spec['oa'],{'fusion':'axis','control':plan['control']},mode='goal')}
    dump(OUT/'final_selection.json',{'arms':arms,'primary':primary,'scope':'Frozen development choice; no final-based reselection.'})
    tasks=[(f'final_{name}',{'spec':s,'seeds':plan['final_seeds'],'output':str(OUT/f'final_{name}.json')}) for name,s in arms.items()]
    run_tasks(tasks,'eval')
    final={name:json.loads((OUT/f'final_{name}.json').read_text()) for name in arms}
    dump(OUT/'final.json',final)
    for name,digest in plan['source_sha256'].items():assert sha256(ROOT/name)==digest
    for name,path in [('pf',PF),('oa',OA),('coordinator',CO)]:assert sha256(path)==plan['baseline_sha256'][name]
    progress(6,'Final paired1000-case evaluation completed',{'summary':' | '.join(f'{name}={r["success"]}/{r["collision"]}/{r["timeout"]}' for name,r in final.items()),'final':final,'primary':primary})


if __name__=='__main__':main()
