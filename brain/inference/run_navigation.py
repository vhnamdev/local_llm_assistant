"""Offline text -> frozen SLM -> validated motion -> RL/MPC -> simulator. No motor transport."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from inference.navigation import LanguagePlanner,LanguageNavigation,DEFAULT_NAVIGATION_BUNDLE,ROOT
from navigation.tasks import load_motion_bundle
from navigation.core import vector,obstacles,advance_kinematics,motor_limits,clearance
from navigation.train import sha256


def simulate(runtime,text,*,state=None,circles=None,arm_available=False,max_steps=300,trace=None):
    if type(max_steps) is not int or not 1<=max_steps<=300:raise ValueError('Simulation budget must be1..300 steps')
    state=np.zeros(6) if state is None else vector(state,6,'initial pose')
    circles=obstacles([] if circles is None else circles)
    if clearance(state,circles,runtime.tasks.config)<=0:raise ValueError('Initial footprint overlaps an obstacle')
    started=time.monotonic()
    submission=runtime.submit(text,state,circles,stamp=started,now=started,arm_available=arm_available,perception_valid=True)
    clock=time.monotonic()
    requested_goal=(submission.get('task') or {}).get('goal')
    initial_state=state.copy()
    minimum=clearance(state,circles,runtime.tasks.config)
    collision=False
    reason=submission['status']
    info=runtime.tasks.snapshot()
    steps=0
    for i in range(max_steps):
        now=clock+i*runtime.tasks.config.dt
        command,info=runtime.command(state,circles,stamp=now,now=now,perception_valid=True)
        if info['status']=='complete':reason='complete';break
        if info['status']!='running' and np.linalg.norm(state[3:5])<.015 and abs(state[5])<.03:
            reason=submission['status'] if not submission['accepted'] or submission['status']!='running' else info['status']
            break
        applied=motor_limits(command,state[3:],runtime.tasks.config)
        state,circles,gap=advance_kinematics(state,applied,circles,runtime.tasks.config)
        steps+=1
        minimum=min(minimum,gap)
        record={'step':steps,'time_s':steps*runtime.tasks.config.dt,'state':state.tolist(),
                'command':command.tolist(),'applied_velocity':applied.tolist(),'minimum_clearance':minimum,'task':info}
        if trace is not None:trace(record)
        if gap<=0:
            runtime.cancel();collision=True;reason='collision';break
    else:
        runtime.cancel();reason='simulation_timeout'
    task_steps=steps
    braking_steps=0
    if reason=='simulation_timeout' and not collision:
        cfg=runtime.tasks.config
        braking_budget=int(np.ceil(max(np.linalg.norm(state[3:5])/cfg.acceleration,abs(state[5])/cfg.yaw_acceleration)/cfg.dt))+2
        for j in range(braking_budget):
            if np.linalg.norm(state[3:5])<.015 and abs(state[5])<.03:break
            now=clock+(task_steps+j)*cfg.dt
            command,info=runtime.command(state,circles,stamp=now,now=now,perception_valid=True)
            applied=motor_limits(command,state[3:],cfg)
            state,circles,gap=advance_kinematics(state,applied,circles,cfg)
            braking_steps+=1;steps+=1;minimum=min(minimum,gap)
            if trace is not None:
                trace({'step':steps,'time_s':steps*cfg.dt,'state':state.tolist(),'command':command.tolist(),
                       'applied_velocity':applied.tolist(),'minimum_clearance':minimum,'task':info,'shutdown':True})
            if gap<=0:collision=True;reason='collision_during_braking';break
    return {'text':text,'arm_available':arm_available,'submission':submission,'initial_state':initial_state.tolist(),
            'requested_goal':requested_goal,'final_state':state.tolist(),'terminal_reason':reason,
            'task_success':reason in ('complete','holding','estop') and submission['accepted'] and not collision,
            'collision':collision,'steps':steps,'task_steps':task_steps,'braking_steps':braking_steps,
            'duration_s':steps*runtime.tasks.config.dt,
            'minimum_clearance':minimum,'policy_steps':runtime.tasks.policy_steps,
            'scope':'Task result for the generated action; language correctness needs an independently specified expected action. Simulation only.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text',required=True)
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--bundle',type=Path,default=DEFAULT_NAVIGATION_BUNDLE)
    parser.add_argument('--hybrid',action='store_true',help='Use frozen V5 Decision category guidance; no new router')
    parser.add_argument('--arm',choices=('true','false'),default='false')
    parser.add_argument('--state',type=float,nargs=6,default=[0.]*6)
    parser.add_argument('--obstacles-json',type=Path)
    args=parser.parse_args()
    if args.report_dir.exists():parser.error('Preserve existing reports; choose a new directory')
    torch.set_num_threads(1)
    planner=LanguagePlanner(hybrid=args.hybrid)
    tasks,bundle=load_motion_bundle(args.bundle)
    runtime=LanguageNavigation(planner,tasks)
    circles=json.loads(args.obstacles_json.read_text()) if args.obstacles_json else []
    manifest={'brain':'fixed_hybrid' if args.hybrid else 'slm_constrained','language_plan':planner.plan,
              'navigation_bundle':bundle,'bundle_sha256':sha256(args.bundle),'text':args.text,'state':args.state,
              'circles':circles,'arm_available':args.arm=='true','task_position_tolerance_m':tasks.position_tolerance,
              'task_yaw_tolerance_rad':tasks.yaw_tolerance,
              'task_heading':'Move holds initial body heading before MPC; turns track signed unwrapped rotation.',
              'hardware_backend':None,
              'skill_backend':'rust_skills',
              'rust_binary_sha256':sha256(runtime.skills.binary),
              'rust_source_sha256':{str(p.relative_to(ROOT)):sha256(p) for base in (ROOT/'skills',ROOT/'tools')
                                    for p in list((base/'src').rglob('*.rs'))+[base/'Cargo.toml']},
              'skill_schema_sha256':sha256(ROOT/'skills/action_schema.json'),
              'source_sha256':{str(p.relative_to(ROOT)):sha256(p) for base in (ROOT/'brain/inference',ROOT/'navigation') for p in base.glob('*.py')},
              'scope':'Integration demonstration; no training, physical motion or independent language benchmark.'}
    args.report_dir.mkdir(parents=True)
    (args.report_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with (args.report_dir/'trace.jsonl').open('x') as trace:
        result=simulate(runtime,args.text,state=args.state,circles=circles,arm_available=args.arm=='true',
                        trace=lambda r:trace.write(json.dumps(r)+'\n'))
    (args.report_dir/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    print('Rust Skills invoked; numerical control in simulation only, no motor transport.')


if __name__=='__main__':main()
