"""Explicit operator fetch research demo: real frozen base policies, oracle object, no hardware."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from .arm import ArmKinematics
from .core import advance_kinematics,motor_limits
from .fetch import FetchMission
from .route_planner import RoutePlanner
from .tasks import load_motion_bundle


def run(*,mock_manipulation=False):
    if type(mock_manipulation) is not bool:raise ValueError('Mock manipulation must be explicitly boolean')
    import torch
    from inference.rust_skills import RustSkills
    torch.set_num_threads(1)
    tasks,bundle=load_motion_bundle(Path(__file__).parent/'runs/control_campaign_v4/candidate_bundle.json')
    cfg=tasks.config;skills=RustSkills();state=np.zeros(6);circles=np.array([[.4,0,.08,0,0]])
    planner=RoutePlanner([-1,-1,2,1],radius=cfg.robot_radius,margin=cfg.margin)
    now=time.monotonic();mission=FetchMission({'schema':'nimo.fetch.operator.v1','object':'box','color':'yellow'},state[:3],[[.85,0]],now=now,base_height_m=.105)
    report={'scope':'Numerical base physics, real Rust waypoint dispatcher and frozen PF/OA/Coordinator/MPC; oracle object; position-only IK; no physical motor/servo transport.',
            'mock_manipulation':mock_manipulation,'physical_fetch_verified':False,'hardware_arm_available':False,
            'routes':[],'ticks':0,'policy_ticks':0,'minimum_clearance_m':float('inf'),
            'checkpoint_sha256':{name:item['sha256'] for name,item in bundle['components'].items()},'execution':bundle['runtime_execution']}
    def observation():return {'object':'box','color':'yellow','world_xyz':[1.2,0,.35],'stamp':now}
    try:
        while mission.phase not in ('complete','failed','cancelled'):
            mission.check(now)
            if mission.phase in ('search','approach','return'):
                route=planner.plan(state[:2],mission.next_goal(),circles);report['routes'].append({'phase':mission.phase,'waypoints':route})
                for goal in route:
                    command=skills.navigate_to(goal);tasks.navigate_to(command['goal'],state,circles,now=now)
                    for _ in range(400):
                        now+=cfg.dt;mission.check(now)
                        velocity,info=tasks.command(state,circles,stamp=now,now=now,perception_valid=True)
                        if 'navigation' in info:
                            report['policy_ticks']+=1
                            report.setdefault('navigation_sample',info['navigation'])
                        state,circles,gap=advance_kinematics(state,motor_limits(velocity,state[3:],cfg),circles,cfg)
                        report['ticks']+=1;report['minimum_clearance_m']=min(report['minimum_clearance_m'],gap)
                        if gap<=0:raise RuntimeError('Numerical base collision')
                        if info['status']=='complete':break
                        if info['status']!='running':raise RuntimeError('Navigation did not complete: '+info['status'])
                    else:raise RuntimeError('Waypoint step budget exceeded')
                # Settle measured simulated velocity; this does not invent a new sensor timestamp.
                for _ in range(30):
                    now+=cfg.dt;state,circles,gap=advance_kinematics(state,motor_limits(np.zeros(3),state[3:],cfg),circles,cfg)
                    report['minimum_clearance_m']=min(report['minimum_clearance_m'],gap)
                    if gap<=0:raise RuntimeError('Collision while settling')
                    if np.linalg.norm(state[3:])<=.005:break
                # The scene's oracle supplies a fresh observation only after visiting a search point.
                if mission.phase=='search':
                    mission.detect(observation(),state=state,stamp=now,now=now)
                else:mission.arrived(state,stamp=now,now=now)
            elif mission.phase=='grasp':
                arm=ArmKinematics.concept();target=mission.target_in_base(state,observation=observation(),stamp=now,now=now)
                seed=np.zeros(len(arm.names));q=arm.inverse(target,seed)
                path=arm.trajectory(seed,q,base_stationary=bool(np.linalg.norm(state[3:])<=.005))
                report['arm_candidate']={'positioning_dof':len(arm.names),'gripper_actuators':1,'target_base_xyz':target.tolist(),
                    'joint_target_rad':q.tolist(),'tip_error_m':float(np.linalg.norm(arm.forward(q)-target)),
                    'trajectory_samples':len(path),'position_only':True,'collision_certified':False,'executed':False}
                if not mock_manipulation:
                    report['status']='waiting_for_verified_arm_backend';break
                mission.grasp_result(held=True,stowed=True,now=now)
            elif mission.phase=='place':
                if not mock_manipulation:raise RuntimeError('No verified placement backend')
                mission.place_result(released=True,delivery_verified=True,now=now)
        report.setdefault('status','mock_complete' if mission.phase=='complete' else mission.phase)
    finally:tasks.cancel()
    report.update(history=mission.history,phase=mission.phase,final_state=state.tolist())
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--mock-manipulation',action='store_true',help='Only simulate successful grasp/stow/place acknowledgements; no contact physics')
    args=parser.parse_args()
    if args.report.exists():parser.error('Preserve previous report')
    report=run(mock_manipulation=args.mock_manipulation);args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open('x') as out:json.dump(report,out,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
