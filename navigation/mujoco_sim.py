"""Live MuJoCo physics with frozen SLM -> Rust Skills -> RL/MPC. No physical transport."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .core import Config,vector,obstacles,rotation,motor_limits,clearance

SCENE=Path(__file__).parent/'scenes/nimo_planar.xml'


class MuJoCoWorld:
    """Planar base + held six-servo concept arm; visual wheels have no roller dynamics."""
    def __init__(self,state=None,circles=None,config=None,waypoints=None):
        self.config=config or Config()
        self.circles=obstacles([] if circles is None else circles)
        if np.any(self.circles[:,3:]!=0):raise ValueError('This scene supports static obstacles only')
        state=vector(np.zeros(6) if state is None else state,6,'initial MuJoCo state')
        if clearance(state,self.circles,self.config)<=0:raise ValueError('Initial footprint overlaps obstacle')
        root=ET.parse(SCENE).getroot();world=root.find('worldbody')
        for i,point in enumerate([] if waypoints is None else waypoints):
            point=vector(point,2,'scene waypoint')
            ET.SubElement(world,'site',name=f'waypoint_{i}',type='cylinder',size='.055 .004',
                          pos=f'{point[0]} {point[1]} .012',rgba='.15 .65 .95 .8')
        root.find(".//geom[@name='footprint']").set('size',f'{self.config.robot_radius} .07')
        for i,(x,y,r,_,_) in enumerate(self.circles):
            ET.SubElement(world,'geom',name=f'obstacle_{i}',type='cylinder',size=f'{r} .22',
                          pos=f'{x} {y} .22',rgba='.85 .29 .18 1')
        self.xml=ET.tostring(root,encoding='unicode')
        self.model=mujoco.MjModel.from_xml_string(self.xml);self.data=mujoco.MjData(self.model)
        self.substeps=round(self.config.dt/self.model.opt.timestep)
        if not np.isclose(self.substeps*self.model.opt.timestep,self.config.dt):raise ValueError('Nonintegral control/physics timestep')
        self.data.qpos[:3]=state[:3]
        self.data.qvel[:3]=np.r_[rotation(state[2])@state[3:5],state[5]]
        mujoco.mj_forward(self.model,self.data)
        inertia=np.empty((self.model.nv,self.model.nv))
        mujoco.mj_fullM(self.model,self.data,inertia)
        # Preserve nominal servo time constants/acceleration when the concept arm adds mass.
        effective=np.diag(inertia)[:3]
        gains=effective/np.array([.05,.05,.02])
        limits=effective*np.array([self.config.acceleration,self.config.acceleration,self.config.yaw_acceleration])
        self.model.actuator_gainprm[:3,0]=gains
        self.model.actuator_biasprm[:3,2]=-gains
        self.model.actuator_forcerange[:3]=np.column_stack([-limits,limits])
        self.servo_contract={'effective_inertia':effective.tolist(),'velocity_gains':gains.tolist(),
                             'force_limits':limits.tolist(),'nominal_time_constants_s':[.05,.05,.02]}
        self.obstacle_ids={self.model.geom(f'obstacle_{i}').id for i in range(len(self.circles))}

    def state(self):
        yaw=self.data.qpos[2]
        return np.r_[self.data.qpos[:3],rotation(yaw).T@self.data.qvel[:2],self.data.qvel[2]]

    def step(self,command):
        state=self.state();limited=motor_limits(command,state[3:],self.config)
        self.data.ctrl[:3]=np.r_[rotation(state[2])@limited[:2],limited[2]]
        collided=False;minimum=clearance(state,self.circles,self.config)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model,self.data)
            minimum=min(minimum,clearance(self.state(),self.circles,self.config))
            collided=collided or any(int(c.geom1) in self.obstacle_ids or int(c.geom2) in self.obstacle_ids
                                    for c in self.data.contact[:self.data.ncon])
        return self.state(),bool(collided or minimum<=0),minimum,limited


def run_episode(runtime,world,text,*,viewer=None,on_frame=None,max_steps=300):
    if type(max_steps) is not int or not 1<=max_steps<=300:raise ValueError('Invalid step budget')
    state=world.state();initial=state.copy();now=time.monotonic()
    submission=runtime.submit(text,state,world.circles,stamp=now,now=now,perception_valid=True)
    goal=(submission.get('task') or {}).get('goal')
    if goal is not None:
        # Visual marker is a site, not collision geometry or a policy observation.
        marker=world.model.site('goal') if world.model.nsite else None
        if marker is not None:world.model.site_pos[marker.id]=[goal[0],goal[1],.01]
        mujoco.mj_forward(world.model,world.data)
    start=time.monotonic();trace=[];minimum=clearance(state,world.circles,world.config)
    reason=submission['status'];collision=False;shutdown=False;steps=0
    if on_frame is not None:on_frame(world,0.,{'status':reason})
    while True:
        if viewer is not None and not viewer.is_running():
            runtime.cancel();reason='viewer_closed';shutdown=True;viewer=None
        now=start+steps*world.config.dt
        command,info=runtime.command(state,world.circles,stamp=now,now=now,perception_valid=True)
        settled=np.linalg.norm(state[3:5])<.015 and abs(state[5])<.03
        if info['status']=='complete':reason='complete';break
        if info['status']!='running' and settled:
            if not shutdown:reason=info['status'] if submission['accepted'] else submission['status']
            break
        if steps>=max_steps and not shutdown:
            runtime.cancel();reason='simulation_timeout';shutdown=True;command=np.zeros(3)
        with viewer.lock() if viewer is not None else nullcontext():
            state,hit,gap,limited=world.step(command)
        steps+=1;minimum=min(minimum,gap)
        trace.append({'step':steps,'time_s':float(world.data.time),'state':state.tolist(),'command':command.tolist(),
                      'limited_reference':limited.tolist(),'actuator_force':world.data.actuator_force.tolist(),
                      'task':info,'minimum_clearance':minimum,'contact':hit,'shutdown':shutdown})
        if on_frame is not None:on_frame(world,float(world.data.time),info)
        if viewer is not None:
            viewer.sync();time.sleep(max(0.,start+steps*world.config.dt-time.monotonic()))
        if hit:runtime.cancel();collision=True;reason='collision';break
        if shutdown and steps>max_steps+100:reason='braking_failed';break
    return {'text':text,'submission':submission,'initial_state':initial.tolist(),'requested_goal':goal,
            'final_state':state.tolist(),'terminal_reason':reason,'task_success':reason in ('complete','holding','estop') and submission['accepted'] and not collision,
            'collision':collision,'steps':steps,'duration_s':float(world.data.time),'minimum_clearance':minimum,
            'policy_steps':runtime.tasks.policy_steps,'arm_joint_positions':world.data.qpos[3:].tolist(),
            'physics':'MuJoCo planar base plus held concept arm; no wheel/roller or grasp simulation'},trace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text',default='Go forward 100 cm.')
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--gui',action='store_true')
    parser.add_argument('--hybrid',action='store_true')
    parser.add_argument('--gif',action='store_true')
    args=parser.parse_args()
    if args.report_dir.exists():parser.error('Choose a new output directory')
    import torch
    from inference.navigation import LanguagePlanner,LanguageNavigation,DEFAULT_NAVIGATION_BUNDLE,ROOT
    from .tasks import load_motion_bundle
    from .train import sha256
    torch.set_num_threads(1)
    tasks,bundle=load_motion_bundle(DEFAULT_NAVIGATION_BUNDLE)
    runtime=LanguageNavigation(LanguagePlanner(hybrid=args.hybrid),tasks)
    world=MuJoCoWorld(circles=[[.5,0,.1,0,0]],config=tasks.config)
    args.report_dir.mkdir(parents=True)
    (args.report_dir/'scene.xml').write_text(world.xml)
    manifest={'mujoco_version':mujoco.__version__,'text':args.text,'hybrid':args.hybrid,'navigation_bundle':bundle,
              'explicit_physics_transfer':True,'physics_substep_s':world.model.opt.timestep,'control_dt_s':world.config.dt,
              'arm':'Six actuated concept joints held at zero; five arm joints plus one gripper servo. Arm collision disabled; no IK/grasp integration.',
              'servo_contract':world.servo_contract,
              'circles':world.circles.tolist(),'config':asdict(tasks.config),'scene_sha256':sha256(SCENE),
              'generated_scene_sha256':sha256(args.report_dir/'scene.xml'),'rust_binary_sha256':sha256(runtime.skills.binary),
              'language_plan':runtime.planner.plan,'source_sha256':{str(p.relative_to(ROOT)):sha256(p) for base in (ROOT/'navigation',ROOT/'brain/inference') for p in base.glob('*.py')},
              'scope':'New MuJoCo evaluation with a planar holonomic proxy and ground-truth observations. No wheel calibration or hardware.'}
    (args.report_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    renderer=mujoco.Renderer(world.model,height=640,width=960) if args.gif else None
    images=[]
    def capture(w,t,info):
        if renderer is not None:
            from PIL import Image,ImageDraw
            camera=mujoco.MjvCamera();camera.lookat[:]=[.5,-.05,.05];camera.distance=2.6;camera.azimuth=115;camera.elevation=-40
            renderer.update_scene(w.data,camera=camera)
            image=Image.fromarray(renderer.render());draw=ImageDraw.Draw(image)
            draw.rectangle((0,0,960,70),fill=(20,30,44))
            draw.text((18,12),'NIMO | MuJoCo 3D | SLM -> Rust Skills -> RL + MPC',fill='white')
            draw.text((18,37),f'{t:.1f}s | {info.get("status")} | Planar proxy; visual wheels only',fill='white')
            images.append(image)
    context=nullcontext(None)
    if args.gui:
        from mujoco import viewer as mj_viewer
        context=mj_viewer.launch_passive(world.model,world.data)
    try:
        with context as viewer:
            if viewer is not None:
                viewer.cam.lookat[:]=[.5,0,.05];viewer.cam.distance=2.6;viewer.cam.azimuth=115;viewer.cam.elevation=-40
            result,trace=run_episode(runtime,world,args.text,viewer=viewer,on_frame=capture)
            (args.report_dir/'result.json').write_text(json.dumps(result,indent=2))
            with (args.report_dir/'trace.jsonl').open('x') as f:
                for row in trace:f.write(json.dumps(row)+'\n')
            capture(world,float(world.data.time),{'status':result['terminal_reason']})
            if images:
                images[-1].save(args.report_dir/'final.png')
                images[0].save(args.report_dir/'simulation.gif',save_all=True,append_images=images[1:]+[images[-1]]*20,
                               duration=round(tasks.config.dt*1000),loop=0)
            print(json.dumps(result,indent=2),flush=True)
            if viewer is not None:
                while viewer.is_running():viewer.sync();time.sleep(.03)
    finally:
        if renderer is not None:renderer.close()


if __name__=='__main__':main()
