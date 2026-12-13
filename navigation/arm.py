"""FK/position-only IK for a described MuJoCo arm; no servo execution or grasp claims."""
from pathlib import Path
import math
import numpy as np
from .core import vector


class ArmKinematics:
    hardware_ready=False
    collision_certified=False

    def __init__(self,model,joint_names,tip_body,tip_offset,base_body='nimo'):
        import mujoco
        self.mujoco=mujoco;self.model=model;self.data=mujoco.MjData(model)
        joints=[model.joint(name) for name in joint_names]
        if not joints or len(set(joint_names))!=len(joints) or any(j.type[0]!=mujoco.mjtJoint.mjJNT_HINGE or not j.limited[0] for j in joints):
            raise ValueError('Expected distinct limited revolute positioning joints')
        self.names=tuple(joint_names);self.qids=[int(j.qposadr[0]) for j in joints];self.dofs=[int(j.dofadr[0]) for j in joints]
        self.limits=np.array([j.range for j in joints]);self.body=model.body(tip_body).id
        self.base=model.body(base_body).id
        self.offset=vector(tip_offset,3,'tip offset')

    @classmethod
    def concept(cls):
        import mujoco
        model=mujoco.MjModel.from_xml_path(str(Path(__file__).parent/'scenes/nimo_planar.xml'))
        return cls(model,['arm_base_yaw','arm_shoulder','arm_elbow','arm_wrist_pitch','arm_wrist_roll'],'wrist_roll',[0,0,.025])

    def _forward(self,q):
        q=vector(q,len(self.names),'joint positions')
        if np.any(q<self.limits[:,0]) or np.any(q>self.limits[:,1]):raise ValueError('Joint limit exceeded')
        self.data.qpos[self.qids]=q;self.mujoco.mj_forward(self.model,self.data)
        world=self.data.xpos[self.body]+self.data.xmat[self.body].reshape(3,3)@self.offset
        return self.data.xmat[self.base].reshape(3,3).T@(world-self.data.xpos[self.base])

    def forward(self,q):return self._forward(q).copy()

    def inverse(self,target,seed=None,*,tolerance=.001,max_steps=250):
        target=vector(target,3,'target in robot base frame')
        if not math.isfinite(tolerance) or not 0<tolerance<=.01 or type(max_steps) is not int or not 1<=max_steps<=1000:
            raise ValueError('Invalid bounded IK budget')
        q=np.mean(self.limits,axis=1) if seed is None else vector(seed,len(self.names),'IK seed')
        for _ in range(max_steps):
            tip=self._forward(q);error=target-tip
            if np.linalg.norm(error)<=tolerance:return q.copy()
            base_rotation=self.data.xmat[self.base].reshape(3,3)
            world=self.data.xpos[self.base]+base_rotation@tip
            jac=np.zeros((3,self.model.nv));self.mujoco.mj_jac(self.model,self.data,jac,None,world,self.body)
            jac=base_rotation.T@jac[:,self.dofs];step=jac.T@np.linalg.solve(jac@jac.T+.002**2*np.eye(3),error)
            q=np.clip(q+np.clip(step,-.12,.12),self.limits[:,0],self.limits[:,1])
        raise ValueError('IK target unreachable or solver did not converge')

    def trajectory(self,start,end,*,base_stationary,dt=.05,max_speed=.3):
        if base_stationary is not True:raise ValueError('Base must be stationary for an arm candidate')
        start=vector(start,len(self.names),'trajectory start');end=vector(end,len(self.names),'trajectory end')
        self.forward(start);self.forward(end)
        if not np.isfinite([dt,max_speed]).all() or dt<=0 or max_speed<=0:raise ValueError('Invalid trajectory limits')
        steps=max(1,math.ceil(np.max(np.abs(end-start))/(dt*max_speed)))
        if steps>10000:raise ValueError('Trajectory exceeds bounded budget')
        return np.linspace(start,end,steps+1)
