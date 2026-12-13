from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from .core import Config, Route, fuse
from .control import ShootingMPC, VelocityPID, execution_control
from .controller import NavigationController
from .environment import NavigationEnvironment
from .rewards import RECOVERY, WARM, RewardModel
from .sac import SAC
from .test_rewards import event


class ControlPipelineTests(unittest.TestCase):
    def test_whole_authority_never_synthesizes_an_expert_action(self):
        rng=np.random.default_rng(4)
        pf,oa=np.array([1.,-.2,.4]),np.array([-.3,.7,-.8])
        for _ in range(100):
            action,weights=fuse(rng.uniform(-1,1,9),pf,oa,mode='whole')
            self.assertTrue(any(np.array_equal(action,a) for a in (pf,oa,np.zeros(3))))
            np.testing.assert_array_equal(weights[0],weights[1])
            self.assertEqual(int(weights[0].sum()),1)
        with self.assertRaises(ValueError):
            fuse(np.zeros(9),pf,oa,mode='unknown')

    def test_mpc_avoids_static_obstacle_that_bad_reference_hits(self):
        for controlled in (False,True):
            execution={'fusion':'axis','control':ShootingMPC().contract() if controlled else None}
            env=NavigationEnvironment('oa',execution=execution,reward_profile=RECOVERY)
            env.reset(route=[[1.2,0],[2.4,0]],circles=[[.6,0,.15,0,0]])
            for _ in range(300):
                _,_,terminal,truncated,info=env.step(np.array([1.,0,0]))
                if terminal or truncated:break
            self.assertEqual(info['success'],controlled)
            self.assertEqual(info['collision'],not controlled)
            if controlled:self.assertGreater(info['minimum_clearance'],env.config.margin-1e-8)

    def test_infeasible_control_respects_actual_braking_not_instant_stop(self):
        env=NavigationEnvironment('oa',execution={'fusion':'axis','control':ShootingMPC().contract()})
        env.reset(route=[[2,0]],state=[0,0,0,.3,0,0],circles=[[.36,0,.15,0,0]])
        _,_,terminal,_,info=env.step(np.ones(3))
        self.assertEqual(info['control']['status'],'infeasible_braking')
        self.assertAlmostEqual(info['command'][0],.26)
        self.assertTrue(terminal)
        self.assertTrue(info['collision'])
        self.assertNotEqual(info['safety_reason'],'collision_guard')

    def test_controller_and_environment_use_same_control_and_fusion(self):
        pf=lambda obs:np.array([1.,0.,0.])
        oa=lambda obs:np.array([0.,1.,0.])
        coordinator=lambda obs:np.tile([1.,-1.,-1.],3)
        for mode in ('axis','whole'):
            for control in (ShootingMPC().contract(),VelocityPID().contract()):
                execution={'fusion':mode,'control':control}
                env=NavigationEnvironment('coordinator',path_policy=pf,avoidance_policy=oa,execution=execution,reward_profile=RECOVERY)
                env.reset(route=[[1.2,0],[2.4,0]],circles=[[.6,0,.15,0,0]])
                runtime=NavigationController(pf,oa,coordinator,execution=execution)
                runtime.set_route(env.route.points,[0,0])
                for _ in range(3):
                    command,info=runtime.command(env.state,env.circles,stamp=time.monotonic(),perception_valid=True)
                    self.assertIn(info['reason'],('ok','motor_limited'))
                    _,_,_,_,step=env.step(coordinator(None))
                    np.testing.assert_allclose(command,step['command'],atol=1e-9)
                runtime.cancel()
                if hasattr(runtime.control,'integral'):np.testing.assert_array_equal(runtime.control.integral,0.)

    def test_execution_checkpoint_contract_rejects_wrong_fusion_and_control(self):
        cfg=asdict(Config())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'co.pt'
            agent=SAC('coordinator',hidden=16)
            agent.execution={'fusion':'whole','control':ShootingMPC().contract()}
            agent.save(path,config=cfg,metadata={})
            with self.assertRaisesRegex(ValueError,'fusion/control'):
                SAC.load(path,'coordinator',cfg)
            loaded=SAC.load(path,'coordinator',cfg,execution=agent.execution)
            self.assertEqual(loaded.execution,agent.execution)
        with self.assertRaises(ValueError):execution_control({'fusion':'invalid','control':None})
        with self.assertRaises(ValueError):execution_control({'fusion':'axis','control':{'kind':'unknown'}})
        with self.assertRaises(ValueError):ShootingMPC(horizon=0)

    def test_pid_feedback_on_lagged_test_plant_and_anti_windup(self):
        cfg=Config()
        pid=VelocityPID()
        state=np.zeros(6)
        uncontrolled=np.zeros(3)
        controlled_error=plain_error=0.
        reference=np.array([.15,0,0])
        for step in range(100):
            command,_=pid.refine(reference,state,None,[],cfg)
            state[3:]+=(command-state[3:])*.2
            uncontrolled+=(reference-uncontrolled)*.2
            if step<10:
                controlled_error+=abs(reference[0]-state[3])
                plain_error+=abs(reference[0]-uncontrolled[0])
        self.assertLess(controlled_error,plain_error)
        self.assertLess(abs(state[3]-.15),.01)
        for _ in range(1000):pid.refine([.3,0,0],np.zeros(6),None,[],cfg)
        self.assertLessEqual(np.abs(pid.integral).max(),cfg.max_speed)
        pid.reset()
        np.testing.assert_array_equal(pid.integral,0.)

    def test_reward_uses_applied_velocity_and_recovers_after_stall(self):
        env=NavigationEnvironment('oa',reward_profile=RECOVERY)
        env.reset(route=[[2,0]],circles=[])
        _,_,_,_,info=env.step(np.array([1.,0.,0.]))
        self.assertAlmostEqual(info['reward_terms']['action_penalty'],.005*(.04/.3)**2)
        model=RewardModel('oa',RECOVERY)
        e=event(progress=0.,speed=0.,command_risk=0.)
        for _ in range(10):_,terms=model.compute(e)
        self.assertEqual(terms['recovery_stall_penalty'],.3)
        _,terms=model.compute(replace(e,progress=.01,speed=.1))
        self.assertEqual(terms['recovery_stall_penalty'],0.)
        self.assertGreater(terms['safe_progress_reward'],0.)
        _,risky=model.compute(replace(e,command_risk=1.))
        self.assertEqual(risky['recovery_stall_penalty'],0.)
        self.assertEqual(RewardModel('pf',RECOVERY).compute(e),RewardModel('pf',WARM).compute(e))


if __name__=='__main__':unittest.main()
