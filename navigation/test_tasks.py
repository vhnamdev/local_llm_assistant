import importlib
import importlib.util
import math
from pathlib import Path
import sys
import time
import unittest

import numpy as np

from .controller import NavigationController
from .control import ShootingMPC
from .core import Config,advance_kinematics,motor_limits
from .environment import NavigationEnvironment
from .tasks import MotionTasks


def tasks():
    def path(obs):
        delta=obs[:2];norm=np.linalg.norm(delta)
        return np.r_[delta/max(norm,1e-9),0.]
    return MotionTasks(NavigationController(path,lambda obs:np.zeros(3),lambda obs:np.tile([1.,-1.,-1.],3),
                       execution={'fusion':'axis','control':ShootingMPC().contract()}))


def finish(controller,state,circles,now):
    for i in range(300):
        tick=now+(i+1)*controller.config.dt
        command,info=controller.command(state,circles,stamp=tick,now=tick,perception_valid=True)
        if info['status']!='running':return state,info
        state,circles,gap=advance_kinematics(state,motor_limits(command,state[3:],controller.config),circles,controller.config)
        if gap<=0:raise AssertionError('Task collided')
    raise AssertionError('Task timed out')


class MotionTaskTests(unittest.TestCase):
    def test_move_holds_requested_heading_before_mpc(self):
        nav=NavigationController(lambda obs:np.array([1.,0.,1.]),lambda obs:np.zeros(3),
                                 lambda obs:np.tile([1.,-1.,-1.],3),
                                 execution={'fusion':'axis','control':ShootingMPC().contract()})
        task=MotionTasks(nav);state=np.zeros(6);now=time.monotonic()
        task.move(.5,state,[],now=now)
        command,_=task.command(state,[],stamp=now+.1,now=now+.1,perception_valid=True)
        self.assertAlmostEqual(command[2],0.)

    def test_short_move_does_not_complete_at_acceptance_and_uses_pose_tolerance(self):
        task=tasks();state=np.zeros(6);now=time.monotonic()
        result=task.move(.1,state,[],now=now)
        self.assertEqual(result['status'],'running')
        final,info=finish(task,state,[],now)
        self.assertEqual(info['status'],'complete')
        self.assertLessEqual(abs(final[0]-.1),.01)
        self.assertGreater(final[0],.08)
        self.assertEqual(info['policy_steps'],0)

    def test_real_bundle_backward_obstacle_regression(self):
        from .tasks import load_motion_bundle
        import torch
        path=Path(__file__).parent/'runs/control_campaign_v4/candidate_bundle.json'
        if not path.exists():self.skipTest('Navigation checkpoints unavailable')
        torch.set_num_threads(1)
        task,_=load_motion_bundle(path);now=time.monotonic()
        task.move(-1.,np.zeros(6),[[-.5,0,.1,0,0]],now=now)
        state,info=finish(task,np.zeros(6),np.array([[-.5,0,.1,0,0]]),now)
        self.assertEqual(info['status'],'complete')
        self.assertLessEqual(np.linalg.norm(state[:2]-[-1.,0.]),task.position_tolerance)

    def test_forward_backward_displacement_uses_initial_heading(self):
        for distance in (.5,-.5):
            task=tasks();state=np.array([1.,2.,math.pi/2,0,0,0]);now=time.monotonic()
            task.move(distance,state,[],now=now)
            final,info=finish(task,state,[],now)
            np.testing.assert_allclose(final[:2],[1.,2.+distance],atol=.01)
            self.assertGreater(info['policy_steps'],0)
            self.assertLess(abs(math.atan2(math.sin(final[2]-math.pi/2),math.cos(final[2]-math.pi/2))),task.yaw_tolerance)

    def test_left_right180_respect_direction_through_yaw_wrap(self):
        for angle in (math.pi,-math.pi):
            task=tasks();state=np.array([0.,0.,2.9,0,0,0]);now=time.monotonic()
            task.turn(angle,state,[],now=now)
            previous=state[2];rotation=0.
            for i in range(300):
                tick=now+(i+1)*.1
                cmd,info=task.command(state,[],stamp=tick,now=tick,perception_valid=True)
                if info['status']=='complete':break
                state,_,_=advance_kinematics(state,motor_limits(cmd,state[3:],task.config),[],task.config)
                rotation+=math.atan2(math.sin(state[2]-previous),math.cos(state[2]-previous));previous=state[2]
            self.assertEqual(info['status'],'complete')
            self.assertLessEqual(abs(rotation-angle),task.yaw_tolerance)

    def test_stale_data_deadline_and_latched_stop(self):
        task=tasks();state=np.zeros(6)
        task.move(.5,state,[],now=10.)
        cmd,info=task.command(state,[],stamp=10.,now=11.,perception_valid=True)
        np.testing.assert_array_equal(cmd,0.)
        self.assertEqual(info['reason'],'stale_or_invalid_perception')
        _,info=task.command(state,[],stamp=41.,now=41.,perception_valid=True)
        self.assertEqual(info['status'],'timeout')
        task.emergency_stop()
        with self.assertRaises(ValueError):task.move(.5,state,[],now=42.)
        task.clear_emergency_stop()
        self.assertIsNone(task.goal)
        task.move(.5,state,[],now=42.)
        task.cancel()
        cmd,_=task.command(state,[],stamp=42.,now=42.,perception_valid=True)
        np.testing.assert_array_equal(cmd,0.)

    def test_blocked_endpoint_and_invalid_numerical_requests_do_not_start(self):
        task=tasks()
        with self.assertRaises(ValueError):task.move(.2,np.zeros(6),[[.3,0,.1,0,0]],now=0.)
        self.assertIsNone(task.goal)
        for value in (True,float('nan'),2.):
            with self.assertRaises(ValueError):task.move(value,np.zeros(6),[],now=0.)
        self.assertIsNone(task.goal)

    def test_shared_physics_world_frame_and_swept_collision(self):
        cfg=Config(dt=1.)
        state=np.array([0.,0.,math.pi/2,0,0,0])
        after,circles,gap=advance_kinematics(state,[.2,0,0],[],cfg)
        np.testing.assert_allclose(after[:2],[0,.2],atol=1e-12)
        np.testing.assert_array_equal(state,[0,0,math.pi/2,0,0,0])
        _,_,gap=advance_kinematics(np.zeros(6),[0,0,0],[[.7,0,.1,-1.4,0]],cfg)
        self.assertLess(gap,0.)

    def test_physics_extraction_matches_historical_environment(self):
        snapshot=Path(__file__).parent/'runs/control_campaign_v4/source_snapshot'
        if not snapshot.exists():self.skipTest('Historical source snapshot unavailable')
        name='nimo_nav_pre_bridge'
        if name not in sys.modules:
            spec=importlib.util.spec_from_file_location(name,snapshot/'__init__.py',submodule_search_locations=[str(snapshot)])
            module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
        old=importlib.import_module(name+'.environment')
        rng=np.random.default_rng(4)
        for stage in ('oa','coordinator'):
            kwargs={'path_policy':lambda obs:np.array([.7,.2,0.]),'avoidance_policy':lambda obs:np.array([-.5,.3,.1])}
            before=old.NavigationEnvironment(stage,**kwargs)
            after=NavigationEnvironment(stage,**kwargs)
            a,_=before.reset(99);b,_=after.reset(99)
            np.testing.assert_array_equal(a,b)
            state_alias=after.state;circles_alias=after.circles
            for _ in range(30):
                action=rng.uniform(-1,1,9 if stage=='coordinator' else 3)
                a=before.step(action);b=after.step(action)
                np.testing.assert_array_equal(before.state,after.state)
                np.testing.assert_array_equal(before.circles,after.circles)
                np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[1:4],b[1:4])
                self.assertIs(after.state,state_alias);self.assertIs(after.circles,circles_alias)
                if a[2] or a[3]:break


if __name__=='__main__':unittest.main()
