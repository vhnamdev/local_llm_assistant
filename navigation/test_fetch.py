import unittest
import numpy as np
from .arm import ArmKinematics
from .fetch import FetchMission
from .route_planner import RoutePlanner


class PlannerTests(unittest.TestCase):
    def test_detour_preserves_goal_and_whole_segment_footprint_clearance(self):
        planner=RoutePlanner([-1,-1,2,1],radius=.2,margin=.08)
        circles=np.array([[.5,0,.12,0,0]])
        route=planner.plan([0,0],[1,0],circles)
        self.assertGreater(len(route),1);np.testing.assert_array_equal(route[-1],[1,0])
        for a,b in zip([[0,0]]+route,route):
            points=np.linspace(a,b,1001)
            self.assertGreater(np.linalg.norm(points-[.5,0],axis=1).min(),.4)

    def test_no_route_and_bad_endpoints_are_rejections(self):
        planner=RoutePlanner([-1,-1,2,1],radius=.2,margin=.08)
        for start,goal,circles in (([0,0],[1,0],[[.5,0,1.1,0,0]]),([0,0],[3,0],[]),([0,0],[float('nan'),0],[])):
            with self.assertRaises(ValueError):planner.plan(start,goal,circles)
        with self.assertRaises(ValueError):planner.plan([0,0],[1,0],[[.5,y,.1,0,0] for y in (-.8,-.4,0,.4,.8)])
        with self.assertRaises(ValueError):RoutePlanner([-5,-5,5,5],radius=.2,margin=.08,resolution=.01)

    def test_clear_direct_route_retains_exact_non_grid_goal(self):
        planner=RoutePlanner([-1,-1,2,1],radius=.2,margin=.08)
        self.assertEqual(planner.plan([.03,.02],[.91,.13],[]),[[.91,.13]])


class ArmTests(unittest.TestCase):
    def test_concept_dof_and_known_zero_pose_are_not_hardware_capabilities(self):
        arm=ArmKinematics.concept()
        self.assertEqual(len(arm.names),5)
        np.testing.assert_allclose(arm.forward(np.zeros(5)),[0,0,.44],atol=1e-10)
        self.assertFalse(arm.hardware_ready);self.assertFalse(arm.collision_certified)

    def test_position_ik_roundtrip_and_joint_rate_limits(self):
        arm=ArmKinematics.concept();target=[.2,.03,.245];q=arm.inverse(target)
        self.assertLessEqual(np.linalg.norm(arm.forward(q)-target),.001)
        path=arm.trajectory(np.zeros(5),q,base_stationary=True,dt=.05,max_speed=.3)
        np.testing.assert_allclose(path[0],np.zeros(5));np.testing.assert_allclose(path[-1],q)
        self.assertLessEqual(np.abs(np.diff(path,axis=0)).max()/.05,.3+1e-10)
        self.assertTrue((path>=arm.limits[:,0]).all() and (path<=arm.limits[:,1]).all())

    def test_unreachable_targets_bad_joints_and_moving_base_refuse(self):
        arm=ArmKinematics.concept()
        with self.assertRaises(ValueError):arm.inverse([5,5,5],max_steps=20)
        with self.assertRaises(ValueError):arm.forward([10]*5)
        for stationary in (False,1):
            with self.assertRaises(ValueError):arm.trajectory(np.zeros(5),np.zeros(5),base_stationary=stationary)


class MissionTests(unittest.TestCase):
    def mission(self):
        return FetchMission({'schema':'nimo.fetch.operator.v1','object':'box','color':'yellow'},[0,0,0],[[.7,0]],now=10.,base_height_m=.105)

    def obs(self,stamp=10.,**kwargs):return {'object':'box','color':'yellow','world_xyz':[1.2,0,.35],'stamp':stamp,**kwargs}

    def grasp(self):
        task=self.mission();task.detect(self.obs(),state=[.7,0,0,0,0,0],stamp=10.,now=10.)
        task.arrived([1,0,0,0,0,0],stamp=10.1,now=10.1);return task

    def test_explicit_verifications_required_for_each_mission_stage(self):
        task=self.grasp()
        xyz=task.target_in_base([1,0,0,0,0,0],observation=self.obs(10.2),stamp=10.2,now=10.2)
        np.testing.assert_allclose(xyz,[.2,0,.245])
        task.grasp_result(held=True,stowed=True,now=10.3)
        np.testing.assert_array_equal(task.next_goal(),[0,0])
        task.arrived(np.zeros(6),stamp=10.4,now=10.4)
        task.place_result(released=True,delivery_verified=True,now=10.5)
        self.assertEqual(task.history,['search','approach','grasp','return','place','complete'])
        self.assertFalse(task.hardware_ready)

    def test_wrong_colour_stale_feedback_and_old_or_moving_target_refuse(self):
        task=self.mission();self.assertFalse(task.detect(self.obs(color='red'),state=np.zeros(6),stamp=10.,now=10.))
        self.assertEqual(task.phase,'search')
        with self.assertRaises(ValueError):task.detect(self.obs(),state=np.zeros(6),stamp=9.,now=10.)
        task=self.grasp()
        for obs in (self.obs(9.),self.obs(10.2,world_xyz=[1.5,0,.35])):
            with self.assertRaises(ValueError):task.target_in_base([1,0,0,0,0,0],observation=obs,stamp=10.2,now=10.2)

    def test_failed_grasp_or_extended_arm_never_starts_return(self):
        for held,stowed in ((False,True),(True,False)):
            task=self.grasp();task.grasp_result(held=held,stowed=stowed,now=10.2)
            self.assertEqual(task.phase,'failed')
            with self.assertRaises(ValueError):task.next_goal()

    def test_cancel_timeout_and_frozen_slm_envelope_are_not_accepted_fetch(self):
        task=self.grasp();task.cancel()
        with self.assertRaises(ValueError):task.check(10.1)
        with self.assertRaises(ValueError):task.grasp_result(held=True,stowed=True,now=10.2)
        task=self.grasp()
        with self.assertRaises(ValueError):task.grasp_result(held=True,stowed=True,now=300.)
        self.assertEqual(task.phase,'failed')
        with self.assertRaises(ValueError):FetchMission({'skill':'fetch_object','args':{'object':'box','color':'yellow'}},[0,0,0],[[1,0]],now=10.,base_height_m=.105)

    def test_search_exhaustion_and_wrong_return_heading_do_not_report_delivery(self):
        task=self.mission();task.arrived([.7,0,0,0,0,0],stamp=10.,now=10.)
        self.assertEqual(task.phase,'failed')
        task=self.grasp();task.grasp_result(held=True,stowed=True,now=10.2)
        with self.assertRaises(ValueError):task.arrived([0,0,1.,0,0,0],stamp=10.3,now=10.3)
        self.assertEqual(task.phase,'return')


if __name__=='__main__':unittest.main()
