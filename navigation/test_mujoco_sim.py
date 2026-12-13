import importlib.util
import unittest

import numpy as np

from .core import Config


@unittest.skipUnless(importlib.util.find_spec('mujoco'),'Install navigation/requirements-simulation.txt for MuJoCo checks')
class MuJoCoTests(unittest.TestCase):
    def test_multiwaypoint_scene_annotations_show_labels_and_robot_goal_line(self):
        import mujoco
        from .mujoco_sim import MuJoCoWorld
        from .mujoco_console import annotate,WAYPOINTS,OBSTACLES
        world=MuJoCoWorld(circles=OBSTACLES,waypoints=WAYPOINTS)
        scene=mujoco.MjvScene(world.model,maxgeom=512)
        annotate(scene,world.state(),WAYPOINTS,0,[[0.,0.],[.1,0.],[.2,.1]])
        labels=[g.label for g in scene.geoms[:scene.ngeom]]
        self.assertIn('WP1',labels);self.assertIn(f'WP{len(WAYPOINTS)}',labels)
        self.assertTrue(np.all(np.isfinite(scene.geoms[scene.ngeom-1].pos)))
        self.assertGreater(scene.geoms[scene.ngeom-1].size[2],0.)

    def test_motion_uses_servo_and_physics_not_pose_teleportation(self):
        from .mujoco_sim import MuJoCoWorld
        world=MuJoCoWorld()
        state,collision,_,reference=world.step([.2,0,0])
        self.assertFalse(collision)
        self.assertGreater(state[0],0.)
        self.assertLess(state[0],reference[0]*Config().dt)
        self.assertLess(state[3],reference[0])
        self.assertTrue(np.all(np.abs(world.data.actuator_force[:3])<=np.array(world.servo_contract['force_limits'])+1e-8))
        self.assertEqual(world.model.nv,9)

    def test_body_velocity_is_transformed_to_world_and_stop_brakes(self):
        from .mujoco_sim import MuJoCoWorld
        world=MuJoCoWorld(state=[0,0,np.pi/2,0,0,0])
        for _ in range(15):state,_,_,_=world.step([.2,0,0])
        self.assertLess(abs(state[0]),1e-8);self.assertGreater(state[1],.1)
        before=state[1]
        for _ in range(20):state,_,_,_=world.step([0,0,0])
        self.assertGreater(state[1],before)
        self.assertLess(np.linalg.norm(state[3:]),1e-6)

    def test_deliberate_obstacle_contact_is_reported_by_physics(self):
        from .mujoco_sim import MuJoCoWorld
        world=MuJoCoWorld(circles=[[.5,0,.1,0,0]])
        hit=False
        for _ in range(40):
            _,hit,_,_=world.step([.3,0,0])
            if hit:break
        self.assertTrue(hit)
        self.assertGreater(world.data.ncon,0)

    def test_invalid_initial_geometry_and_moving_obstacles_rejected(self):
        from .mujoco_sim import MuJoCoWorld
        for circles in ([[0,0,.1,0,0]],[[.5,0,.1,.1,0]]):
            with self.assertRaises(ValueError):MuJoCoWorld(circles=circles)

    def test_added_arm_is_actuated_and_held_inside_joint_limits(self):
        from .mujoco_sim import MuJoCoWorld
        world=MuJoCoWorld()
        self.assertEqual(world.model.nu,9)
        self.assertGreater(world.servo_contract['effective_inertia'][0],5.)
        for _ in range(30):world.step([.2,.05,.1])
        self.assertTrue(np.all(world.data.qpos[3:]>=world.model.jnt_range[3:,0]))
        self.assertTrue(np.all(world.data.qpos[3:]<=world.model.jnt_range[3:,1]))
        self.assertLess(np.max(np.abs(world.data.qpos[3:])),.01)

    @unittest.skipUnless(importlib.util.find_spec('inference'),'Run with PYTHONPATH=brain for Rust/SLM integration check')
    def test_rust_task_runs_in_mujoco_and_timeout_finishes_braking(self):
        from .mujoco_sim import MuJoCoWorld,run_episode
        from inference.navigation import LanguageNavigation
        from inference.test_navigation import Planner
        from .test_tasks import tasks
        action={'skill':'move','args':{'direction':'forward','distance_cm':50}}
        runtime=LanguageNavigation(Planner(action),tasks())
        result,trace=run_episode(runtime,MuJoCoWorld(),'move')
        self.assertTrue(result['task_success']);self.assertFalse(result['collision'])
        self.assertEqual(result['submission']['execution']['backend'],'rust_skills')
        self.assertLess(abs(result['final_state'][0]-.5),.01)
        result,trace=run_episode(runtime,MuJoCoWorld(),'move',max_steps=1)
        self.assertEqual(result['terminal_reason'],'simulation_timeout')
        self.assertFalse(result['task_success']);self.assertIsNone(runtime.tasks.goal)
        self.assertLess(np.linalg.norm(result['final_state'][3:]),.015)
        self.assertGreater(len(trace),1)


if __name__=='__main__':unittest.main()
