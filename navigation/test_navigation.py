"""Contract/integration checks, no hardware and no external test dependencies."""
from dataclasses import asdict
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .core import Config, Route, clearance, fuse, observations, obstacles, protect, scale_action
from .controller import NavigationController
from .environment import NavigationEnvironment
from .sac import SAC


class GeometryTests(unittest.TestCase):
    def test_body_axes_and_ordered_waypoints(self):
        state = np.array([0, 0, math.pi / 2, 0, 0, 0])
        route = Route([[1, 0], [0, 0]], [0, 0])
        route.advance(state[:2], .12)
        self.assertEqual(route.index, 0)
        pf, oa = observations(state, route, [], Config())
        self.assertEqual(pf.shape, (9,))
        self.assertEqual(oa.shape, (24,))
        np.testing.assert_allclose(pf[:2], [0, -.2], atol=1e-7)
        route.advance(np.array([1., 0]), .12)
        self.assertEqual(route.index, 1)
        route.advance(np.array([0., 0]), .12)
        self.assertTrue(route.complete)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Config(max_speed=float('nan'))
        for points in ([], [[float('nan'), 0]], [[1, 2, 3]]):
            with self.assertRaises(ValueError):
                Route(points, [0, 0])
        with self.assertRaises(ValueError):
            obstacles([[0, 0, -.1, 0, 0]])
        with self.assertRaises(ValueError):
            scale_action([2, 0, 0], Config())

    def test_velocity_and_acceleration_norm(self):
        cfg = Config()
        cmd = scale_action([1, 1, 1], cfg)
        self.assertAlmostEqual(np.linalg.norm(cmd[:2]), .3)
        protected, reason = protect(cmd, np.zeros(6), [], cfg)
        self.assertEqual(reason, 'motor_limited')
        self.assertAlmostEqual(np.linalg.norm(protected[:2]), cfg.acceleration * cfg.dt)
        self.assertAlmostEqual(protected[2], cfg.yaw_acceleration * cfg.dt)

    def test_axis_authority_has_stop_and_no_residual(self):
        path = np.array([1., .5, -.5])
        avoidance = -path
        cmd, weights = fuse(np.zeros(9), path, avoidance)
        np.testing.assert_allclose(cmd, 0)
        np.testing.assert_allclose(weights.sum(1), 1)
        stop = np.tile([-1, -1, 1], 3)
        cmd, weights = fuse(stop, path, path)
        self.assertTrue((weights[:, 2] > .99).all())
        self.assertLess(np.linalg.norm(cmd), .01)
        with self.assertRaises(ValueError):
            fuse(np.zeros(8), path, avoidance)

    def test_swept_obstacle_and_incoming_motion(self):
        cfg = Config(dt=1., max_speed=1., acceleration=2., robot_radius=.1, margin=.05, safety_mode='predictive')
        cmd, reason = protect([1, 0, 0], np.zeros(6), [[.5, 0, .05, 0, 0]], cfg)
        np.testing.assert_array_equal(cmd, 0)
        self.assertEqual(reason, 'collision_guard')
        cmd, reason = protect([0, 0, 0], np.zeros(6), [[1, 0, .1, -4, 0]], Config(safety_mode='predictive'))
        self.assertEqual(reason, 'collision_guard')


class RuntimeTests(unittest.TestCase):
    def controller(self, path=None):
        c = NavigationController(path or (lambda obs: np.array([1., 0, 0])),
                                 lambda obs: np.array([1., 0, 0]), lambda obs: np.zeros(9))
        c.set_route([[1, 0]], [0, 0])
        return c

    def test_stale_missing_and_corrupt_inputs_fail_closed(self):
        c = self.controller()
        for stamp, now in ((0., 1.), (2., 1.), (float('nan'), 1.)):
            cmd, info = c.command(np.zeros(6), [], stamp=stamp, now=now, perception_valid=True)
            np.testing.assert_array_equal(cmd, 0)
        cmd, info = c.command(np.zeros(6), [], stamp=0., now=0., perception_valid=False)
        self.assertEqual(info['reason'], 'stale_or_invalid_perception')
        c = self.controller(path=lambda obs: np.array([float('nan'), 0, 0]))
        cmd, info = c.command(np.zeros(6), [], stamp=0., now=0., perception_valid=True)
        self.assertEqual(info['reason'], 'invalid_policy_or_state')
        np.testing.assert_array_equal(cmd, 0)

    def test_stop_latch_and_cancel_during_policy(self):
        c = self.controller()
        def interrupted(obs):
            c.emergency_stop()
            return np.array([1., 0, 0])
        c.path_policy = interrupted
        cmd, info = c.command(np.zeros(6), [], stamp=0., now=0., perception_valid=True)
        np.testing.assert_array_equal(cmd, 0)
        c.set_route([[1, 0]], [0, 0])
        cmd, info = c.command(np.zeros(6), [], stamp=0., now=0., perception_valid=True)
        self.assertEqual(info['reason'], 'estop')
        c.emergency_stop()
        c.clear_emergency_stop()
        cmd, info = c.command(np.zeros(6), [], stamp=0., now=0., perception_valid=True)
        self.assertEqual(info['reason'], 'idle')

    def test_valid_command_and_completion(self):
        c = self.controller()
        cmd, info = c.command(np.zeros(6), [], stamp=0., now=0., perception_valid=True)
        self.assertGreater(cmd[0], 0)
        cmd, info = c.command([1, 0, 0, 0, 0, 0], [], stamp=0., now=0., perception_valid=True)
        self.assertEqual(info['reason'], 'complete')
        np.testing.assert_array_equal(cmd, 0)

    def test_missing_perception_and_inference_deadline(self):
        c = self.controller()
        cmd, info = c.command(np.zeros(6), [], stamp=0., now=0.)
        self.assertEqual(info['reason'], 'stale_or_invalid_perception')
        with patch('navigation.controller.time.monotonic', side_effect=[0., 1.]):
            cmd, info = c.command(np.zeros(6), [], stamp=0., now=0., perception_valid=True)
        self.assertEqual(info['reason'], 'inference_deadline')
        np.testing.assert_array_equal(cmd, 0)

    def test_route_deadline_cancels_task(self):
        with patch('navigation.controller.time.monotonic', return_value=0.):
            c = self.controller()
        with patch('navigation.controller.time.monotonic', return_value=31.):
            cmd, info = c.command(np.zeros(6), [], stamp=31., now=31., perception_valid=True)
        self.assertEqual(info['reason'], 'task_timeout')
        self.assertIsNone(c.route)
        np.testing.assert_array_equal(cmd, 0)


class LearningTests(unittest.TestCase):
    def test_environment_seed_and_time_limit_bootstrap(self):
        env = NavigationEnvironment('oa', max_steps=1)
        a, _ = env.reset(17)
        world = env.circles.copy()
        b, _ = env.reset(17)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(world, env.circles)
        next_obs, reward, terminated, truncated, info = env.step(np.zeros(3))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        agent = SAC('oa', hidden=16)
        agent.remember(a, np.zeros(3), reward, next_obs, terminated)
        self.assertEqual(agent.replay[-1][-1], 0.)
        with self.assertRaises(ValueError):
            env.step(np.zeros(3))

    def test_random_training_waypoints_are_not_inside_obstacle_envelopes(self):
        for seed in range(50):
            env = NavigationEnvironment('oa')
            env.reset(seed)
            for point in env.route.points:
                gaps = np.linalg.norm(env.circles[:, :2] - point, axis=1) - env.circles[:, 2] - env.config.robot_radius
                self.assertGreater(float(gaps.min()), env.config.margin)

    def test_simulator_detects_moving_obstacle_tunneling(self):
        env = NavigationEnvironment('oa', config=Config(dt=1.), max_steps=3)
        env.reset(route=[[2, 0]], circles=[[.7, 0, .1, -1.4, 0]])
        _, _, terminated, _, info = env.step(np.zeros(3))
        self.assertTrue(terminated)
        self.assertTrue(info['collision'])

    def test_real_sac_update_and_checkpoint_contract(self):
        torch.set_num_threads(1)
        agent = SAC('pf', hidden=16)
        rng = np.random.default_rng(7)
        for i in range(16):
            s = rng.normal(size=9)
            agent.remember(s, rng.uniform(-1, 1, 3), .1, s + .1, i % 3 == 0)
        before = [p.detach().clone() for p in agent.actor.parameters()]
        losses = agent.update(8)
        self.assertTrue(all(math.isfinite(v) for v in losses.values()))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, agent.actor.parameters())))
        cfg = asdict(Config())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pf.pt'
            agent.save(path, config=cfg, metadata={})
            loaded = SAC.load(path, 'pf', cfg)
            np.testing.assert_array_equal(agent.act(np.zeros(9)), loaded.act(np.zeros(9)))
            with self.assertRaises(ValueError):
                SAC.load(path, 'oa', cfg)
            with self.assertRaises(ValueError):
                SAC.load(path, 'pf', {**cfg, 'max_speed': .2})

    def test_complete_unobstructed_waypoint_episode(self):
        env = NavigationEnvironment('pf', max_steps=300)
        obs, _ = env.reset(route=[[.6, 0], [.6, .6]], circles=[])
        for _ in range(300):
            delta = obs[:2] * env.config.sensor_range
            action = np.array([np.clip(delta[0] * 2, -1, 1), np.clip(delta[1] * 2, -1, 1), 0])
            obs, _, terminal, truncated, info = env.step(action)
            if terminal or truncated:
                break
        self.assertTrue(info['success'])
        self.assertFalse(info['collision'])
        self.assertEqual(info['waypoint_index'], 2)


if __name__ == '__main__':
    unittest.main()
