from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .core import Config, COORDINATOR_DIM, coordinator_observation, rotation
from .controller import NavigationController
from .environment import NavigationEnvironment
from .sac import SAC


class CoordinatorStateTests(unittest.TestCase):
    def observation(self, state, circles):
        return coordinator_observation(state, circles, Config(), np.zeros(24), np.zeros(3), np.zeros(3))

    def test_empty_and_closing_receding_crossing(self):
        state = np.zeros(6)
        empty = self.observation(state, [])
        self.assertEqual(empty.shape, (COORDINATOR_DIM,))
        self.assertTrue(np.isfinite(empty).all())
        np.testing.assert_array_equal(empty[30:35], [0, 1, 0, 1, 1])
        near = self.observation(state, [[.6, 0, .1, -.3, 0]])
        far = self.observation(state, [[.6, 0, .1, .3, 0]])
        self.assertGreater(near[32], 0)
        self.assertLess(far[32], 0)
        self.assertAlmostEqual(float(near[33]), .06, places=6)  # 1s / horizon
        self.assertEqual(far[33], 1)
        self.assertLess(near[34], far[34])
        crossing = self.observation(state, [[.6, .6, .1, -.3, 0]])
        self.assertEqual(crossing[33], 1)  # approaching but misses footprint
        overlap = self.observation(state, [[.1, 0, .1, 0, 0]])
        self.assertEqual(overlap[33], 0)

    def test_braking_and_frame_invariance(self):
        state = np.array([0., 0, 0, .3, 0, 0])
        circles = np.array([[.6, .1, .1, -.1, 0]])
        observation = self.observation(state, circles)
        self.assertAlmostEqual(float(observation[-2]), .0375, places=6)
        transform = rotation(.8)
        turned = state.copy()
        turned[2] = .8
        circles[:, :2] = circles[:, :2] @ transform.T
        circles[:, 3:] = circles[:, 3:] @ transform.T
        np.testing.assert_allclose(observation[30:], self.observation(turned, circles)[30:], atol=1e-7)

    def test_controller_environment_parity(self):
        path = lambda obs: np.array([.3, .1, 0.])
        avoidance = lambda obs: np.array([-.3, .2, .1])
        env = NavigationEnvironment('coordinator', path_policy=path, avoidance_policy=avoidance)
        expected, _ = env.reset(route=[[1., 0]], circles=[[.7, .4, .1, 0, 0]])
        captured = []
        def coordinator(obs):
            captured.append(obs)
            return np.zeros(9)
        controller = NavigationController(path, avoidance, coordinator)
        controller.set_route([[1., 0]], [0., 0])
        _, info = controller.command(env.state, env.circles, stamp=1., now=1., perception_valid=True)
        self.assertNotEqual(info['reason'], 'invalid_policy_or_state')
        np.testing.assert_array_equal(captured[0], expected)

    def test_schema_roundtrip_and_legacy_rejection(self):
        torch.set_num_threads(1)
        cfg = asdict(Config())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'coordinator.pt'
            agent = SAC('coordinator', hidden=16)
            agent.save(path, config=cfg, metadata={})
            loaded = SAC.load(path, 'coordinator', cfg)
            np.testing.assert_array_equal(agent.act(np.zeros(47)), loaded.act(np.zeros(47)))
            ck = torch.load(path, weights_only=True)
            del ck['observation_schema']
            legacy = Path(tmp) / 'legacy.pt'
            torch.save(ck, legacy)
            with self.assertRaisesRegex(ValueError, 'observation schema mismatch'):
                SAC.load(legacy, 'coordinator', cfg)


if __name__ == '__main__':
    unittest.main()
