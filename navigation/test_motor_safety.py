from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .core import Config, protect, motor_limits
from .environment import NavigationEnvironment
from .rewards import MOTOR, POLICY, RewardModel
from .sac import SAC
from .test_rewards import event


class MotorSafetyTests(unittest.TestCase):
    def test_motor_gate_does_not_plan_around_obstacles(self):
        state = np.array([0., 0, 0, .2, 0, 0])
        near = [[.45, 0, .1, 0, 0]]
        cmd, _ = protect([.2, 0, 0], state, near, Config())
        np.testing.assert_allclose(cmd, [.2, 0, 0])
        legacy, reason = protect([.2, 0, 0], state, near, Config(safety_mode='predictive'))
        self.assertEqual(reason, 'collision_guard')
        np.testing.assert_array_equal(legacy, 0)
        with self.assertRaises(ValueError):
            motor_limits([float('nan'), 0, 0], np.zeros(3), Config())

    def test_collision_is_visible_to_rl(self):
        cfg = Config(dt=1., max_speed=1., acceleration=2., robot_radius=.1, margin=.05)
        env = NavigationEnvironment('oa', config=cfg)
        env.reset(route=[[2, 0]], circles=[[.5, 0, .1, 0, 0]])
        _, _, terminal, _, info = env.step(np.array([1., 0, 0]))
        self.assertTrue(terminal)
        self.assertTrue(info['collision'])
        self.assertGreater(info['command'][0], 0)
        self.assertEqual(info['reward_terms']['collision_penalty'], 100.)

    def test_coordinator_soft_alignment_not_action_override(self):
        e = event(clearance=0.)
        near = RewardModel('coordinator', MOTOR)
        oa_terms = near.compute(replace(e, action=e.avoidance))[1]
        pf_terms = near.compute(replace(e, action=e.path))[1]
        self.assertEqual(oa_terms['oa_alignment_penalty'], 0.)
        self.assertGreater(pf_terms['oa_alignment_penalty'], 0.)
        far = replace(e, clearance=1.)
        self.assertEqual(near.compute(replace(far, action=e.path))[1]['pf_alignment_penalty'], 0.)
        self.assertGreater(near.compute(replace(far, action=e.avoidance))[1]['pf_alignment_penalty'], 0.)
        for stage in ('pf', 'oa'):
            self.assertEqual(RewardModel(stage, MOTOR).compute(e), RewardModel(stage, POLICY).compute(e))

    def test_old_checkpoint_cannot_silently_change_safety_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'old.pt'
            cfg = asdict(Config(safety_mode='predictive'))
            cfg.pop('safety_mode')  # actual historical checkpoint format
            SAC('pf', hidden=16).save(path, config=cfg, metadata={})
            with self.assertRaises(ValueError):
                SAC.load(path, 'pf', asdict(Config()))
            old = SAC.load(path, 'pf', asdict(Config(safety_mode='predictive')))
            self.assertEqual(old.stage, 'pf')


if __name__ == '__main__':
    unittest.main()
