from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .core import Config, rotation
from .environment import NavigationEnvironment
from .rewards import ANTICIPATORY, WARM, MOTOR, POLICY, RewardModel, predicted_risk
from .sac import SAC
from .test_rewards import event
from .train import expert_policies


class AnticipatoryTests(unittest.TestCase):
    def test_loaded_actor_can_finetune_without_overwriting_initial_checkpoint(self):
        from .finetune_avoidance import warm_start
        from .train import sha256
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'oa.pt'
            initial = SAC('oa', hidden=16)
            initial.reward_profile = MOTOR
            initial.save(path, config=asdict(Config()), metadata={})
            digest = sha256(path)
            agent = warm_start(path, 'oa', 7)
            before = [p.detach().clone() for p in agent.actor.parameters()]
            rng = np.random.default_rng(7)
            for _ in range(16):
                state = rng.normal(size=24)
                agent.remember(state, rng.uniform(-1, 1, 3), .2, state+.01, False)
            self.assertIsNotNone(agent.update(8))
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,agent.actor.parameters())))
            self.assertEqual(agent.reward_profile, WARM)
            self.assertEqual(sha256(path), digest)

    def test_training_encounters_are_reproducible_and_feasible(self):
        from .improve_avoidance import encounter_reset
        env = NavigationEnvironment('oa', reward_profile=ANTICIPATORY)
        for seed in range(100):
            obs, _ = encounter_reset(env, seed)
            center = env.circles[0, :2].copy()
            gaps = np.linalg.norm(np.vstack((env.state[:2], env.route.points)) - center, axis=1) - .35
            self.assertTrue((gaps > env.config.margin + env.config.waypoint_radius).all())
            speed = np.linalg.norm(env.state[3:5])
            stop = speed * env.config.sensor_timeout + speed**2 / (2 * env.config.acceleration)
            self.assertGreater(gaps[0], stop + env.config.margin)
            again, _ = encounter_reset(env, seed)
            np.testing.assert_array_equal(obs, again)
            np.testing.assert_array_equal(center, env.circles[0, :2])

    def test_development_selection_preserves_baseline_on_ties_or_more_collisions(self):
        from .improve_avoidance import choose
        baseline = dict(success=90, collision=5, timeout=5)
        unsafe = dict(success=92, collision=6, timeout=2)
        tie = dict(baseline)
        self.assertIs(choose([baseline, unsafe, tie]), baseline)
        better = dict(success=94, collision=4, timeout=2)
        self.assertIs(choose([baseline, unsafe, better]), better)

    def test_forecast_direction_and_frame(self):
        cfg = Config(acceleration=10.)
        state = np.zeros(6)
        circles = np.array([[.6, 0., .15, 0., 0.]])
        self.assertEqual(predicted_risk([1, 0, 0], state, circles, cfg), 1.)
        self.assertEqual(predicted_risk([-1, 0, 0], state, circles, cfg), 0.)
        self.assertEqual(predicted_risk([1, 0, 0], state, [], cfg), 0.)
        state[2] = .8
        circles[:, :2] = circles[:, :2] @ rotation(.8).T
        self.assertAlmostEqual(predicted_risk([1, 0, 0], state, circles, cfg), 1.)
        with self.assertRaises(ValueError):
            predicted_risk([2, 0, 0], state, circles, cfg)

    def test_motor_limited_braking_is_not_instantaneous(self):
        state = np.array([0., 0, 0, .3, 0, 0])
        circles = [[.7, 0, .15, 0, 0]]
        brake = predicted_risk([-1, 0, 0], state, circles, Config())
        self.assertGreater(brake, 0.)
        self.assertLess(brake, predicted_risk([1, 0, 0], state, circles, Config()))

    def test_policy_rewards_and_safer_expert_target(self):
        e = event(path_risk=1., avoidance_risk=0., command_risk=.5, collision=True)
        for profile in (POLICY, MOTOR):
            self.assertEqual(RewardModel('oa', profile).compute(e), RewardModel('oa', profile).compute(event(collision=True)))
        self.assertEqual(RewardModel('pf', ANTICIPATORY).compute(e), RewardModel('pf', MOTOR).compute(e))
        _, oa_terms = RewardModel('oa', ANTICIPATORY).compute(e)
        self.assertEqual(oa_terms['command_prediction_penalty'], 2.)
        self.assertEqual(oa_terms['extra_collision_penalty'], 200.)
        _, warm_terms = RewardModel('oa', WARM).compute(e)
        self.assertEqual(warm_terms['command_prediction_penalty'], .25)
        self.assertEqual(warm_terms['extra_collision_penalty'], 100.)
        self.assertEqual(warm_terms['step_penalty'], .02)
        self.assertEqual(RewardModel('pf', WARM).compute(e), RewardModel('pf', MOTOR).compute(e))
        model = RewardModel('coordinator', ANTICIPATORY)
        good = model.compute(replace(e, action=e.avoidance))[1]
        bad = model.compute(replace(e, action=e.path))[1]
        self.assertEqual(good['oa_alignment_penalty'], 0.)
        self.assertGreater(bad['oa_alignment_penalty'], 0.)
        reversed_risks = replace(e, path_risk=0., avoidance_risk=1., action=e.path)
        self.assertEqual(model.compute(reversed_risks)[1]['pf_alignment_penalty'], 0.)
        both_unsafe = model.compute(replace(e, path_risk=1., avoidance_risk=1.))[1]
        self.assertEqual(both_unsafe['oa_alignment_penalty'], 0.)
        self.assertEqual(both_unsafe['pf_alignment_penalty'], 0.)
        with self.assertRaises(ValueError):
            replace(e, command_risk=float('nan'))

    def test_reward_forecast_does_not_stop_motor_command(self):
        cfg = Config(dt=1., max_speed=1., acceleration=2., robot_radius=.1, margin=.05)
        env = NavigationEnvironment('oa', config=cfg, reward_profile=ANTICIPATORY)
        env.reset(route=[[2, 0]], circles=[[.5, 0, .1, 0, 0]])
        _, _, terminal, _, info = env.step(np.array([1., 0, 0]))
        self.assertTrue(terminal)
        self.assertTrue(info['collision'])
        self.assertEqual(info['reward_predictions']['command_risk'], 1.)
        self.assertGreater(info['command'][0], 0.)
        self.assertNotEqual(info['safety_reason'], 'collision_guard')
        self.assertEqual(info['reward_terms']['extra_collision_penalty'], 200.)

    def test_explicit_v2_frozen_expert_compatibility(self):
        cfg = asdict(Config())
        with tempfile.TemporaryDirectory() as tmp:
            pf, oa = Path(tmp)/'pf.pt', Path(tmp)/'oa.pt'
            for stage, path, profile in [('pf', pf, MOTOR), ('oa', oa, ANTICIPATORY)]:
                agent = SAC(stage, hidden=16)
                agent.reward_profile = profile
                agent.save(path, config=cfg, metadata={})
            experts = expert_policies(pf, oa, Config(), reward_profile=ANTICIPATORY)
            self.assertEqual(experts[0](np.zeros(9)).shape, (3,))
            self.assertEqual(experts[1](np.zeros(24)).shape, (3,))
            with self.assertRaises(ValueError):
                expert_policies(pf, oa, Config(), reward_profile=MOTOR)


if __name__ == '__main__':
    unittest.main()
