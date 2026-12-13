"""Arithmetic, source-equation parity, gating, transition and checkpoint checks."""
import ast
from dataclasses import asdict, replace
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from .core import Config
from .environment import NavigationEnvironment
from .rewards import RewardEvent, RewardModel, POLICY, LEGACY
from .sac import SAC

SOURCE = Path('/home/ansl/hoang_nam_workplace/usv_multi_policy_rl')


def event(**updates):
    e = RewardEvent(progress=.02, distance=.8, heading=.4, cte=.03, clearance=.2,
                    obstacle_bearing=0., speed=.1, action=np.array([.2, .3, .4]),
                    path=np.array([1., 0., 1.]), avoidance=np.array([-1., 0., -1.]),
                    authorities=np.full((3, 3), 1. / 3.))
    return replace(e, **updates)


class RewardTests(unittest.TestCase):
    def test_separate_known_arithmetic(self):
        e = event()
        self.assertAlmostEqual(RewardModel('pf').compute(e)[0], .32)
        self.assertAlmostEqual(RewardModel('oa').compute(e)[0], .55855)
        self.assertAlmostEqual(RewardModel('coordinator').compute(e)[0], 1.2 - .4 - .07 - 20./9 - .02)
        for stage, bonus in (('pf', 60.), ('oa', 200.), ('coordinator', 240.)):
            model = RewardModel(stage)
            base, terms = model.compute(e)
            final, terms = model.compute(replace(e, success=True, waypoints_reached=1))
            self.assertAlmostEqual(final - base, bonus)
            summed = sum(v if k.endswith(('reward', 'bonus')) else -v for k, v in terms.items() if k != 'total')
            self.assertAlmostEqual(summed, final)

    def test_recovery_patience_risk_and_reset(self):
        stop = np.tile([0., 0., 1.], (3, 1))
        e = event(progress=0., distance=1., clearance=1., speed=0., authorities=stop)
        model = RewardModel('coordinator')
        for _ in range(9):
            _, terms = model.compute(e)
            self.assertEqual(terms['stall_penalty'], 0.)
            self.assertEqual(terms['pf_recovery_penalty'], 0.)
            self.assertEqual(terms['stop_authority_penalty'], 0.)
        _, terms = model.compute(e)
        self.assertAlmostEqual(terms['stall_penalty'], .15)
        self.assertAlmostEqual(terms['pf_recovery_penalty'], .05)
        self.assertAlmostEqual(terms['stop_authority_penalty'], .05)
        _, terms = model.compute(replace(e, clearance=.01))
        self.assertEqual(terms['pf_recovery_penalty'], 0.)
        self.assertEqual(terms['stop_authority_penalty'], 0.)
        model.reset()
        self.assertEqual((model.stall_steps, model.recovery_steps, model.stop_steps), (0, 0, 0))

    def test_source_mode_gates_and_opt_in_risk(self):
        weights = np.tile([.9, .1, 0.], (3, 1))
        e = event(authorities=weights, clearance=.01)
        _, central = RewardModel('coordinator').compute(e)
        self.assertEqual(central['pf_reference_penalty'], 0.)
        self.assertEqual(central['avoidance_conflict_penalty'], 0.)
        self.assertEqual(central['risk_oa_penalty'], 0.)
        _, enabled = RewardModel('coordinator', enable_risk_oa=True).compute(e)
        self.assertGreater(enabled['risk_oa_penalty'], 0.)
        _, blend = RewardModel('coordinator').compute(replace(e, mode='blend'))
        self.assertGreater(blend['avoidance_conflict_penalty'], 0.)
        _, direct = RewardModel('coordinator').compute(replace(e, mode='direct', clearance=1.))
        self.assertGreater(direct['pf_reference_penalty'], 0.)

    def test_collision_costs_and_no_wrong_pf_collision_term(self):
        e = event()
        for stage, amount in (('pf', 0.), ('oa', 100.), ('coordinator', 300.)):
            model = RewardModel(stage)
            self.assertAlmostEqual(model.compute(replace(e, collision=True))[0] - model.compute(e)[0], -amount)

    def test_target_switch_credits_previous_segment(self):
        env = NavigationEnvironment('pf')
        env.reset(route=[[.13, 0.], [.13, 1.]], circles=[])
        env.state[3] = .3
        _, reward, _, _, info = env.step(np.array([1., 0., 0.]))
        self.assertEqual(info['waypoint_index'], 1)
        self.assertAlmostEqual(info['reward_terms']['heading_penalty'], 0.)
        self.assertAlmostEqual(info['reward_terms']['progress_reward'], .6)
        self.assertAlmostEqual(reward, 10.59)

    def test_legacy_formula_and_checkpoint_guard(self):
        e = event()
        expected = 20.*.02 - .02 - .03*.03 - .01*.29 - .1*.3
        self.assertAlmostEqual(RewardModel('pf', LEGACY).compute(e)[0], expected)
        with tempfile.TemporaryDirectory() as tmp:
            a = SAC('pf', hidden=16)
            a.reward_profile = LEGACY
            p = Path(tmp) / 'legacy.pt'
            a.save(p, config=asdict(Config()), metadata={})
            with self.assertRaises(ValueError):
                SAC.load(p, 'pf', asdict(Config()), reward_profile=POLICY)
            self.assertEqual(SAC.load(p, 'pf', asdict(Config()), reward_profile=LEGACY).reward_profile, LEGACY)

    @unittest.skipUnless((SOURCE / 'config.py').exists(), 'Original USV source not present')
    def test_actual_source_pf_and_risk_equations(self):
        ns = runpy.run_path(str(SOURCE / 'config.py'))
        ns['np'] = np
        def extract(file, name):
            tree = ast.parse((SOURCE / file).read_text())
            node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE / file), 'exec'), ns)
            return ns[name]
        pf = extract('path_following/environment.py', '_calculate_reward')
        source = pf(SimpleNamespace(previous_distance=10.), 9.8, .4, .3)
        self.assertAlmostEqual(source, RewardModel('pf').compute(event())[0])
        risk = extract('coordinator/integrated_training_environment.py', 'central_risk_oa_conflict_penalty')
        for gap in (.01, .1, .4, 1.):
            e = event(clearance=gap, authorities=np.tile([.9, .1, 0.], (3, 1)))
            original = risk(obstacle_distance=1.+gap/.1, path_yaw=1., avoidance_yaw=-1., pf_yaw_authority=.9)
            _, actual = RewardModel('coordinator', enable_risk_oa=True).compute(e)
            self.assertAlmostEqual(actual['risk_oa_penalty'], original)
        tree = ast.parse((SOURCE / 'obstacle_avoidance/environment.py').read_text())
        step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'step')
        statements = []
        active = False
        for node in step.body:
            if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
                continue
            name = node.targets[0].id
            active = active or name == 'goal_progress'
            if active:
                statements.append(node)
            if name == 'reward':
                break
        ns.update(previous_goal_distance=10., goal_distance=9.8, distance=3.,
                  action_array=np.array([.2, .4]), info={'goal_bearing': .4, 'obstacle_bearing': 0.})
        exec(compile(ast.Module(body=statements, type_ignores=[]), 'actual_usv_oa_reward', 'exec'), ns)
        actual, _ = RewardModel('oa').compute(event(action=np.array([.2, 0., .4])))
        self.assertAlmostEqual(actual, ns['reward'])


if __name__ == '__main__':
    unittest.main()
