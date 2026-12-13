import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from data.generators.generate_nimo_v2 import SCHEMA,ARM_SKILLS
from inference.navigation import LanguageNavigation
from inference.rust_skills import RustSkills,ROOT
from inference.test_navigation import Planner
from navigation.test_tasks import tasks


MOVE={'skill':'move','args':{'direction':'backward','distance_cm':50}}


class RustSkillsTests(unittest.TestCase):
    def test_waypoint_json_roundtrip_accepts_roundoff_but_rejects_changed_goal(self):
        from unittest.mock import patch
        bridge=RustSkills();goal=[.10000000000000009,-.29999999999999993]
        np.testing.assert_allclose(bridge.navigate_to(goal)['goal'],goal,rtol=0,atol=1e-12)
        with patch.object(bridge,'_request',return_value={'kind':'navigate_to','goal':[goal[0]+1e-7,goal[1]]}):
            with self.assertRaises(ValueError):bridge.navigate_to(goal)

    def test_operator_waypoint_uses_rust_without_calling_language(self):
        planner=Planner(None);runtime=LanguageNavigation(planner,tasks())
        now=time.monotonic()
        result=runtime.submit_waypoint([.5,.5],np.zeros(6),[],stamp=now,now=now)
        self.assertTrue(result['accepted']);self.assertEqual(planner.calls,0)
        self.assertEqual(result['route'],'operator_waypoint')
        self.assertEqual(result['execution']['command'],{'kind':'navigate_to','goal':[.5,.5]})
        np.testing.assert_array_equal(runtime.tasks.goal,[.5,.5,0])
        runtime.emergency_stop()
        self.assertEqual(runtime.submit_waypoint([1,0],np.zeros(6),[],stamp=now,now=now)['status'],'estop_latched')
        self.assertIsNone(runtime.tasks.goal)

    def test_operator_waypoint_rejects_bad_target_or_stale_feedback(self):
        runtime=LanguageNavigation(Planner(None),tasks());now=time.monotonic()
        for goal,stamp,clock in (([6,0],now,now),([.5,0],now-1,now),([.5,0],now,'bad')):
            result=runtime.submit_waypoint(goal,np.zeros(6),[],stamp=stamp,now=clock)
            self.assertFalse(result['accepted']);self.assertIsNone(runtime.tasks.goal)

    def test_current_language_schema_matches_rust_registry(self):
        registry=json.loads((ROOT/'skills/action_schema.json').read_text())
        self.assertEqual(registry['schema'],json.loads(json.dumps(SCHEMA)))
        self.assertEqual(registry['arm_skills'],sorted(ARM_SKILLS))

    def test_actual_executable_dispatches_to_metric_tools(self):
        bridge=RustSkills()
        self.assertEqual(bridge.dispatch(MOVE,False),{'kind':'move','distance_m':-.5})
        turn=bridge.dispatch({'skill':'turn','args':{'direction':'right','angle_deg':180}},False)
        self.assertAlmostEqual(turn['angle_rad'],-np.pi)
        for invalid in ({'skill':'stop','args':{'extra':1}},
                        {'skill':'move','args':{'direction':'forward','distance_cm':True}},
                        {'skill':'move','args':{'direction':'forward','distance_cm':50.0}},
                        {'skill':'pick_object','args':{'object':'cup','color':'blue'}}):
            with self.assertRaises(ValueError):bridge.dispatch(invalid,False)

    def test_runtime_really_uses_rust_and_has_no_missing_binary_fallback(self):
        runtime=LanguageNavigation(Planner(MOVE),tasks())
        result=runtime.submit('backward',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True)
        self.assertEqual(result['execution']['backend'],'rust_skills')
        np.testing.assert_array_equal(runtime.tasks.goal,[-.5,0,0])
        with tempfile.TemporaryDirectory() as directory:
            runtime.skills=RustSkills(Path(directory)/'missing')
            result=runtime.submit('new move',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True)
            self.assertEqual(result['status'],'rejected');self.assertIsNone(runtime.tasks.goal)
            self.assertIn('Rust Skills unavailable',result['error'])
            result=runtime.submit('STOP!',None,None,stamp=float('nan'))
            self.assertEqual(result['status'],'estop')
            self.assertEqual(result['execution']['backend'],'independent_stop')

    def test_broken_output_and_process_timeout_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            binary=Path(directory)/'broken'
            for body in ('printf invalid', 'sleep 0.3'):
                binary.write_text('#!/bin/sh\n'+body+'\n');binary.chmod(0o700)
                with self.assertRaises(ValueError):RustSkills(binary).dispatch(MOVE,False)

    def test_stop_during_rust_dispatch_cannot_resurrect_motion(self):
        entered=threading.Event();release=threading.Event();answers=[]
        class SlowSkills:
            def dispatch(self,action,arm):
                entered.set();release.wait(2)
                return {'kind':'move','distance_m':-.5}
        runtime=LanguageNavigation(Planner(MOVE),tasks(),skills=SlowSkills())
        thread=threading.Thread(target=lambda:answers.append(runtime.submit('move',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True)))
        thread.start();self.assertTrue(entered.wait(1))
        runtime.emergency_stop();release.set();thread.join(2)
        self.assertFalse(thread.is_alive());self.assertEqual(answers[0]['status'],'superseded')
        self.assertIsNone(runtime.tasks.goal);self.assertTrue(runtime.tasks.navigation.estop)

    def test_expiry_budget_includes_rust_skill_time(self):
        class SlowSkills:
            def dispatch(self,action,arm):
                time.sleep(.02)
                return {'kind':'move','distance_m':-.5}
        runtime=LanguageNavigation(Planner(MOVE),tasks(),skills=SlowSkills())
        now=time.monotonic()
        result=runtime.submit('move',np.zeros(6),[],stamp=now-.24,now=now,perception_valid=True)
        self.assertEqual(result['status'],'rejected');self.assertIsNone(runtime.tasks.goal)


if __name__=='__main__':unittest.main()
