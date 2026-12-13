import threading
import time
import unittest

import numpy as np

from inference.navigation import LanguageNavigation,direct_stop,validated_action
from navigation.test_tasks import tasks


class Planner:
    def __init__(self,action):self.action=action;self.calls=0
    def predict(self,text,arm):self.calls+=1;return self.action


class LanguageNavigationTests(unittest.TestCase):
    def test_audio_shutdown_does_not_hold_the_motor_control_lock(self):
        entered=threading.Event();release=threading.Event()
        class SlowMouth:
            def stop(self):entered.set();release.wait(.5)
        runtime=LanguageNavigation(Planner(None),tasks(),mouth=SlowMouth())
        thread=threading.Thread(target=runtime.emergency_stop);thread.start()
        self.assertTrue(entered.wait(1))
        try:
            start=time.monotonic()
            command,info=runtime.command(np.zeros(6),[],stamp=start,now=start,perception_valid=True)
            self.assertLess(time.monotonic()-start,.1)
            np.testing.assert_array_equal(command,[0,0,0]);self.assertEqual(info['status'],'estop')
        finally:release.set();thread.join(1)

    def test_rust_emotion_plays_wav_and_stop_interrupts_output(self):
        from mouth.player import WavMouth
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            player=Path(directory)/'player';player.write_text('#!/bin/sh\nexec sleep 5\n');player.chmod(0o700)
            mouth=WavMouth(player=player)
            runtime=LanguageNavigation(Planner({'skill':'express','args':{'emotion':'gentle'}}),tasks(),mouth=mouth)
            try:
                result=runtime.submit('gentle',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True)
                self.assertTrue(result['accepted']);self.assertEqual(result['status'],'audio_started')
                self.assertEqual(result['execution']['command'],{'kind':'sound','file':'gentle.wav'})
                self.assertIsNone(runtime.tasks.goal)
                process=mouth.process
                runtime.submit('Stop!',None,None,stamp=float('nan'))
                self.assertIsNotNone(process.poll());self.assertTrue(runtime.tasks.navigation.estop)
            finally:mouth.stop()

    def test_audio_disabled_does_not_claim_expression_success(self):
        runtime=LanguageNavigation(Planner({'skill':'express','args':{'emotion':'happy'}}),tasks())
        result=runtime.submit('happy',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True)
        self.assertFalse(result['accepted']);self.assertEqual(result['status'],'skill_not_connected')

    def test_simulation_timeout_cancels_and_finishes_braking(self):
        from inference.run_navigation import simulate
        planner=Planner({'skill':'move','args':{'direction':'forward','distance_cm':100}})
        runtime=LanguageNavigation(planner,tasks())
        result=simulate(runtime,'move',max_steps=1)
        self.assertEqual(result['terminal_reason'],'simulation_timeout')
        self.assertFalse(result['task_success'])
        self.assertIsNone(runtime.tasks.goal)
        self.assertLess(np.linalg.norm(result['final_state'][3:5]),.015)

    def test_action_schema_types_and_arm_validation(self):
        for action in ({'skill':'move','args':{'direction':'forward','distance_cm':True}},
                       {'skill':'move','args':{'direction':'forward','distance_cm':50},'extra':1},
                       {'skill':'pick_object','args':{'object':'ball','color':'red'}},None):
            with self.assertRaises((ValueError,TypeError)):
                validated_action(action,'test command',False)

    def test_move_handoff_unit_conversion_and_unsupported_skill(self):
        planner=Planner({'skill':'move','args':{'direction':'backward','distance_cm':50}})
        runtime=LanguageNavigation(planner,tasks());stamp=time.monotonic()
        result=runtime.submit('test command',np.zeros(6),[],stamp=stamp,perception_valid=True)
        self.assertTrue(result['accepted'])
        np.testing.assert_array_equal(runtime.tasks.goal,[-.5,0,0])
        planner.action={'skill':'find_object','args':{'object':'ball','color':'red'}}
        result=runtime.submit('find it',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True)
        self.assertEqual(result['status'],'skill_not_connected')
        self.assertIsNone(runtime.tasks.goal)

    def test_stop_fast_path_is_exact_and_bypasses_language_or_perception(self):
        planner=Planner(None);runtime=LanguageNavigation(planner,tasks())
        result=runtime.submit('STOP!',None,None,stamp=float('nan'))
        self.assertEqual(result['status'],'estop');self.assertEqual(planner.calls,0)
        self.assertFalse(direct_stop('do not stop'));self.assertFalse(direct_stop('the robot stopped'))
        result=runtime.submit('move',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True)
        self.assertEqual(result['status'],'estop_latched')
        self.assertEqual(planner.calls,0)

    def test_stop_during_language_inference_cannot_resurrect_motion(self):
        started=threading.Event();finish=threading.Event()
        class SlowPlanner:
            def predict(self,text,arm):
                started.set();finish.wait(2.)
                return {'skill':'move','args':{'direction':'forward','distance_cm':50}}
        runtime=LanguageNavigation(SlowPlanner(),tasks());answers=[]
        thread=threading.Thread(target=lambda:answers.append(runtime.submit('move',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True)))
        thread.start();self.assertTrue(started.wait(1.))
        runtime.emergency_stop();finish.set();thread.join(2.)
        self.assertFalse(thread.is_alive())
        self.assertEqual(answers[0]['status'],'superseded')
        self.assertIsNone(runtime.tasks.goal);self.assertTrue(runtime.tasks.navigation.estop)

    def test_stale_or_invalid_command_preempts_old_task(self):
        planner=Planner({'skill':'move','args':{'direction':'forward','distance_cm':50}})
        runtime=LanguageNavigation(planner,tasks())
        now=time.monotonic();runtime.submit('move',np.zeros(6),[],stamp=now,now=now,perception_valid=True)
        result=runtime.submit('new move',np.zeros(6),[],stamp=now-1,now=now,perception_valid=True)
        self.assertEqual(result['status'],'rejected');self.assertIsNone(runtime.tasks.goal)
        result=runtime.submit('new move',np.zeros(6),[],stamp=now,now='invalid',perception_valid=True)
        self.assertEqual(result['status'],'rejected');self.assertIsNone(runtime.tasks.goal)

    def test_perception_expires_during_inference(self):
        class SlowPlanner:
            def predict(self,text,arm):
                time.sleep(.02)
                return {'skill':'move','args':{'direction':'forward','distance_cm':50}}
        runtime=LanguageNavigation(SlowPlanner(),tasks());now=time.monotonic()
        result=runtime.submit('move',np.zeros(6),[],stamp=now-.24,now=now,perception_valid=True)
        self.assertEqual(result['status'],'rejected')
        self.assertIsNone(runtime.tasks.goal)

    def test_failed_older_inference_does_not_cancel_newer_task(self):
        started=threading.Event();finish=threading.Event()
        class OverlappingPlanner:
            calls=0
            def predict(self,text,arm):
                self.calls+=1
                if self.calls==1:
                    started.set();finish.wait(2.)
                    raise ValueError('old inference failed')
                return {'skill':'move','args':{'direction':'forward','distance_cm':50}}
        runtime=LanguageNavigation(OverlappingPlanner(),tasks())
        old=threading.Thread(target=lambda:runtime.submit('old',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True))
        old.start();self.assertTrue(started.wait(1.))
        result=runtime.submit('new',np.zeros(6),[],stamp=time.monotonic(),perception_valid=True)
        self.assertTrue(result['accepted'])
        finish.set();old.join(2.)
        self.assertIsNotNone(runtime.tasks.goal)
        self.assertEqual(runtime.tasks.status,'running')


if __name__=='__main__':unittest.main()
