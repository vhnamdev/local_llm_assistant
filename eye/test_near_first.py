import threading
import time
import unittest
import cv2
import numpy as np
from eye.near_first import Schedule,ResolutionScheduler,LatestFrameWorker,DisplayTracks


class NearFirstTests(unittest.TestCase):
    def test_completed_high_pass_is_not_overwritten_by_following_low_pass(self):
        worker=LatestFrameWorker(lambda frame,size:np.empty((0,6)),Schedule(640,960,1))
        try:
            for count,stamp in enumerate((0.,1.,1.1),1):
                worker.submit(np.zeros((8,8,3),np.uint8),stamp)
                for _ in range(100):
                    if worker.calls>=count:break
                    time.sleep(.002)
            results=worker.take()
            self.assertEqual([r['kind'] for r in results],['high','low'])
            self.assertEqual([r['stamp'] for r in results],[1.,1.1])
        finally:worker.close()

    def test_one_resolution_per_tick_and_sparse_high_refresh(self):
        scheduler=ResolutionScheduler(Schedule(480,960,1))
        choices=[scheduler.choose(i/10) for i in range(21)]
        self.assertEqual([i for i,(_,kind) in enumerate(choices) if kind=='high'],[10,20])
        self.assertEqual(sum(kind=='low' for _,kind in choices),19)
        with self.assertRaises(ValueError):scheduler.choose(0)

    def test_high_pass_is_deferred_until_allowed_without_losing_due_refresh(self):
        scheduler=ResolutionScheduler(Schedule(640,960,1))
        self.assertEqual(scheduler.choose(10.),(640,'low'))
        self.assertEqual(scheduler.choose(11.,allow_high=False),(640,'low'))
        self.assertEqual(scheduler.choose(12.,allow_high=False),(640,'low'))
        self.assertEqual(scheduler.choose(12.1),(960,'high'))
        self.assertEqual(scheduler.choose(12.2),(640,'low'))
        with self.assertRaises(ValueError):scheduler.choose(12.3,allow_high=1)

    def test_worker_keeps_latest_without_backlog(self):
        entered=threading.Event();release=threading.Event();seen=[]
        def infer(frame,size):
            seen.append(int(frame[0,0,0]));entered.set();release.wait(1)
            return np.empty((0,6))
        worker=LatestFrameWorker(infer)
        try:
            worker.submit(np.zeros((8,8,3),np.uint8),0);self.assertTrue(entered.wait(1))
            for i in range(1,6):worker.submit(np.full((8,8,3),i,np.uint8),i*.1)
            release.set()
            for _ in range(100):
                if worker.calls>=2:break
                time.sleep(.005)
            self.assertEqual(seen,[0,5]);self.assertEqual(worker.dropped,4)
        finally:release.set();worker.close()

    def test_held_small_boxes_expire_by_observation_age(self):
        frame=np.random.default_rng(0).integers(0,256,(200,300,3),dtype=np.uint8)
        tracker=DisplayTracks(small_area=.02)
        tracker.observe([[20,20,40,40,.9,0]],frame,0,high=True)
        tracker.observe([],frame,.3)
        self.assertEqual(len(tracker.visible(.3)),1)
        self.assertEqual(tracker.visible(.3)[0]['observed_at'],0)
        self.assertEqual(tracker.visible(1.21),[])

    def test_flow_translation_and_late_result_keep_original_timestamp(self):
        frame=np.random.default_rng(4).integers(0,256,(180,240,3),dtype=np.uint8)
        shifted=cv2.warpAffine(frame,np.float32([[1,0,5],[0,1,3]]),(240,180))
        tracker=DisplayTracks()
        tracker.observe([[50,50,100,100,.9,0]],frame,0,display_frame=shifted,display_stamp=.1)
        box=tracker.visible(.1)[0]
        np.testing.assert_allclose(box['box'],[55,53,105,103],atol=.4)
        self.assertTrue(box['estimated']);self.assertEqual(box['observed_at'],0)

    def test_tracking_drops_when_flow_fails_and_large_boxes_expire_fast(self):
        frame=np.zeros((100,100,3),np.uint8);tracker=DisplayTracks()
        tracker.observe([[10,10,80,80,.9,0]],frame,0)
        self.assertEqual(tracker.advance(frame,.1),[])
        self.assertEqual(tracker.visible(.3),[])

    def test_late_empty_low_result_preserves_high_track_until_its_own_expiry(self):
        frame=np.random.default_rng(6).integers(0,256,(200,300,3),dtype=np.uint8)
        tracker=DisplayTracks(small_area=.02)
        tracker.observe([[70,70,90,90,.9,0]],frame,0,high=True,display_frame=frame,display_stamp=.1)
        identifier=tracker.visible(.1)[0]['id']
        tracker.advance(frame,.2)
        tracker.observe([],frame,.15,display_frame=frame,display_stamp=.3)
        held=tracker.visible(.3)[0]
        self.assertEqual(held['id'],identifier);self.assertEqual(held['observed_at'],0)
        self.assertTrue(held['estimated']);self.assertEqual(tracker.visible(1.21),[])


if __name__=='__main__':unittest.main()
