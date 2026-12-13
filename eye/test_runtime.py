import json
from pathlib import Path
import time
import threading
import unittest

import cv2
import numpy as np

from . import Eye,Schedule
from .detector import YoloDetector


class FakeDetector:
    names={0:'person'}
    def detect(self,frame,size):return np.array([[30,30,70,70,.9,0.]])


class RuntimeTests(unittest.TestCase):
    def test_measurements_drain_without_a_new_camera_or_display_frame(self):
        frame=np.zeros((160,200,3),np.uint8)
        with Eye(detector=FakeDetector()) as eye:
            eye.submit(frame,10.)
            with eye.worker.condition:
                self.assertTrue(eye.worker.condition.wait_for(lambda:eye.worker.results,timeout=1))
            actual=eye.measurements(10.1)[0]
            self.assertEqual(actual['stamp'],10.);self.assertAlmostEqual(actual['age_s'],.1)
            np.testing.assert_array_equal(actual['boxes'],FakeDetector().detect(frame,640))
            self.assertFalse(actual['estimated']);self.assertEqual(eye.measurements(10.2),[])
            self.assertIsNone(eye.display.stamp)

    def test_fixed_size_candidate_cannot_claim_high_resolution_passes(self):
        detector=FakeDetector();detector.fixed_size=320
        with self.assertRaisesRegex(ValueError,'two actual inference resolutions'):
            Eye(detector=detector)

    def test_real_measurements_are_separate_from_held_display_tracks(self):
        frame=np.random.default_rng(7).integers(0,256,(160,200,3),dtype=np.uint8)
        with Eye(detector=FakeDetector()) as eye:
            eye.submit(frame,0.)
            for _ in range(100):
                if eye.worker.calls:break
                time.sleep(.002)
            view=eye.view(frame,.1)
            self.assertEqual(len(view['observations']),1)
            actual=view['observations'][0]
            self.assertFalse(actual['estimated']);self.assertEqual(actual['stamp'],0.)
            self.assertEqual(actual['image_shape'],[160,200]);self.assertAlmostEqual(actual['age_s'],.1)
            self.assertTrue(view['display_tracks'][0]['estimated'])
            self.assertEqual(eye.view(frame,.2)['observations'],[])
            with self.assertRaises(ValueError):eye.warmup(frame)

    def test_closed_eye_cannot_accept_more_images(self):
        eye=Eye(detector=FakeDetector());eye.close()
        with self.assertRaises(ValueError):eye.submit(np.zeros((16,16,3),np.uint8),0.)

    def test_high_permission_keeps_low_measurements_and_original_stamps(self):
        allowed=threading.Event();frame=np.random.default_rng(8).integers(0,256,(160,200,3),dtype=np.uint8)
        with Eye(detector=FakeDetector(),high_allowed=allowed.is_set) as eye:
            for count,(stamp,kind,size) in enumerate(((0.,'low',640),(1.2,'low',640),(1.3,'high',960)),1):
                if kind=='high':allowed.set()
                eye.submit(frame,stamp)
                for _ in range(100):
                    if eye.worker.calls>=count:break
                    time.sleep(.002)
                self.assertGreaterEqual(eye.worker.calls,count)
                actual=eye.view(frame,stamp+.01)['observations'][0]
                self.assertEqual((actual['stamp'],actual['kind'],actual['size']),(stamp,kind,size))
        with self.assertRaises(ValueError):Eye(detector=FakeDetector(),high_allowed=False)


class RealDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(4)
        cls.detector=YoloDetector();cls.frame=cv2.imread(str(Path(__file__).parent/'examples/street.jpg'))

    def test_real_weights_one_forward_and_valid_source_pixel_boxes(self):
        h,w=self.frame.shape[:2]
        for size in (640,960):
            before=self.detector.network_calls;boxes=self.detector.detect(self.frame,size)
            self.assertEqual(self.detector.network_calls,before+1)
            self.assertGreater(len(boxes),0);self.assertEqual(boxes.shape[1],6)
            self.assertTrue(np.isfinite(boxes).all())
            self.assertTrue((boxes[:,4]>=.25).all());self.assertTrue((boxes[:,4]<=1).all())
            self.assertLess(np.max(boxes[:,[0,2]]),w*1.1);self.assertLess(np.max(boxes[:,[1,3]]),h*1.1)

    def test_invalid_frame_and_size_do_not_run_model(self):
        before=self.detector.network_calls
        for image,size in ((np.zeros((8,8)),640),(self.frame,0),(self.frame,True)):
            with self.assertRaises(ValueError):self.detector.detect(image,size)
        self.assertEqual(self.detector.network_calls,before)

    def test_local_weights_match_import_provenance(self):
        import hashlib
        root=Path(__file__).parent
        manifest=json.loads((root/'provenance.json').read_text())
        self.assertEqual(hashlib.sha256((root/'models/yolo26n.pt').read_bytes()).hexdigest(),manifest['model_sha256'])


if __name__=='__main__':unittest.main()
