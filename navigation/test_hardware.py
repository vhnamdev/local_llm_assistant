import math
import unittest

import numpy as np

from .hardware_io import MotorLease,feedback


def sample():
    return {'stamp':10.,'odom':{'frame':'odom','child':'base_footprint','xy':[1.,2.],'q':[0,0,0,1.],
                              'velocity':[.01,0.,0.]},
            'scan':{'angle_min':0.,'increment':2*math.pi/360,'minimum':.05,'maximum':12.,'ranges':[2.]*360},
            'laser_to_base':{'translation':[.1,0.,.16],'q':[0.,0.,0.,1.]}}


class HardwareTests(unittest.TestCase):
    def test_motor_lease_expires_to_zero_and_rejects_bad_values(self):
        lease=MotorLease();lease.accept([.06,0.,.1],10.)
        out=lease.tick(10.1,.1);self.assertLessEqual(np.linalg.norm(out[:2]),.012+1e-9)
        np.testing.assert_array_equal(lease.tick(10.251,.02),[0.,0.,0.])
        for values in ([float('nan'),0,0],[.06,.06,0],[0,0,.26],[1,0]):
            with self.assertRaises(ValueError):lease.accept(values,11.)

    def test_lidar_transform_and_real_odometry_frames(self):
        state,circles,stamp=feedback(sample(),10.1)
        np.testing.assert_allclose(state,[1,2,0,.01,0,0]);self.assertEqual(len(circles),72)
        self.assertTrue(np.isfinite(circles).all());self.assertEqual(stamp,10.)
        self.assertGreater(circles[0,0],3.)

    def test_stale_partial_and_invalid_geometry_are_rejected(self):
        with self.assertRaises(ValueError):feedback(sample(),10.251)
        data=sample();data['odom']['child']='unknown'
        with self.assertRaises(ValueError):feedback(data,10.1)
        data=sample();data['scan']['ranges']=[None]*360
        with self.assertRaises(ValueError):feedback(data,10.1)
        data=sample();data['scan']['ranges']=[2.]*100
        with self.assertRaises(ValueError):feedback(data,10.1)

    def test_unknown_beams_are_not_fabricated_clear(self):
        data=sample();data['scan']['ranges']=['clear']*360;data['scan']['ranges'][0]=None
        _,circles,_=feedback(data,10.1)
        self.assertEqual(len(circles),1);self.assertLess(np.linalg.norm(circles[0,:2]-[1.,2.]),.6)
        # Rear-facing LiDAR: laser-frame forward motion is base backward; unknown ray 0 lies behind the base.
        state,flipped,_=feedback(data,10.1,mount_yaw=np.pi)
        np.testing.assert_allclose(state,[-1.,-2.,0.,-.01,0.,0.],atol=1e-12)
        self.assertLess(flipped[0,0],state[0]-.2)
        _,farther,_=feedback(data,10.1,unknown_m=1.5)
        self.assertEqual(len(farther),1);self.assertGreater(np.linalg.norm(farther[0,:2]-[1.,2.]),1.)


if __name__=='__main__':unittest.main()
