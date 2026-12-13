"""ROS-container motor-only adapter using vendor Mecanum kinematics and a command lease."""
import json
import os
from pathlib import Path
import signal
import time

from .hardware_io import MotorLease


def main():
    if os.environ.get('MACHINE_TYPE')!='MentorPi_Mecanum':raise ValueError('Verified Mecanum platform required')
    import rclpy
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Float64,Bool
    from controller.mecanum import MecanumChassis
    from ros_robot_controller_msgs.msg import MotorsState
    rclpy.init();node=rclpy.create_node('nimo_motor_driver')
    lease=MotorLease();chassis=MecanumChassis(wheelbase=.1368,track_width=.1446,wheel_diameter=.065)
    publisher=node.create_publisher(MotorsState,'/ros_robot_controller/set_motor',1)
    heartbeat=node.create_publisher(Float64,'/nimo/driver_alive',1)
    armed=False
    def receive(message):
        if not armed:return
        try:lease.accept([message.linear.x,message.linear.y,message.angular.z],time.monotonic())
        except ValueError:lease.received=-float('inf')
    node.create_subscription(Twist,'/nimo/hardware_cmd_vel',receive,1)
    def estop(message):
        nonlocal armed
        armed=not message.data;lease.received=-float('inf');lease.output[:]=0.;lease.target[:]=0.
        publisher.publish(chassis.set_velocity(0.,0.,0.))
    node.create_subscription(Bool,'/nimo/estop',estop,1)
    last=time.monotonic()
    def tick():
        nonlocal last
        now=time.monotonic();command=lease.tick(now,min(.1,max(.001,now-last)));last=now
        motors=chassis.set_velocity(*command)
        if any(abs(m.rps)>.7 for m in motors.data):motors=chassis.set_velocity(0.,0.,0.)
        publisher.publish(motors);heartbeat.publish(Float64(data=now))
    node.create_timer(.02,tick)
    Path('/home/ubuntu/shared/nimo_motor_driver.pid').write_text(str(os.getpid()))
    running=True
    def stop(*args):
        nonlocal running
        running=False
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    print(json.dumps({'ready':True,'pid':os.getpid(),'max_speed':lease.limit,'watchdog_s':lease.timeout}),flush=True)
    try:
        while running and rclpy.ok():rclpy.spin_once(node,timeout_sec=.02)
    finally:
        for _ in range(5):publisher.publish(chassis.set_velocity(0.,0.,0.));time.sleep(.02)
        Path('/home/ubuntu/shared/nimo_motor_driver.pid').unlink(missing_ok=True)
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
