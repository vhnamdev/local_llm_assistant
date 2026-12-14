"""ROS-container sensor bridge and independent motor-driver watchdog. Read-only by default."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import threading
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-motors',action='store_true');args=parser.parse_args()
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Bool,Float64
    from ros_robot_controller_msgs.msg import MotorsState,MotorState
    from tf2_ros import Buffer,TransformListener
    rclpy.init();node=rclpy.create_node('nimo_motor_bridge')
    lock=threading.RLock();messages={};heartbeat=-math.inf;active=False;lease=-math.inf
    tf=Buffer();listener=TransformListener(tf,node)
    def remember(key,msg):
        with lock:messages[key]=msg
    node.create_subscription(Odometry,'/odom_rf2o',lambda m:remember('odom',m),qos_profile_sensor_data)
    node.create_subscription(LaserScan,'/scan_raw',lambda m:remember('scan',m),qos_profile_sensor_data)
    def alive(message):
        nonlocal heartbeat
        with lock:heartbeat=time.monotonic()
    node.create_subscription(Float64,'/nimo/driver_alive',alive,1)
    if args.enable_motors:
        velocity=node.create_publisher(Twist,'/nimo/hardware_cmd_vel',1)
        stop_pub=node.create_publisher(Bool,'/nimo/estop',1)
        fallback=node.create_publisher(MotorsState,'/ros_robot_controller/set_motor',1)
    def stop():
        nonlocal active
        with lock:
            active=False
            if args.enable_motors:
                stop_pub.publish(Bool(data=True));velocity.publish(Twist())
                msg=MotorsState();msg.data=[MotorState(id=i,rps=0.) for i in (1,2,3,4)];fallback.publish(msg)
    def snapshot():
        with lock:
            if 'odom' not in messages or 'scan' not in messages:raise ValueError('LiDAR and independent RF2O odometry required')
            odom=messages['odom'];scan=messages['scan']
        now=node.get_clock().now().nanoseconds/1e9
        dates=[m.header.stamp.sec+m.header.stamp.nanosec/1e9 for m in (odom,scan)]
        age=now-min(dates)
        if not 0<=age<=.25 or max(dates)>now+.02:raise ValueError('Stale/future LiDAR or RF2O sample')
        transform=tf.lookup_transform('base_footprint',scan.header.frame_id,rclpy.time.Time()).transform
        p=odom.pose.pose;v=odom.twist.twist;q=transform.rotation;t=transform.translation
        ranges=[float(v) if math.isfinite(v) else ('clear' if v>0 else None) for v in scan.ranges]
        return {'stamp':time.monotonic()-age,
                'odom':{'frame':odom.header.frame_id,'child':odom.child_frame_id,'xy':[p.position.x,p.position.y],
                        'q':[p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w],
                        'velocity':[v.linear.x,v.linear.y,v.angular.z]},
                'scan':{'frame':scan.header.frame_id,'angle_min':scan.angle_min,'increment':scan.angle_increment,
                        'minimum':scan.range_min,'maximum':scan.range_max,'ranges':ranges},
                'laser_to_base':{'translation':[t.x,t.y,t.z],'q':[q.x,q.y,q.z,q.w]},
                'driver_alive':time.monotonic()-heartbeat<.25,'motors_enabled':args.enable_motors,'active':active}
    def watchdog():
        with lock:
            if active:
                try:
                    snapshot()
                    if time.monotonic()-lease>.25 or time.monotonic()-heartbeat>.25:stop()
                except Exception:stop()
            elif args.enable_motors:stop()
    node.create_timer(.02,watchdog)
    spinning=True
    def spin():
        while spinning and rclpy.ok():rclpy.spin_once(node,timeout_sec=.02)
    thread=threading.Thread(target=spin,daemon=True);thread.start()
    path=Path('/home/ubuntu/shared/nimo_motor_bridge.sock')
    if path.exists():raise ValueError('Existing hardware socket; preserve and check its owner')
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(str(path));path.chmod(0o600);server.listen(1);server.settimeout(1)
    Path('/home/ubuntu/shared/nimo_motor_bridge.pid').write_text(str(os.getpid()))
    running=True
    def shutdown(*unused):
        nonlocal running
        running=False;stop()
    signal.signal(signal.SIGINT,shutdown);signal.signal(signal.SIGTERM,shutdown)
    print(json.dumps({'ready':True,'pid':os.getpid(),'motors_enabled':args.enable_motors}),flush=True)
    try:
        while running:
            try:connection,_=server.accept()
            except socket.timeout:continue
            with connection:
                connection.settimeout(10);reader=connection.makefile('rb')
                try:
                    while running:
                        raw=reader.readline(16001)
                        if not raw:break
                        try:
                            if len(raw)>16000:raise ValueError('Oversized hardware request')
                            request=json.loads(raw);op=request.get('op')
                            with lock:
                                if op=='stop':stop();reply={'stopped':True}
                                elif op=='snapshot':reply=snapshot()
                                elif op=='arm':
                                    reply=snapshot()
                                    if not args.enable_motors or not reply['driver_alive']:raise ValueError('Motor driver not ready')
                                    from .hardware_io import validate_motor_peers
                                    validate_motor_peers(
                                        {p.node_name for p in node.get_publishers_info_by_topic('/ros_robot_controller/set_motor')},
                                        {p.node_name for p in node.get_subscriptions_info_by_topic('/ros_robot_controller/set_motor')})
                                    stop_pub.publish(Bool(data=False));active=True;lease=time.monotonic();reply={'armed':True}
                                elif op=='velocity':
                                    from .hardware_io import MotorLease
                                    stamp=float(request['stamp']);now=time.monotonic()
                                    if not 0<=now-stamp<=.25 or not active:raise ValueError('Expired command or inactive motor lease')
                                    snapshot();check=MotorLease();check.accept(request['command'],now)
                                    msg=Twist();msg.linear.x,msg.linear.y,msg.angular.z=map(float,check.target)
                                    velocity.publish(msg);lease=now;reply={'published':True}
                                else:raise ValueError('Unknown hardware operation')
                            result={'ok':True,**reply}
                        except Exception as error:stop();result={'ok':False,'error':str(error)}
                        connection.sendall(json.dumps(result,allow_nan=False).encode()+b'\n')
                except (OSError,ValueError):stop()
                finally:reader.close();stop()
    finally:
        stop();time.sleep(.1);server.close();path.unlink(missing_ok=True);spinning=False;thread.join(2)
        Path('/home/ubuntu/shared/nimo_motor_bridge.pid').unlink(missing_ok=True)
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
