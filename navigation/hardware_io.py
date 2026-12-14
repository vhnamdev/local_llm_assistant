"""Bounded local transport, motor lease and conservative LiDAR geometry for MentorPi."""
import json
import math
import socket
import time
import threading

import numpy as np

BRIDGE='/home/pi/docker/tmp/nimo_motor_bridge.sock'
SERVICE='/home/pi/nimo/motion.sock'


def validate_motor_peers(publishers,subscribers):
    if set(publishers)!={'nimo_motor_driver','nimo_motor_bridge'}:
        raise ValueError(f'Other or missing motor publishers: {sorted(publishers)}')
    if 'ros_robot_controller' not in subscribers:
        raise ValueError('Motor board driver missing: ros_robot_controller must receive motor commands')


class JsonClient:
    def __init__(self,path,timeout=2.):
        self.socket=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.socket.settimeout(timeout)
        try:self.socket.connect(str(path))
        except Exception:self.socket.close();raise
        self.reader=self.socket.makefile('rb')
        self.lock=threading.Lock()

    def request(self,request):
        with self.lock:
            self.socket.sendall(json.dumps(request,allow_nan=False).encode()+b'\n')
            raw=self.reader.readline(200001)
            if not raw or len(raw)>200000:raise ValueError('Hardware connection closed or oversized reply')
            reply=json.loads(raw)
            if reply.get('ok') is not True:raise ValueError(reply.get('error','Hardware request rejected'))
            return reply

    def close(self):self.reader.close();self.socket.close()


class MotorLease:
    """Motor values/rates and a wall-clock command lease; no obstacle decisions."""
    def __init__(self):
        self.target=np.zeros(3);self.output=np.zeros(3);self.received=-math.inf
        self.limit=.06;self.yaw_limit=.25;self.timeout=.25

    def accept(self,command,now):
        values=np.asarray(command,dtype=float)
        if values.shape!=(3,) or not np.isfinite(values).all() or not math.isfinite(now):raise ValueError('Invalid body velocity')
        speed=np.linalg.norm(values[:2])
        if speed>self.limit+1e-8 or abs(values[2])>self.yaw_limit+1e-8:raise ValueError('Motor velocity outside hardware limits')
        self.target=values.copy();self.received=now

    def tick(self,now,dt):
        if not math.isfinite(now) or not 0<dt<=.1 or not 0<=now-self.received<=self.timeout:
            self.output[:]=0.;return self.output.copy()
        delta=self.target[:2]-self.output[:2];length=np.linalg.norm(delta)
        self.output[:2]+=delta*min(1.,.12*dt/max(length,1e-12))
        self.output[2]+=np.clip(self.target[2]-self.output[2],-.5*dt,.5*dt)
        return self.output.copy()


def yaw(quaternion):
    q=np.asarray(quaternion,dtype=float)
    if q.shape!=(4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1)>.01:raise ValueError('Invalid orientation')
    x,y,z,w=q
    if abs(x)>.05 or abs(y)>.05:raise ValueError('Non-planar robot/laser orientation')
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))


def feedback(reply,now=None,unknown_m=.4,mount_yaw=0.):
    now=time.monotonic() if now is None else now
    stamp=float(reply['stamp'])
    if not 0<=now-stamp<=.25:raise ValueError('Stale hardware feedback')
    odom=reply['odom'];scan=reply['scan'];tf=reply['laser_to_base']
    if odom['frame']!='odom' or odom['child']!='base_footprint':raise ValueError('Unexpected odometry frames')
    state=np.array([*odom['xy'],yaw(odom['q']),*odom['velocity']],dtype=float)
    if state.shape!=(6,) or not np.isfinite(state).all():raise ValueError('Invalid measured pose/velocity')
    if mount_yaw:
        # Measured LiDAR mount yaw missing from the vendor TF: RF2O tracks the laser frame, so the
        # base displacement is the laser displacement rotated back; heading change is unchanged.
        back=np.array([[math.cos(mount_yaw),math.sin(mount_yaw)],[-math.sin(mount_yaw),math.cos(mount_yaw)]])
        state[:2]=back@state[:2];state[3:5]=back@state[3:5]
    ranges=scan['ranges'];step=float(scan['increment']);start=float(scan['angle_min'])
    if len(ranges)<180 or not .005<abs(step)<.05 or abs(step)*(len(ranges)-1)<6.:
        raise ValueError('Need a full planar LiDAR scan')
    if not np.isfinite([step,start,*tf['translation']]).all():raise ValueError('Invalid laser geometry')
    laser_yaw=yaw(tf['q'])+mount_yaw;translation=np.asarray(tf['translation'][:2])
    if np.linalg.norm(translation)>.3:raise ValueError('Unexpected laser offset')
    valid=sum(v=='clear' or isinstance(v,(int,float)) and math.isfinite(v) and scan['minimum']<=v<=scan['maximum'] for v in ranges)
    if valid/len(ranges)<.8:raise ValueError('Too many unknown laser returns')
    # shortcut: static circular sector proxies, validate tracked obstacle motion before dynamic-scene deployment.
    circles=[];rotation=np.array([[math.cos(state[2]),-math.sin(state[2])],[math.sin(state[2]),math.cos(state[2])]])
    for indices in np.array_split(np.arange(len(ranges)),72):
        values=[]
        for index in indices:
            value=ranges[int(index)]
            if value=='clear':values.append(5.)
            elif isinstance(value,(int,float)) and math.isfinite(value) and scan['minimum']<=value<=scan['maximum']:values.append(min(5.,value))
            else:values.append(unknown_m)  # Unknown rays stay obstacles at unknown_m (owner-set for hardware trials), never invented clear space.
        distance=min(values)
        if distance>=5.:continue
        angle=start+float(indices.mean())*step+laser_yaw
        point=translation+distance*np.array([math.cos(angle),math.sin(angle)])
        world=state[:2]+rotation@point
        radius=.03+distance*math.sin(abs(step)*(len(indices)+1))
        circles.append([*world,radius,0.,0.])
    return state,np.asarray(circles,dtype=float).reshape(-1,5),stamp
