"""Pi task executor: fresh RF2O/LiDAR -> frozen experts/Coordinator -> MPC -> motor bridge."""
import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import signal
import socketserver
import subprocess
import threading
import time
import numpy as np

from .hardware_io import BRIDGE,SERVICE,JsonClient,feedback

ROOT=Path(__file__).resolve().parents[1]
# vendor processes that write motor commands; stopped during NIMO motor ownership, restored after
VENDOR_MOTOR_WRITERS=('/controller/odom_publisher','/app/hand_gesture')
RETRYABLE_FEEDBACK={'Stale/future LiDAR or RF2O sample','Velocity lease expired','Velocity command sample expired'}
SETUP='source /opt/ros/humble/setup.bash && source /home/ubuntu/third_party_ros2/third_party_ws/install/setup.bash && source /home/ubuntu/ros2_ws/install/setup.bash && export PYTHONPATH=/home/ubuntu/shared/nimo_motion:$PYTHONPATH && export MACHINE_TYPE=MentorPi_Mecanum && '


def container_processes(fragment):
    script="from pathlib import Path\nimport json\nrows=[]\nfor p in Path('/proc').iterdir():\n if not p.name.isdigit():continue\n try:a=p.joinpath('cmdline').read_bytes().decode().split(chr(0))[:-1]\n except (OSError,UnicodeError):continue\n if any("+repr(fragment)+" in arg for arg in a[:2]):rows.append([int(p.name),a])\nprint(json.dumps(rows))"
    result=subprocess.check_output(['docker','exec','-u','ubuntu','MentorPi','python3','-c',script],text=True)
    return [row for row in json.loads(result) if any(fragment in arg for arg in row[1][:2])]


class RosProcesses:
    def __init__(self,enabled,folder):self.enabled=enabled;self.folder=folder;self.jobs=[];self.original=[]

    def launch(self,module,pidfile):
        path=Path('/home/pi/docker/tmp')/pidfile
        if path.exists():raise RuntimeError(f'Existing PID file requires owner check: {path}')
        log=(self.folder/f'{module}.log').open('w')
        job=subprocess.Popen(['docker','exec','-u','ubuntu','MentorPi','bash','-c',SETUP+'exec python3 -u -m navigation.'+module+(' --enable-motors' if module=='ros_motor_bridge' and self.enabled else '')],stdout=log,stderr=subprocess.STDOUT)
        self.jobs.append((job,pidfile,log,module))
        deadline=time.monotonic()+15
        while not path.exists():
            if job.poll() is not None:raise RuntimeError(f'{module} exited; see its log')
            if time.monotonic()>deadline:raise RuntimeError(f'{module} startup timed out')
            time.sleep(.05)

    def start(self):
        if self.enabled and len(container_processes('/ros_robot_controller/ros_robot_controller'))!=1:
            raise RuntimeError('Native motor-board driver is not running; restore ros_robot_controller first')
        shared=Path('/home/pi/docker/tmp/nimo_motion/navigation');shared.mkdir(parents=True,exist_ok=True)
        for name in ('__init__.py','hardware_io.py','mentor_driver.py','ros_motor_bridge.py'):
            (shared/name).write_bytes((ROOT/'navigation'/name).read_bytes())
        if self.enabled:
            if len(container_processes('/controller/odom_publisher'))!=1:raise RuntimeError('Expected exactly one vendor odom/motor controller before takeover')
            for fragment in VENDOR_MOTOR_WRITERS:
                rows=container_processes(fragment)
                if len(rows)>1:raise RuntimeError(f'Several vendor processes match {fragment}')
                if not rows:continue
                self.original.append((fragment,rows[0]))
                # vendor nodes catch SIGINT without exiting; escalate to SIGTERM, never SIGKILL
                for sig in ('INT','TERM'):
                    subprocess.run(['docker','exec','-u','ubuntu','MentorPi','kill','-'+sig,str(rows[0][0])],check=False)
                    deadline=time.monotonic()+3
                    while container_processes(fragment) and time.monotonic()<deadline:time.sleep(.2)
                    if not container_processes(fragment):break
                else:raise RuntimeError(f'Vendor process {fragment} did not release motors')
            self.launch('mentor_driver','nimo_motor_driver.pid')
        self.launch('ros_motor_bridge','nimo_motor_bridge.pid')

    def close(self):
        for job,pidfile,log,module in reversed(self.jobs):
            path=Path('/home/pi/docker/tmp')/pidfile
            if path.exists():
                pid=path.read_text().strip()
                if pid.isdigit():
                    script="from pathlib import Path;import os,signal; p="+pid+"; a=Path('/proc/'+str(p)+'/cmdline').read_bytes().decode().split(chr(0)); assert "+repr('navigation.'+module)+" in a;os.kill(p,signal.SIGINT)"
                    subprocess.run(['docker','exec','-u','ubuntu','MentorPi','python3','-c',script],check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:job.wait(timeout=5)
            except subprocess.TimeoutExpired:job.terminate()
            log.close()
        for fragment,row in self.original:
            if not container_processes(fragment):
                subprocess.run(['docker','exec','-d','-u','ubuntu','MentorPi','bash','-c',SETUP+'exec "$@"','bash',*row[1]],check=True)
                deadline=time.monotonic()+5
                while not container_processes(fragment):
                    if time.monotonic()>=deadline:raise RuntimeError(f'Vendor motor writer did not restart: {fragment}')
                    time.sleep(.1)


def wait_for_feedback(bridge,*,timeout=8.,unknown_m=.4,mount_yaw=0.,odom_yaw=None):
    deadline=time.monotonic()+timeout;stamps=[];last_error='Need three distinct valid sensor samples'
    while time.monotonic()<deadline:
        try:
            raw=bridge.request({'op':'snapshot'});now=time.monotonic()
            _,_,stamp=feedback(raw,now=now,unknown_m=unknown_m,mount_yaw=mount_yaw,odom_yaw=odom_yaw)
            if not stamps or stamp>stamps[-1]+.005:stamps.append(stamp)
            if len(stamps)>=3:return {'source_stamps':stamps,'last_age_s':now-stamp}
        except (OSError,ValueError) as error:
            stamps=[];last_error=str(error)
        time.sleep(.05)
    raise RuntimeError('Sensors not ready: '+last_error)


def deployed_tasks(resources=None):
    """The controller stack that runs on the robot; navigation/explore_sim.py drives the same one."""
    from .tasks import load_motion_bundle
    tasks,_=load_motion_bundle(ROOT/'navigation/runs/control_campaign_v4/candidate_bundle.json',resources=resources)
    tasks.navigation.policy_config=tasks.config
    tasks.config=replace(tasks.config,max_speed=1.,max_yaw_rate=.5,waypoint_radius=.06,
                                  robot_radius=.136,margin=.05,half_extents=(.105,.085))  # measured 17x21 cm body; owner-set 5 cm margin
    tasks.navigation.config=tasks.config
    # Obstacle-aware cost-to-go keeps MPC out of dead ends beyond its 2 s horizon; RL advice weighs ~8x more
    # than the trained bundle's .12 (side-choice bench: dead-end scenes 38/60 -> 54-55/60 complete).
    from .control import ShootingMPC
    mpc={k:v for k,v in tasks.navigation.execution['control'].items() if k!='kind'}
    tasks.navigation.control=ShootingMPC(**{**mpc,'cost_to_go':True,'reference_weight':1.})
    # RL drives: three experts (PF, OA, Coordinator; navigation/train_rl_experts.py). The MPC is the safety layer:
    # it checks each RL command over 2 s and replans around it only when it is unsafe (sim: ~8% of ticks).
    experts=ROOT/'navigation/runs/rl_experts_v2/experts.npz'
    if experts.exists():
        from .control import DistilledMPC,ExpertsPolicy
        tasks.navigation.control=DistilledMPC(tasks.navigation.control,ExpertsPolicy(experts),fallback_to_proposal=True,follow=True)
    # Warm up policies/MPC off-line: the first cold inference otherwise misses the 250ms deadline.
    navigation=tasks.navigation;navigation.set_route([[1.,0.]],[0.,0.])
    for _ in range(5):
        now=time.monotonic();navigation.command(np.zeros(6),np.zeros((0,5)),stamp=now,now=now,perception_valid=True,heading_target=0.)
    navigation.cancel()
    return tasks


MOTOR_LAG=.12  # s from a command to the matching RF2O motion, median of the 18 obstacle runs of 2026-12-25


def ahead(state,stamp,now,sent):
    """The pose once every command already sent has acted: the sample is ~0.2 s old and the motors answer ~0.12 s late.
    `sent` holds (time, body velocity), oldest first; each command acts until the next one."""
    state=state.copy()
    for (began,command),ended in zip(sent,[t for t,_ in sent[1:]]+[now]):
        span=max(0.,ended-max(began,stamp-MOTOR_LAG))
        c,s=math.cos(state[2]),math.sin(state[2])
        state[:3]+=span*np.array([c*command[0]-s*command[1],s*command[0]+c*command[1],command[2]])
    return state


class PasserBy:
    """True while something moves close by, not behind: LiDAR points now stand where scans 0.5-0.9 s ago looked straight through.
    Points that only come into view from behind an object were never seen as free space, so they do not count."""
    bins=225

    def __init__(self):self.scans=[];self.seen=-math.inf

    def polar(self,pose,circles):
        offset=circles[:,:2]-pose[:2]
        return np.floor((np.arctan2(offset[:,1],offset[:,0])+math.pi)/(2*math.pi)*self.bins).astype(int)%self.bins,np.linalg.norm(offset,axis=1)

    def update(self,pose,circles,goal,now):
        old=[s for s in self.scans if .45<=now-s[0]<=.95]
        if goal is not None and len(old)>=2 and len(circles):
            distance=np.linalg.norm(circles[:,:2]-pose[:2],axis=1);way=goal-pose[:2]
            near=circles[(distance<.6)|(distance<1.3)&((circles[:,:2]-pose[:2])@way>0)]
            through=np.ones(len(near),bool)
            for _,(x,y),ranges in old:
                bearing,far=self.polar(np.array([x,y]),near)
                through&=np.min([ranges[(bearing+k)%self.bins] for k in (-2,-1,0,1,2)],axis=0)>far+.2
            if through.sum()>=2:self.seen=now
        bearing,far=self.polar(pose,circles);ranges=np.full(self.bins,np.inf);np.minimum.at(ranges,bearing,far)
        self.scans=[s for s in self.scans if now-s[0]<1.]+[(now,tuple(pose[:2]),ranges)]
        return now-self.seen<.5


class Vehicle:
    def __init__(self,bridge,enabled,log,unknown_m=.4,mount_yaw=0.,odom_yaw=None):
        import torch
        from deployment.resources import ResourceAgent
        self.resources=ResourceAgent()
        torch.set_num_threads(1)
        self.tasks=deployed_tasks(self.resources)
        self.bridge=bridge;self.enabled=enabled;self.log=log;self.unknown_m=unknown_m;self.mount_yaw=mount_yaw;self.odom_yaw=odom_yaw;self.lock=threading.RLock();self.owner=None
        self.last={};self.scan=None;self.origin=np.zeros(2);self.error=None;self.stopping=threading.Event()
        self.sent=np.zeros(3)  # last body-velocity command given to the motor board
        self.history=[]  # (time, command) of the last second
        self.passer_by=PasserBy()
        self.processed=None  # stamp of the last sample the controller used
        self.sensor_interruption=None
        self.active_command=None
        self.stop_reason=None
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()

    def stop(self, *, reason=None):
        with self.lock:
            self.stop_reason=reason
            self.sensor_interruption=(self.owner,self.active_command,self.tasks.goal.copy()) if (
                reason in RETRYABLE_FEEDBACK and self.owner is not None and self.tasks.goal is not None) else None
            self.active_command=None
            self.tasks.emergency_stop();self.owner=None;self.sent=np.zeros(3);self.history=[]
            try:self.bridge.request({'op':'stop'})
            except (OSError,ValueError):pass
            self.resources.set_phase('cancelled')

    def status(self):
        with self.lock:return {'task':self.tasks.snapshot(),'error':self.error,'feedback':self.last,'motor_backend':'mentorpi_ros2' if self.enabled else None,'resources':self.resources.snapshot(),
                               'sensor_interrupted':self.sensor_interruption is not None,'stop_reason':self.stop_reason}

    def sample(self):
        raw=self.bridge.request({'op':'snapshot'});state,circles,stamp=feedback(raw,unknown_m=self.unknown_m,mount_yaw=self.mount_yaw,odom_yaw=self.odom_yaw)
        state[:2]-=self.origin;circles[:,:2]-=self.origin
        return raw,state,circles,stamp

    def set_origin(self,xy):
        """Waypoints must lie within +-5 m of the origin, but RF2O keeps counting across missions; move it while idle."""
        xy=np.asarray(xy,float)
        if xy.shape!=(2,) or not np.isfinite(xy).all():raise ValueError('Expected a finite XY origin')
        with self.lock:
            if self.owner is not None:raise ValueError('Cannot move the origin during a motion')
            self.origin=xy;self.scan=None
            return {'origin':xy.tolist()}

    def latest_scan(self):
        """Pose and body-frame scan from one sample: null = invalid return, "clear" = no return within range."""
        with self.lock:
            if self.scan is None:raise ValueError('No LiDAR sample yet')
            s=self.scan;q=s['tf']['q'];tf_yaw=math.atan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2));low,high=s['limits']
            ranges=[v if v=='clear' or isinstance(v,(int,float)) and low<=v<=high else None for v in s['ranges']]
            return {'state':s['state'],'origin':self.origin.tolist(),'age_s':time.monotonic()-s['stamp'],'angles':[round(float(a)+tf_yaw,4) for a in s['angles']],'ranges':ranges}

    def start(self,command,owner,*,resume_sensor=False):
        with self.lock:
            if self.owner is not None:raise ValueError('Another command owns the active task; stop it first')
            interrupted=self.sensor_interruption
            if resume_sensor and (not interrupted or interrupted[:2]!=(owner,command)
                                  or command.get('kind') not in ('navigate_to','turn')):
                raise ValueError('Sensor interruption cannot be resumed by this request')
            raw,state,circles,stamp=self.sample()
            self.tasks.clear_emergency_stop()
            try:
                if command.get('kind')=='move' and set(command)=={'kind','distance_m'}:self.tasks.move(command['distance_m'],state,circles)
                elif command.get('kind')=='turn' and set(command)=={'kind','angle_rad'}:
                    angle=command['angle_rad']
                    if resume_sensor:
                        goal=interrupted[2]
                        if np.linalg.norm(goal[:2]-state[:2])>.03:
                            raise ValueError('Robot moved away from the interrupted turn position')
                        angle=math.remainder(goal[2]-state[2],2*math.pi)
                        if abs(angle)<=self.tasks.yaw_tolerance:
                            self.tasks.status=self.tasks.phase='complete'
                            self.sensor_interruption=None;self.stop_reason=None
                            return self.status()
                    self.tasks.turn(angle,state,circles)
                elif command.get('kind')=='navigate_to' and set(command) in ({'kind','goal'},{'kind','goal','stop_short'}) and command.get('stop_short',True) is True:
                    from inference.rust_skills import RustSkills
                    from .route_planner import RoutePlanner
                    cfg=self.tasks.config
                    goal=np.asarray(RustSkills().navigate_to(command['goal'])['goal'])
                    planner=RoutePlanner([-5.,-5.,5.,5.],radius=cfg.robot_radius,margin=cfg.margin+self.tasks.position_tolerance)
                    if 'stop_short' in command and not planner.clear(state[:2],goal,circles):
                        # Approach goals sit beside the target, whose own LiDAR returns block the endpoint:
                        # keep the longest clear part of the same straight segment (same footprint and margin).
                        start=state[:2]
                        goal=next((p for p in (start+f*(goal-start) for f in np.arange(1.,0.,-.01)) if planner.clear(start,p,circles)),start)
                        if np.linalg.norm(goal-start)<.02:raise ValueError('No clear approach progress left')
                    if not planner.clear(state[:2],goal,circles):
                        raise ValueError('Direct waypoint is blocked or outside the navigation map')
                    self.tasks.navigate_to(goal,state,circles,planner=planner)
                else:raise ValueError('Expected a validated metric move, turn or waypoint')
                self.resources.set_phase('drive')
                if self.enabled:self.bridge.request({'op':'arm'})
            except Exception:self.stop();raise
            self.owner=owner;self.error=None;self.sensor_interruption=None;self.active_command=command;self.stop_reason=None
            return self.status()

    def loop(self):
        while not self.stopping.is_set():
            started=time.monotonic()
            with self.lock:
                try:
                    raw,state,circles,stamp=self.sample()
                    self.last={'state':state.tolist(),'source_age_s':time.monotonic()-stamp,'obstacles':len(circles)}
                    scan=raw['scan'];angles=scan['angle_min']+np.arange(len(scan['ranges']))*scan['increment']+self.mount_yaw
                    self.scan={'state':state.tolist(),'stamp':stamp,'angles':angles,'ranges':scan['ranges'],'limits':(scan['minimum'],scan['maximum']),'tf':raw['laser_to_base']}
                    front=[v for a,v in zip(angles,scan['ranges']) if abs(math.atan2(math.sin(a),math.cos(a)))<.35 and isinstance(v,(int,float)) and scan['minimum']<=v<=scan['maximum']]
                    self.last['front_min_m']=min(front) if front else None
                    if self.owner is None:self.error=None
                    # Poll fast but compute once per new sample: cuts hold delay without relabelling old data.
                    # bridge stamps are monotonic()-age, so the same sample jitters by microseconds; sensors run at ~10Hz
                    fresh=self.processed is None or stamp>self.processed+.005
                    if fresh:
                        self.processed=stamp
                        hold=self.passer_by.update(state,circles,None if self.tasks.goal is None else self.tasks.goal[:2],stamp)
                    if self.owner is not None and fresh:
                        # Pose from RF2O; velocity = last command, as in training (board servoes wheel speed).
                        # RF2O velocity is deadband/noise-dominated at these speeds and stalled the rate limits.
                        computed=time.monotonic();self.history=[h for h in self.history if h[0]>computed-1.]
                        control=ahead(state,stamp,computed,self.history);control[3:]=self.sent
                        command,info=self.tasks.command(control,circles,stamp=stamp,perception_valid=True,hold=hold)
                        computed=time.monotonic()-computed
                        if info['status']!='running':
                            self.owner=None;self.active_command=None;self.sent=np.zeros(3);self.history=[];self.bridge.request({'op':'stop'});self.resources.set_phase('idle')
                        else:
                            if self.enabled:self.bridge.request({'op':'velocity','command':command.tolist(),'stamp':stamp})
                            self.sent=np.asarray(command,dtype=float);self.history.append((time.monotonic(),self.sent))
                        self.log.write(json.dumps({'time':time.monotonic(),'state':state.tolist(),'control_pose':control[:3].tolist(),'control_velocity':control[3:].tolist(),'command':command.tolist(),'task':info,'source_stamp':stamp,'compute_s':computed},allow_nan=False)+'\n');self.log.flush()
                except Exception as error:
                    self.error=str(error)
                    if self.owner is not None:
                        # status clears error once idle, so keep the stop cause in the trace
                        self.log.write(json.dumps({'time':time.monotonic(),'stop_error':str(error)})+'\n');self.log.flush()
                        self.stop(reason=str(error))
            self.stopping.wait(max(.001,.025-(time.monotonic()-started)))

    def close(self):self.stopping.set();self.stop();self.thread.join(3)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-motors',action='store_true')
    parser.add_argument('--report-dir',required=True,type=Path)
    parser.add_argument('--unknown-ray-m',type=float,default=.4,help='Assumed obstacle distance for no-return LiDAR rays (owner override)')
    parser.add_argument('--lidar-yaw-deg',type=float,default=0.,choices=(0.,180.),help='Measured LiDAR mount yaw missing from vendor TF')
    parser.add_argument('--odom-yaw-deg',type=float,choices=(0.,180.),help='Yaw of the RF2O translation frame (default: the LiDAR yaw)')
    args=parser.parse_args()
    if not .4<=args.unknown_ray_m<=2.:parser.error('--unknown-ray-m must be within 0.4..2.0m')
    if args.report_dir.exists():parser.error('Preserve reports; choose a new directory')
    if Path(SERVICE).exists() or Path(BRIDGE).exists():parser.error('An existing hardware service/socket must be checked first')
    args.report_dir.mkdir(parents=True)
    processes=RosProcesses(args.enable_motors,args.report_dir);vehicle=None;bridge=None;server=None
    def cancel_startup(*unused):raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,cancel_startup)
    try:
        processes.start();bridge=JsonClient(BRIDGE)
        odom_yaw=None if args.odom_yaw_deg is None else math.radians(args.odom_yaw_deg)
        trace=(args.report_dir/'trace.jsonl').open('x');vehicle=Vehicle(bridge,args.enable_motors,trace,args.unknown_ray_m,math.radians(args.lidar_yaw_deg),odom_yaw)
        sensor_preflight=wait_for_feedback(bridge,unknown_m=args.unknown_ray_m,mount_yaw=math.radians(args.lidar_yaw_deg),odom_yaw=odom_yaw)
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                owner=id(self)
                try:
                    while True:
                        raw=self.rfile.readline(16001)
                        if not raw:break
                        try:
                            if len(raw)>16000:raise ValueError('Oversized task request')
                            request=json.loads(raw);op=request.get('op')
                            if op=='status':reply=vehicle.status()
                            elif op in ('resources','resource_job'):reply=vehicle.resources.request(request,owner)
                            elif op=='scan':reply=vehicle.latest_scan()
                            elif op=='set_origin' and set(request)=={'op','xy'}:reply=vehicle.set_origin(request['xy'])
                            elif op=='stop':vehicle.stop();reply=vehicle.status()
                            elif op=='start' and set(request)=={'op','command'}:reply=vehicle.start(request['command'],owner)
                            elif op=='resume_sensor' and set(request)=={'op','command'}:reply=vehicle.start(request['command'],owner,resume_sensor=True)
                            else:raise ValueError('Unknown task operation')
                            result={'ok':True,**reply}
                        except Exception as error:result={'ok':False,'error':str(error)}
                        self.wfile.write(json.dumps(result,allow_nan=False).encode()+b'\n');self.wfile.flush()
                finally:
                    with vehicle.lock:
                        if vehicle.owner==owner:vehicle.stop()
                        if vehicle.sensor_interruption and vehicle.sensor_interruption[0]==owner:vehicle.sensor_interruption=None
                    vehicle.resources.release(owner)
        class Server(socketserver.ThreadingUnixStreamServer):daemon_threads=True
        server=Server(SERVICE,Handler);Path(SERVICE).chmod(0o600)
        def shutdown(*unused):threading.Thread(target=server.shutdown,daemon=True).start()
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,shutdown)
        manifest={'motor_backend':'mentorpi_ros2' if args.enable_motors else None,'runtime_config':vehicle.tasks.config.__dict__,'policy_config':vehicle.tasks.navigation.policy_config.__dict__,'explicit_hardware_transfer':True,'sensor_timeout_unchanged':.25,'sensor_preflight':sensor_preflight,'unknown_ray_m':args.unknown_ray_m,'lidar_yaw_deg':args.lidar_yaw_deg,'odom_yaw_deg':args.odom_yaw_deg,'feedback':'RF2O odometry and LiDAR; not command-integrated odometry','mpc':vehicle.tasks.navigation.control.contract()}
        (args.report_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps({'ready':SERVICE,**manifest}),flush=True);server.serve_forever(poll_interval=.1)
    finally:
        if server:server.server_close();Path(SERVICE).unlink(missing_ok=True)
        if vehicle:vehicle.close();trace.close()
        if bridge:bridge.close()
        processes.close()


if __name__=='__main__':main()
