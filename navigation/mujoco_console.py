"""Interactive MuJoCo terminal: language commands, explicit operator waypoints and pipeline telemetry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import queue
import threading
import time

import mujoco
import numpy as np

from .core import clearance
from .mujoco_sim import MuJoCoWorld,SCENE

WAYPOINTS=[[0.,-.55],[1.,-.55],[1.5,.1],[1.5,1.4],[0.,1.6],[-1.5,1.4],[-1.5,-.55],[0.,-.55],[0.,0.]]
OBSTACLES=[[.5,0,.1,0,0],[1,.5,.1,0,0],[.5,1,.1,0,0],[-.5,1,.1,0,0],[-1,.5,.1,0,0],[-.5,0,.1,0,0],
           [.1,-1.2,.12,0,0],[1.1,-1.2,.12,0,0],[-1.1,-1.2,.12,0,0],[2.2,.3,.12,0,0]]
HELP="""
NIMO — MuJoCo 3D + terminal
  /route          Chạy cả tuyến waypoint (lệnh vận hành trực tiếp qua Rust)
  /wp 1           Đi tới waypoint 1; chọn số trong danh sách bên dưới
  /stop hoặc Stop Dừng và khóa E-stop
  /clear          Mở khóa E-stop; không tự chạy tiếp
  /reset          Đưa mô phỏng về gốc; hủy nhiệm vụ cũ
  /status         Xem trạng thái, vị trí và waypoint
  /help           Xem hướng dẫn
  /listen 4       Thu microphone 4 giây rồi nhận dạng bằng whisper.cpp (--audio)
  /hear FILE.wav  Nhận dạng WAV PCM16/16kHz/mono có sẵn (--audio)
  /emotion happy Nghe WAV cảm xúc, không có lời nói (--audio)
  /quit           Dừng rồi thoát
Lệnh tiếng Anh qua SLM → Rust, ví dụ:
  Go forward 50 cm.
  Turn left 90 degrees.
Lệnh /route, /wp là điều khiển của người vận hành, không phải intent SLM mới.
Đường cam: xe → mục tiêu hiện tại; xanh lam: tuyến waypoint; xanh ngọc: vệt xe.
Xe có tay giữ tư thế; chưa có IK/gắp đồ hoặc vật lý con lăn Mecanum.
"""


def annotate(scene,state,waypoints,active,trail,goal=None,*,reset=True):
    if reset:scene.ngeom=0
    def line(a,b,color,width=3):
        if scene.ngeom>=scene.maxgeom:return
        geom=scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_LINE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.asarray(color,dtype=np.float32))
        mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_LINE,width,np.r_[a,.04],np.r_[b,.04])
        scene.ngeom+=1
    for a,b in zip(waypoints,waypoints[1:]):line(a,b,[.2,.45,.9,.5],2)
    tail=trail[-250:]
    for a,b in zip(tail,tail[1:]):line(a,b,[0.,.7,.7,1.],3)
    for i,p in enumerate(waypoints):
        if scene.ngeom>=scene.maxgeom:break
        geom=scene.geoms[scene.ngeom]
        color=[1.,.6,.1,1.] if i==active else [.15,.5,.95,1.]
        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.025]*3),np.r_[p,.05],np.eye(3).ravel(),np.array(color,dtype=np.float32))
        geom.label=f'WP{i+1}';scene.ngeom+=1
    target=goal[:2] if goal is not None else (waypoints[active] if active is not None else None)
    if target is not None:line(state[:2],target,[1.,.5,.05,1.],5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--autoroute',action='store_true')
    parser.add_argument('--audio',action='store_true',help='Enable whisper.cpp Ear + original nonverbal WAV Mouth')
    args=parser.parse_args()
    if args.report_dir.exists():parser.error('Choose a fresh report directory')
    if args.headless and not args.autoroute:parser.error('--headless requires --autoroute')
    import torch
    from inference.navigation import LanguagePlanner,LanguageNavigation,DEFAULT_NAVIGATION_BUNDLE,ROOT,direct_stop
    from .tasks import load_motion_bundle
    from .train import sha256
    torch.set_num_threads(1)
    tasks,bundle=load_motion_bundle(DEFAULT_NAVIGATION_BUNDLE)
    ear=mouth=None
    if args.audio:
        from ear.whisper_cpp import WhisperCppEar
        from mouth.player import WavMouth
        ear=WhisperCppEar();mouth=WavMouth()
    runtime=LanguageNavigation(LanguagePlanner(hybrid=True),tasks,mouth=mouth)
    world=MuJoCoWorld(circles=OBSTACLES,config=tasks.config,waypoints=WAYPOINTS)
    world.model.site_rgba[world.model.site('goal').id,3]=0  # Route markers replace the single-demo goal marker.
    args.report_dir.mkdir(parents=True)
    (args.report_dir/'scene.xml').write_text(world.xml)
    manifest={'waypoints':WAYPOINTS,'obstacles':OBSTACLES,'navigation_bundle':bundle,'language_plan':runtime.planner.plan,
              'mujoco_version':mujoco.__version__,'servo_contract':world.servo_contract,
              'rust_binary_sha256':sha256(runtime.skills.binary),'scene_sha256':sha256(SCENE),
              'source_sha256':{str(p.relative_to(ROOT)):sha256(p) for base in (ROOT/'navigation',ROOT/'brain/inference') for p in base.glob('*.py')},
              'operator_route':'Explicit Rust numeric waypoint requests; not newly trained SLM routing',
              'audio_enabled':args.audio,'audio_output':'Original nonverbal WAV only; no TTS',
              'scope':'MuJoCo planar proxy, held arm without collision, ground-truth sensors; no motor hardware'}
    (args.report_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    commands=queue.Queue();completed=[];pending=[];active=None;future=None;future_kind=None;trail=[];tick=0;leg_steps=0;audio_state=None
    origin=time.monotonic();running=True;had_collision=False;minimum=clearance(world.state(),world.circles,tasks.config)
    events=(args.report_dir/'events.jsonl').open('x');traces=(args.report_dir/'trace.jsonl').open('x')
    def log(kind,**data):
        row={'kind':kind,'sim_time_s':float(world.data.time),**data}
        events.write(json.dumps(row)+'\n');events.flush()
        print(f'[{kind}] '+json.dumps(data,ensure_ascii=False),flush=True)
    def read_input():
        import readline  # Terminal history/editing while the physics loop runs independently.
        while True:
            try:text=input('NIMO> ').strip()
            except EOFError:commands.put('/quit');break
            if text:commands.put(text)
            if text=='/quit':break
    print(HELP,flush=True)
    print('Waypoints:',dict(enumerate(WAYPOINTS,1)),flush=True)
    if args.autoroute:commands.put('/route')
    if not args.headless:threading.Thread(target=read_input,daemon=True).start()
    context=nullcontext(None)
    if not args.headless:
        from mujoco import viewer as mj_viewer
        context=mj_viewer.launch_passive(world.model,world.data)
    try:
        with context as viewer,ThreadPoolExecutor(max_workers=1) as worker:
            if viewer is not None:
                viewer.cam.lookat[:]=[.25,.15,.12];viewer.cam.distance=4.4;viewer.cam.azimuth=110;viewer.cam.elevation=-48
            deadline=time.monotonic()
            while running and (viewer is None or viewer.is_running()):
                now=origin+world.data.time;state=world.state()
                while not commands.empty():
                    text=commands.get_nowait()
                    if text in ('/stop','/quit') or direct_stop(text):
                        pending=[];active=None;runtime.emergency_stop();log('STOP',latched=True)
                        if ear is not None:ear.cancel()
                        if text=='/quit':running=False
                    elif text in ('/help','/status'):
                        if text=='/help':print(HELP,flush=True)
                        else:log('STATE',state=state.tolist(),task=tasks.snapshot(),waypoint=active,estop=tasks.navigation.estop)
                    elif future is not None:print('Đang xử lý lệnh. STOP vẫn dùng được; thử lại sau.',flush=True)
                    elif text=='/clear':runtime.clear_emergency_stop();log('ESTOP_CLEAR',automatic_restart=False)
                    elif text=='/reset':
                        runtime.cancel();runtime.clear_emergency_stop();pending=[];active=None;trail=[]
                        mujoco.mj_resetData(world.model,world.data);mujoco.mj_forward(world.model,world.data)
                        origin=time.monotonic();now=origin;state=world.state();log('RESET')
                    elif text.startswith('/listen ') or text.startswith('/hear '):
                        if ear is None:print('Mở app với --audio để dùng Ear.',flush=True);continue
                        if tasks.navigation.estop:print('E-stop đang khóa; /clear trước.',flush=True);continue
                        try:
                            if text.startswith('/listen '):
                                seconds=int(text.split()[1])
                                if len(text.split())!=2 or not 1<=seconds<=10:raise ValueError('Dùng /listen 1..10')
                                operation=ear.listen;argument=seconds
                            else:operation=ear.transcribe;argument=Path(text.split(' ',1)[1]).expanduser()
                        except (ValueError,IndexError) as error:print(str(error),flush=True);continue
                        runtime.cancel();pending=[];active=None;mouth.stop()
                        log('EAR_START',source=text,robot_motion='cancelled',speaker='silent')
                        future=worker.submit(operation,argument);future_kind='ear'
                    elif text.startswith('/emotion '):
                        if mouth is None:print('Mở app với --audio để phát WAV.',flush=True);continue
                        try:log('MOUTH',**mouth.play(text.split(' ',1)[1]))
                        except ValueError as error:log('AUDIO_ERROR',error=str(error))
                    elif text=='/route' or text.startswith('/wp '):
                        if tasks.navigation.estop:print('E-stop đang khóa. Nhập /clear trước.',flush=True);continue
                        try:
                            if text!='/route' and len(text.split())!=2:raise ValueError('Dùng đúng một số waypoint')
                            selected=list(range(len(WAYPOINTS))) if text=='/route' else [int(text.split()[1])-1]
                            if any(i<0 or i>=len(WAYPOINTS) for i in selected):raise ValueError('WP ngoài phạm vi')
                        except (ValueError,IndexError):print(f'Dùng /wp 1 tới /wp {len(WAYPOINTS)}',flush=True);continue
                        runtime.cancel();pending=selected;active=None;completed=[];log('OPERATOR_ROUTE',waypoints=[i+1 for i in pending])
                    elif text.startswith('/'):
                        print('Lệnh không hợp lệ. Nhập /help.',flush=True)
                    else:
                        runtime.cancel();pending=[];active=None;leg_steps=0
                        log('USER_TO_SLM',text=text)
                        future=worker.submit(runtime.submit,text,state.copy(),world.circles.copy(),stamp=now,now=now,perception_valid=True)
                        future_kind='action'
                if future is not None and (future.done() or args.headless):
                    try:answer=future.result()
                    except (ValueError,RuntimeError,OSError) as error:
                        answer={'accepted':False,'status':'rejected','error':str(error)}
                    future=None;leg_steps=0
                    if future_kind=='ear' and 'text' in answer:
                        log('EAR_TRANSCRIPT',**answer)
                        if not tasks.navigation.estop:
                            # ASR text goes to the language API, never the privileged slash-command parser.
                            fresh=world.state();stamp=origin+world.data.time
                            future=worker.submit(runtime.submit,answer['text'],fresh,world.circles.copy(),stamp=stamp,now=stamp,perception_valid=True)
                            future_kind='action'
                        else:log('EAR_DROPPED',reason='estop_latched')
                    else:
                        log('ACTION_RESULT',result=answer)
                        if not answer.get('accepted',False):pending=[];active=None
                if future is None and pending and tasks.status!='running' and not tasks.navigation.estop:
                    active=pending.pop(0);leg_steps=0
                    log('OPERATOR_TO_RUST',waypoint=active+1,goal=WAYPOINTS[active])
                    future=worker.submit(runtime.submit_waypoint,WAYPOINTS[active],state.copy(),world.circles.copy(),stamp=now,now=now)
                    future_kind='action'
                command,info=runtime.command(state,world.circles,stamp=now,now=now,perception_valid=True)
                if tasks.status=='running':leg_steps+=1
                if leg_steps>300:
                    runtime.cancel();tasks.status='timeout';info=tasks.snapshot();command=np.zeros(3)
                if active is not None and future is None and tasks.status!='running':
                    log('WAYPOINT_END',waypoint=active+1,status=tasks.status,state=state.tolist())
                    if tasks.status=='complete':completed.append(active+1)
                    else:pending=[]
                    if mouth is not None:
                        try:log('MOUTH',**mouth.play('happy' if tasks.status=='complete' else 'sad'))
                        except ValueError as error:log('AUDIO_ERROR',error=str(error))
                    active=None
                with viewer.lock() if viewer is not None else nullcontext():
                    state,hit,gap,limited=world.step(command)
                tick+=1;minimum=min(minimum,gap)
                if not trail or np.linalg.norm(state[:2]-trail[-1])>.015:trail.append(state[:2].copy())
                row={'tick':tick,'sim_time_s':float(world.data.time),'state':state.tolist(),'task':info,
                     'command':command.tolist(),'limited_reference':limited.tolist(),'contact':hit,'waypoint':active,
                     'actuator_force':world.data.actuator_force.tolist()}
                traces.write(json.dumps(row)+'\n')
                if hit:
                    had_collision=True;runtime.emergency_stop();pending=[];active=None;log('CONTACT',action='estop_latched')
                if mouth is not None:
                    playback=mouth.poll();key=(playback['status'],playback.get('sound'),playback.get('returncode'))
                    if key!=audio_state and playback['status']!='silent':log('MOUTH_PLAYBACK',**playback)
                    audio_state=key
                if tick%10==0 and (tasks.status=='running' or future is not None):
                    nav=info.get('navigation',{});log('RL_MPC_MOTOR',waypoint=None if active is None else active+1,
                        pose=state[:3].round(3).tolist(),PF=None if 'path' not in nav else np.round(nav['path'],3).tolist(),
                        OA=None if 'avoidance' not in nav else np.round(nav['avoidance'],3).tolist(),
                        authority=None if 'authority' not in nav else np.round(nav['authority'],3).tolist(),
                        MPC=nav.get('control'),motor_reference=limited.round(3).tolist(),phase=tasks.phase)
                if viewer is not None:
                    display_active=active if active is not None else (0 if not completed else None)
                    with viewer.lock():annotate(viewer.user_scn,state,WAYPOINTS,display_active,trail,tasks.goal)
                    viewer.sync();deadline+=tasks.config.dt;time.sleep(max(0.,deadline-time.monotonic()))
                if args.headless and future is None and not pending and tasks.status!='running':running=False
            runtime.emergency_stop()
            for _ in range(100):
                if np.linalg.norm(world.state()[3:])<.001:break
                world.step(np.zeros(3))
            summary={'completed_waypoints':completed,'collision':had_collision,'minimum_clearance':minimum,
                     'final_state':world.state().tolist(),'sim_time_s':float(world.data.time),'task':tasks.snapshot()}
            (args.report_dir/'summary.json').write_text(json.dumps(summary,indent=2));log('SESSION_END',**summary)
    finally:
        if ear is not None:ear.cancel()
        if mouth is not None:mouth.stop()
        runtime.emergency_stop();events.close();traces.close()


if __name__=='__main__':main()
