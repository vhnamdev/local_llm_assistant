"""Supervised Pi trial: WAV or heard text -> plan -> turn/move/approach a coloured target -> odometry goals."""
import argparse
import json
import math
import os
import re
from pathlib import Path
import subprocess
import time

from ear.zipformer import ZipformerEar
from inference.mission_adapter import MissionAdapter, heard_like
from navigation.hardware_io import JsonClient, SERVICE

ROOT = Path(__file__).resolve().parents[1]
HUES = ('red', 'orange', 'yellow', 'green', 'blue', 'purple')  # eye/mission_depth.HUES; that file runs in the ROS container


def observe(**select):
    # The ROS environment lives in the MentorPi container; select is color plus pick='left'/'right' or near=[forward, lateral].
    with (ROOT/'eye/mission_depth.py').open('rb') as script:
        result = subprocess.run(['docker','exec','-i','-u','ubuntu','MentorPi','bash','-c',
                                 'source /opt/ros/humble/setup.bash && exec python3 - "$1"','_',json.dumps(select)],
                                stdin=script, stdout=subprocess.PIPE, check=True, timeout=15)
    reply = json.loads(result.stdout)
    if 'error' in reply:
        raise ValueError(reply['error'])
    return reply['target']


# Same circle as the hardware controller: half-diagonal of the measured 17 x 21 cm body.
BASE_RADIUS_M = .135
APPROACH_GAP_M = .12


class SensorInterrupted(RuntimeError):
    pass


def approach_route(target):
    forward, lateral = target['base_forward_m'], target['base_lateral_m']
    if not math.isfinite(forward) or not math.isfinite(lateral) or forward <= 0.:
        raise ValueError('Target is outside the forward approach zone')
    angle = math.atan2(lateral, forward)
    gap = math.hypot(forward, lateral) - BASE_RADIUS_M
    distance = max(0., gap - APPROACH_GAP_M)
    if distance < .02:
        return gap, 0., 0.
    return gap, angle, distance


def approach(client, *, pick=None, color='blue', new_mission=False):
    # The controller keeps its LiDAR margin and shortens a goal that ends inside the target's own returns;
    # re-measure from closer (tighter LiDAR sectors) and approach again until no clear progress remains.
    world = None
    for attempt in range(3):
        x, y, yaw = status(client)['feedback']['state'][:3]
        if world is None:
            target = observe(pick=pick, color=color)
        else:  # keep following the first-chosen target: its world point back in the current base frame
            dx, dy = world[0]-x, world[1]-y
            try:
                target = observe(near=[dx*math.cos(yaw)+dy*math.sin(yaw), -dx*math.sin(yaw)+dy*math.cos(yaw)], color=color)
            except ValueError as error:
                # Beside the target the camera has no depth on it (floor run E_cone_1): odometry says it is reached.
                gap = math.hypot(dx, dy) - BASE_RADIUS_M
                if gap > APPROACH_GAP_M + .1:
                    raise
                return {'status':'reached_by_odometry','estimated_gap_m':gap,'passes':attempt,'camera':str(error)}
        f, l = target['base_forward_m'], target['base_lateral_m']
        world = [x + f*math.cos(yaw) - l*math.sin(yaw), y + f*math.sin(yaw) + l*math.cos(yaw)]
        gap, angle, distance = approach_route(target)
        if not distance:
            return {'status':'already_near_target','estimated_gap_m':gap,'passes':attempt}
        goal = [x + distance * math.cos(yaw+angle), y + distance * math.sin(yaw+angle)]
        print(json.dumps({'target':target,'estimated_gap_m':gap,'start_xy':[x,y],'waypoints':[goal]}),flush=True)
        try:
            execute_recoverable(client,{'kind':'navigate_to','goal':goal,'stop_short':True},new_mission=new_mission and not attempt)
        except ValueError as error:
            if str(error)!='No clear approach progress left':
                raise
            return {'status':'stopped_at_safety_margin','estimated_gap_m':gap,'passes':attempt}
    return {'status':'stopped_after_passes','passes':3}


def fresh_feedback(state):
    return not state['error'] and 'state' in state['feedback']


def status(client):
    state = client.request({'op':'status'})
    if not fresh_feedback(state):
        raise RuntimeError(state['error'] or 'Motion feedback unavailable or stale')
    return state


def execute_recoverable(client, command, *, new_mission=False):
    try:
        execute(client,command,new_mission=new_mission)
    except SensorInterrupted as error:
        print(json.dumps({'status':'paused_for_fresh_sensors','reason':str(error)}),flush=True)
        for _ in range(12):
            time.sleep(.1)
            stopped = client.request({'op':'status'})
            if not stopped.get('sensor_interrupted'):
                raise RuntimeError('Motion was cancelled while waiting for feedback')
            if fresh_feedback(stopped):
                execute(client,command,resume=True)
                return
        raise RuntimeError('LiDAR and odometry did not recover while stopped')


def execute(client, command, *, resume=False, new_mission=False):
    state = status(client)
    if state['task']['status']=='running':
        raise RuntimeError('Another task is active')
    # A latch left by an earlier mission must not block a new spoken command; a stop between steps still does.
    if state['task']['status']=='estop' and not resume and not new_mission:
        raise RuntimeError(state.get('stop_reason') or 'Motion has been stopped')
    started = client.request({'op':'resume_sensor' if resume else 'start','command':command})
    if resume and started['task']['status']=='complete':
        return
    if started['task']['status']!='running':
        raise RuntimeError('Controller did not start movement')
    try:
        while True:
            state = client.request({'op':'status'})
            task = state['task']['status']
            if task=='estop' and state.get('sensor_interrupted'):
                raise SensorInterrupted(state.get('stop_reason') or 'Motion feedback interrupted')
            if not fresh_feedback(state):
                raise RuntimeError(state['error'] or 'Motion feedback unavailable or stale')
            if task=='complete':
                return
            if task!='running':
                raise RuntimeError(state.get('stop_reason') or f'Motion halted: {task}')
            time.sleep(.10)
    except SensorInterrupted:
        raise
    except BaseException:
        client.request({'op':'stop'})
        raise


def connect_service():
    # A first command transcribes while the resident service starts; it opens its socket once ready.
    log = os.environ.get('NIMO_MOTION_LOG')
    for _ in range(120):
        try:
            return JsonClient(SERVICE)
        except OSError:
            pid = Path.home()/'nimo/motion-service.pid'
            if pid.exists() and not Path('/proc', pid.read_text().strip()).exists():
                break  # service exited during startup
            time.sleep(.25)
    tail = Path(log).read_text()[-2000:] if log and Path(log).exists() else ''
    raise RuntimeError(f'Motion service did not become ready (exited or >30 s); log {log}:\n{tail}')


UNSURE = 3  # exit status the laptop maps to the "unsure" sound (1 = failed, 2 is argparse's)


NUMBER_WORDS = {'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
                'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty', 'thirty',
                'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety', 'hundred', 'half'}


def grounded(plan, text):
    """Every colour/object/landmark/clothing word the model emits must be (close to) what was heard (blocks invented targets)."""
    heard = set(re.findall(r"[a-z0-9']+", text.casefold()))
    # a move needs a spoken amount: the model invented "forward 1 cm" for "hold your position, I am checking ..."
    if any(step['skill'] == 'move' for step in plan) and not (heard & NUMBER_WORDS or any(w.isdigit() for w in heard)):
        return False
    def leaves(node):
        for key, value in node.items():
            if isinstance(value, dict):
                yield from leaves(value)
            elif key in ('color', 'object', 'landmark', 'item') and value != 'any' or key == 'position' and value in ('left', 'right'):
                yield value
    return all(heard_like(w, heard) for step in plan for v in leaves(step['args']) for w in str(v).split())


def target_pick(plan, position, text):
    """The spoken side, else the clearly nearest target. The model can drop "on the left": a side word that no turn
    accounts for keeps the old rule, which refuses two targets instead of guessing."""
    sides = len(re.findall(r'\b(?:left|right)\b', text.casefold()))
    return position or ('nearest' if sides <= sum(s['skill'] == 'turn' for s in plan) else None)


def learned_plan(path, text):
    """Seq2seq planner output in the executor's step shape; None when the model output is malformed."""
    from training.train_mission_seq2seq import CONFIDENT, MissionPlanner
    plan, confidence = MissionPlanner(path).scored([text])[0]
    # unsure (often a misheard word from accented speech): better to beep and be asked again than to drive
    if plan is None or confidence < CONFIDENT or not grounded(plan, text):
        return None
    steps = []
    for step in plan:
        args = dict(step['args'])
        if step['skill'] == 'turn':
            args.setdefault('angle_deg', 90)  # same default as the grammar planner
        if step['skill'] == 'approach_object':
            args = args.get('target', {})
        steps.append({'skill': step['skill'], 'args': args})
    return steps


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source_=parser.add_mutually_exclusive_group(required=True)
    source_.add_argument('--wav',type=Path)
    source_.add_argument('--text',help='already-heard command (wake-word listener); skips ASR')
    parser.add_argument('--adapter',type=Path,default=ROOT/'adapter.pt')
    parser.add_argument('--planner',type=Path,default=ROOT/'planner.pt')
    parser.add_argument('--drive',action='store_true')
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1)
    if args.text is not None:
        heard=args.text
    else:
        ear=ZipformerEar('/home/pi/nimo/models/zipformer_online_int8')
        try:
            heard=ear.transcribe(args.wav)['text']
        finally:
            ear.close()
    from deployment.area_skills_pi import area_command, run_skill
    area = area_command(heard)
    if area:
        print(json.dumps({'heard':heard,'planner':'area_skills','plan':[{'skill':area[0],'argument':area[1]}]}),flush=True)
        if not args.drive:
            return
        client = connect_service()
        try:
            result = run_skill(client,*area)
        except (OSError, ValueError, RuntimeError) as error:
            result = {'status':'mission_stopped','reason':str(error)}
        finally:
            client.close()
        print(json.dumps(result),flush=True)
        raise SystemExit(0 if result.get('status')=='complete' else 1)
    # Model first: grammar-first lost 14/500 held-out plans to partial parses (dropped size/relation, invented colour)
    # and won none; the v3 model acts on 0-1/50 non-commands (planner_baselines_v1). Grammar only without a model.
    if args.planner.exists():
        plan, source, corrected = learned_plan(args.planner, heard) or [], 'model', None
    else:
        (plan, corrected), source = MissionAdapter(args.adapter).plan_corrected(heard), 'grammar'
    print(json.dumps({'heard':heard,'planner':source,**({'corrected':corrected} if corrected else {}),'plan':plan}),flush=True)
    # Whole plan is checked before any motion; the RGB-D locator finds a target by colour only (the noun is not checked).
    if not plan or any(step['skill'] not in ('turn','move','stop','stay','approach_object') or
                       step['skill']=='approach_object' and (step['args'].get('color') not in HUES or set(step['args'])-{'color','object','position'}
                                                             or step['args'].get('position') not in (None,'left','right')) or
                       step['skill']=='move' and (step['args'].get('direction') not in ('forward','backward') or set(step['args'])-{'direction','distance_cm'}) or
                       # the model once emitted turn{direction:forward,distance_cm:10}, which drove as a right turn
                       step['skill']=='turn' and (step['args'].get('direction') not in ('left','right') or set(step['args'])-{'direction','angle_deg'})
                       for step in plan):
        print(json.dumps({'status':'not_understood','supported':f'turn, move, stop/stay and "go to the <{"/".join(HUES)}> object", in any order'}),flush=True)
        raise SystemExit(UNSURE)
    if not args.drive:
        if not any(step['skill']=='approach_object' for step in plan):
            print(json.dumps({'actuator_commands_sent':0}))
            return
        try:
            step = next(s['args'] for s in plan if s['skill']=='approach_object')
            target = observe(pick=target_pick(plan,step.get('position'),heard), color=step['color'])
            gap, angle, distance = approach_route(target)
            print(json.dumps({'camera_preview':target,'estimated_gap_m':gap,
                              'target_bearing_deg':math.degrees(angle),'planned_travel_m':distance,
                              'actuator_commands_sent':0}))
        except ValueError as error:
            print(json.dumps({'status':'target_unverified','reason':str(error)}))
        return

    client=connect_service()
    try:
        if status(client)['motor_backend']!='mentorpi_ros2':
            raise RuntimeError('Existing motor service is not enabled')
        for index, step in enumerate(plan):
            first, args_ = index == 0, step['args']
            if step['skill'] == 'turn':
                sign = 1 if args_['direction'] == 'left' else -1
                execute_recoverable(client,{'kind':'turn','angle_rad':sign*math.radians(args_['angle_deg'])},new_mission=first)
            elif step['skill'] == 'move':
                sign = 1 if args_['direction'] == 'forward' else -1
                execute_recoverable(client,{'kind':'move','distance_m':sign*args_['distance_cm']/100},new_mission=first)
            elif step['skill'] == 'approach_object':
                print(json.dumps(approach(client,pick=target_pick(plan,args_.get('position'),heard),color=args_['color'],new_mission=first)),flush=True)
            elif step['skill'] == 'stop':
                client.request({'op':'stop'})
            print(json.dumps({'step_done':index+1,'skill':step['skill']}),flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps({'status':'mission_stopped','reason':str(error)}),flush=True)
        raise SystemExit(1) from None
    finally:
        client.close()


if __name__=='__main__':
    main()
