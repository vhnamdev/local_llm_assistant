"""Voice-only ordered missions in the numerical simulator, using an oracle scene."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from data.intent_vnext import COLORS, OBJECTS
from inference.command_input import compact_command
from .core import advance_kinematics, motor_limits
from .route_planner import RoutePlanner
from .tasks import load_motion_bundle

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'navigation/runs/control_campaign_v4/candidate_bundle.json'
# Colours and coordinates are simulator fixtures, sampled only in the current field of view.
TARGET_GAP_M = 0.10
SIM_OBJECT_RADIUS_M = 0.08
SCENE = (('front cup', 'cup', 'blue', 1., 0.), ('left ball', 'ball', 'blue', 0., 1.),
         ('left cup', 'cup', 'red', -.30, 1.20), ('right block', 'block', 'green', 0., -1.))
# Tolerate inflected verbs at the start of a command clause. The remainder
# still has to describe a complete supported action with all its arguments.
VERB_FORMS = {'turned': 'turn', 'rotated': 'rotate', 'moved': 'move',
              'approached': 'approach', 'went': 'go', 'headed': 'head'}
TARGET = re.compile(r'(?:go(?: to)?|move to|approach(?: to)?|head (?:to|towards?)) (?:the |that |a )?'
                    r'(?P<color>[a-z]+) (?P<object>[a-z]+)')


def mission_plan(text):
    """Parse the entire request before allowing the simulator to begin any step."""
    sentence = ' '.join(text.casefold().replace('’', "'").split()).rstrip('.!?')
    clauses = re.split(r'(?<!hundred)\s*,?\s+\b(?:and then|then|and)\s+', sentence)  # keep 'one hundred and five'
    steps = []
    for clause in clauses:
        core = clause.removeprefix('first ').removeprefix('please ').rstrip(',')
        verb, space, arguments = core.partition(' ')
        core = VERB_FORMS.get(verb, verb) + space + arguments
        target = TARGET.fullmatch(core)
        if target and target['color'] in COLORS and target['color'] != 'any':
            noun = target['object']
            noun = 'any' if noun in ('object', 'thing') else noun
            if noun in OBJECTS:
                steps.append({'skill': 'approach_object', 'args': {'color': target['color'], 'object': noun}})
                continue
        turn = re.fullmatch(r'(?:turn|rotate) (?:to (?:the )?)?(left|right)', core)
        if turn:
            steps.append({'skill': 'turn', 'args': {'direction': turn[1], 'angle_deg': 90},
                          'angle_source': 'simulation_default'})
            continue
        action = compact_command(core)['expected_action'] if core else None
        if not action or action['skill'] not in ('turn', 'move', 'stop', 'stay'):
            return []
        steps.append(action)
    return steps


def visible_objects(state, scene):
    visible = []
    for label, noun, color, x, y in scene:
        offset = np.array([x, y]) - state[:2]
        bearing = math.atan2(offset[1], offset[0]) - state[2]
        if abs(math.atan2(math.sin(bearing), math.cos(bearing))) <= math.radians(40):
            visible.append({'label': label, 'object': noun, 'color': color, 'xy': [x, y]})
    return visible


def observe_recorded_target(path, args):
    """Inspect the supplied post-turn image. A pixel box has no metric depth."""
    import cv2
    from eye.colour import observations, preview_target
    from eye.detector import DEFAULT_RUNTIME_WEIGHTS, YoloDetector
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError('Unreadable post-turn image')
    detector = YoloDetector(DEFAULT_RUNTIME_WEIGHTS, threads=1)
    seen = observations(frame, detector.detect(frame, 640), detector.names)
    return preview_target({'skill':'approach_object', 'args':{**args, 'position':'any'}}, seen)


def simulate(text, scene=SCENE, *, planner_fn=mission_plan, post_turn_image=None):
    plan = planner_fn(text)
    result = {'scope': 'numerical simulation, oracle scene, no motor transport', 'text': text,
              'plan': plan, 'steps': [], 'status': 'unsupported_request'}
    if not plan:
        return result
    if post_turn_image is not None:
        result['scope'] = 'numerical turn plus user-paired RGB image; no metric range or motor transport'
        if [s['skill'] for s in plan] != ['turn', 'approach_object']:
            result['status'] = 'post_turn_image_requires_turn_then_approach'
            return result
    tasks, _ = load_motion_bundle(BUNDLE)
    cfg = tasks.config
    planner = RoutePlanner([-2,-2,2,2], radius=cfg.robot_radius, margin=cfg.margin)
    state = np.zeros(6)
    circles = np.array([[x, y, SIM_OBJECT_RADIUS_M, 0., 0.] for _, _, _, x, y in scene]).reshape(-1, 5)
    now = 0.
    try:
        for step in plan:
            skill, args = step['skill'], step['args']
            event = {'skill': skill, 'start_pose': state[:3].tolist()}
            result['steps'].append(event)
            if skill in ('stay', 'stop'):
                result['status'] = event['status'] = 'stopped'
                break
            if skill == 'turn':
                sign = 1 if args['direction'] == 'left' else -1
                tasks.turn(sign * math.radians(args['angle_deg']), state, circles, now=now)
            elif skill == 'move':
                sign = 1 if args['direction'] == 'forward' else -1
                tasks.move(sign * args['distance_cm'] / 100., state, circles, now=now)
            else:
                if post_turn_image is not None:
                    observed = observe_recorded_target(post_turn_image, args)
                    event['observation'] = observed
                    status = {'target_selected_preview':'needs_metric_range', 'clarify':'clarify_target',
                              'not_visible':'target_not_visible'}[observed['status']]
                    result['status'] = event['status'] = status
                    break
                visible = visible_objects(state, scene)
                matches = [o for o in visible if o['color'] == args['color']
                           and args['object'] in ('any', o['object'])]
                event.update(visible=visible, matches=matches)
                if len(matches) != 1:
                    result['status'] = event['status'] = 'clarify_target' if matches else 'target_not_visible'
                    break
                xy = np.array(matches[0]['xy'])
                delta = xy - state[:2]
                distance = np.linalg.norm(delta)
                radii = cfg.robot_radius + SIM_OBJECT_RADIUS_M
                standoff = radii + TARGET_GAP_M
                event['requested_surface_gap_m'] = TARGET_GAP_M
                if distance <= standoff:
                    event.update(distance_m=float(distance), surface_gap_m=float(distance - radii))
                    if distance - radii <= cfg.margin:
                        result['status'] = event['status'] = 'insufficient_clearance'
                        break
                    event['status'] = 'already_within_standoff'
                    continue
                goal = xy - standoff * delta / distance
                tasks.navigate_to(goal, state, circles, now=now, planner=planner)
            for tick in range(math.ceil(cfg.task_timeout / cfg.dt) + 2):
                now += cfg.dt
                command, info = tasks.command(state, circles, stamp=now, now=now, perception_valid=True)
                state, circles, clearance = advance_kinematics(state, motor_limits(command, state[3:], cfg), circles, cfg)
                if clearance <= 0:
                    raise ValueError('Collision in simulation')
                if info['status'] != 'running':
                    break
            event.update(status=info['status'], ticks=tick+1, end_pose=state[:3].tolist())
            if info['status'] != 'complete':
                result['status'] = 'motion_incomplete'
                break
            if skill == 'approach_object':
                event['distance_m'] = float(np.linalg.norm(xy - state[:2]))
                event['surface_gap_m'] = event['distance_m'] - radii
        else:
            result['status'] = 'complete'
    except (RuntimeError, ValueError) as error:
        result.update(status='blocked', reason=str(error))
    finally:
        tasks.cancel()
    result['final_pose'] = state[:3].tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text')
    source.add_argument('--wav', type=Path)
    parser.add_argument('--asr-model', type=Path, default=ROOT/'ear/models/comparison/zipformer_online_int8')
    parser.add_argument('--planner-checkpoint', type=Path, help='Optional offline mission adapter')
    parser.add_argument('--post-turn-image', type=Path, help='Inspect a paired RGB frame after a simulated turn')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    text = args.text
    if args.wav:
        from ear.zipformer import ZipformerEar
        ear = ZipformerEar(args.asr_model)
        try:
            text = ear.transcribe(args.wav)['text']
        finally:
            ear.close()
    planner_fn = mission_plan
    if args.planner_checkpoint:
        from inference.mission_adapter import MissionAdapter
        planner_fn = MissionAdapter(args.planner_checkpoint).plan
    print(json.dumps(simulate(text, planner_fn=planner_fn, post_turn_image=args.post_turn_image), indent=2))


if __name__ == '__main__':
    main()
