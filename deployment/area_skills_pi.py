"""Area skills on the robot: explore, look around, patrol, search, places. Needs the resident motion service.

voice-mission --area explore | surroundings | open_space | patrol | home | remember NAME | go_place NAME | search COLOR
The map is kept in ~/nimo/area_map (map.npz, log.json) and reused while it still fits what the LiDAR sees.
--check reads one scan and sends no motion."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from deployment.voice_drive_pi import HUES, connect_service, fresh_feedback, observe as camera
from navigation.explore import SKILLS, Area, Stopped, Trapped

FOLDER = Path.home() / 'nimo/area_map'
PHRASES = [  # checked before the learned planner, which was not trained on these commands
    (r'\b(explore|map)\b(?=.*\b(room|area|lab|surroundings|around|place|everywhere)\b)|^(please )?(explore|start exploring)( please)?$', 'explore'),
    (r'\b(look around|scan) ?(the |around)?(room|area|lab)?$|what is around you', 'surroundings'),
    (r'\b(go|move|drive) to (the |an )?open (space|area)\b', 'open_space'),
    (r'\bpatrol\b', 'patrol'),
    (r'\b(go|come|return|drive) (back )?(home|to (the )?start)\b', 'home'),
    (r'\b(remember|save) this (place|spot|position) as (the )?(?P<name>[a-z ]+)$', 'remember'),
    (r'\bgo (back )?to place (?P<name>[a-z ]+)$', 'go_place'),
    (rf'\b(search|look) for (the |a |an )?(?P<name>{"|".join(HUES)})\b', 'search')]
NEGATION = re.compile(r"\b(don't|do not|dont|never|stop|not)\b")


def area_command(text):
    """(skill, argument) for a phrase this tool handles, else None."""
    text = ' '.join(re.findall(r"[a-z0-9']+", text.casefold()))
    if NEGATION.search(text):
        return None
    for pattern, skill in PHRASES:
        found = re.search(pattern, text)
        if found:
            return skill, (found.groupdict().get('name') or '').strip() or None
    return None


class ServiceRobot:
    """Poses are raw odometry; the service's origin (its waypoints must lie within +-5 m of it) moves along with NIMO."""
    def __init__(self, client):
        self.client = client
        self.origin = np.zeros(2)
        self.latched = True  # a refused command also latches the service's stop; that is not the user saying stop

    def now(self):
        return time.monotonic()

    def observe(self):
        for _ in range(30):  # the service clears its sample when the origin moves; a dropout heals within a second
            try:
                scan = self.client.request({'op': 'scan'})
                if scan['age_s'] < .5:
                    ranges = [math.inf if v == 'clear' else math.nan if v is None else v for v in scan['ranges']]
                    self.origin = np.asarray(scan['origin'], float)
                    x, y = self.origin + scan['state'][:2]
                    return [float(x), float(y), scan['state'][2]], scan['angles'], ranges
            except ValueError:
                pass
            time.sleep(.1)
        raise RuntimeError('No fresh LiDAR sample from the motion service')

    def run(self, command):
        before = self.client.request({'op': 'status'})
        if before['task']['status'] == 'estop' and not self.latched and before.get('stop_reason') is None:
            return 'stopped'  # "stop" was said between two motions
        if command['kind'] == 'navigate_to':
            goal = np.asarray(command['goal'], float)
            if np.abs(goal - self.origin).max() > 4.5:
                here = self.observe()[0][:2]
                self.client.request({'op': 'set_origin', 'xy': here})
                self.origin = np.asarray(here, float)
            command = {**command, 'goal': (goal - self.origin).round(3).tolist()}
        try:
            self.client.request({'op': 'start', 'command': command})
        except ValueError as error:
            self.latched = True
            return f'rejected: {error}'
        self.latched = False
        try:
            while True:
                state = self.client.request({'op': 'status'})
                task = state['task']['status']
                if task == 'estop':
                    return f"interrupted: {state['stop_reason']}" if state.get('stop_reason') else 'stopped'
                if task != 'running':
                    return task
                if not fresh_feedback(state):
                    self.client.request({'op': 'stop'})
                    return 'stopped'
                time.sleep(.1)
        except BaseException:
            self.client.request({'op': 'stop'})
            raise

    def look(self, color):
        try:
            target = camera(color=color)
        except (ValueError, subprocess.SubprocessError):
            return None
        return [target['base_forward_m'], target['base_lateral_m']]


def run_skill(client, skill, argument=None, *, folder=FOLDER):
    robot = ServiceRobot(client)
    area = Area(robot, folder=folder, log=lambda event: print(json.dumps(event), flush=True))
    reused = (folder / 'map.npz').exists() and skill != 'explore' and area.load(folder)
    if not reused:
        area.correction[:2] = -np.asarray(robot.observe()[0][:2])  # a new map is centred where NIMO stands now
    if not reused and skill in ('home', 'go_place', 'patrol'):
        return {'skill': skill, 'status': 'no_map', 'reason': 'No saved map fits what the LiDAR sees; explore first'}
    print(json.dumps({'area_skill': skill, 'argument': argument, 'map': 'reused' if reused else 'new'}), flush=True)
    try:
        return getattr(area, skill)(*([argument] if argument else []))
    except Stopped:
        return {'skill': skill, 'status': 'stopped'}
    except Trapped:
        return {'skill': skill, 'status': 'needs_help', 'reason': 'Touched something and could not back away'}
    finally:
        if area.trail:
            area.save(folder)


def self_test():
    for text, expected in [('Explore the room', ('explore', None)), ('explore', ('explore', None)), ('map the lab please', ('explore', None)),
                           ('look around', ('surroundings', None)), ('go to an open space', ('open_space', None)), ('patrol the lab', ('patrol', None)),
                           ('go back home', ('home', None)), ('remember this place as the desk', ('remember', 'desk')), ('go to place desk', ('go_place', 'desk')),
                           ('search for the red ball', ('search', 'red')), ("don't explore the room", None), ('go forward one meter', None),
                           ('go to the red ball', None), ('turn left then go to the blue box', None), ('stop', None), ('', None)]:
        assert area_command(text) == expected, (text, area_command(text))
    print('area phrases ok')

    class Service:  # 12 m straight on in 0.6 m legs: every waypoint must reach the service within +-5 m of its origin
        origin, at, task = np.zeros(2), np.array([3., 0.]), 'idle'

        def request(self, r):
            if r['op'] == 'scan':
                return {'state': [*(self.at - self.origin), 0., 0., 0., 0.], 'origin': self.origin.tolist(), 'age_s': 0., 'angles': [0.], 'ranges': ['clear']}
            if r['op'] == 'set_origin':
                self.origin = np.array(r['xy'])
            if r['op'] == 'start':
                assert np.abs(r['command']['goal']).max() <= 5., r
                self.at, self.task = self.origin + r['command']['goal'], 'complete'
            return {'task': {'status': self.task}, 'stop_reason': None}
    robot = ServiceRobot(Service())
    for step in range(1, 21):
        robot.observe()
        assert robot.run({'kind': 'navigate_to', 'goal': [3. + .6 * step, 0.]}) == 'complete'
    assert np.allclose(robot.observe()[0], [15., 0., 0.], atol=.01) and robot.origin[0] > 5.
    print('origin follows ok')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('skill', choices=(*SKILLS, 'check', 'self-test'))
    parser.add_argument('argument', nargs='?')
    args = parser.parse_args()
    if args.skill == 'self-test':
        return self_test()
    if (args.skill in ('remember', 'go_place', 'search')) != (args.argument is not None):
        parser.error('remember/go_place need a NAME, search needs a COLOR; the other skills take no argument')
    if args.skill == 'search' and args.argument not in HUES:
        parser.error(f'search knows {", ".join(HUES)}')
    client = connect_service()
    try:
        if args.skill == 'check':
            area = Area(ServiceRobot(client))
            print(json.dumps(area.surroundings()))
            return
        result = run_skill(client, args.skill, args.argument)
    finally:
        client.close()
    raise SystemExit(0 if result.get('status') == 'complete' else 1)


if __name__ == '__main__':
    main()
