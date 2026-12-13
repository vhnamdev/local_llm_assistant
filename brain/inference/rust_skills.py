"""Local Rust skill dispatcher; numeric controller inference stays in Python."""
import json
import math
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_BINARY=ROOT/'skills/target/debug/nimo_skill_bridge'


class RustSkills:
    def __init__(self,binary=DEFAULT_BINARY):
        self.binary=Path(binary)

    def _request(self,payload):
        try:
            result=subprocess.run([str(self.binary)],input=json.dumps(payload),
                                  capture_output=True,text=True,timeout=.1,check=False)
            reply=json.loads(result.stdout)
            if result.returncode or reply.get('ok') is not True:
                raise ValueError(reply.get('error','Rust dispatcher failed'))
            return reply['command']
        except (OSError,subprocess.TimeoutExpired,ValueError,TypeError,KeyError,AttributeError) as error:
            raise ValueError(f'Rust Skills unavailable or invalid: {error}') from error

    def navigate_to(self,goal):
        command=self._request({'operator_goal':goal,'arm_available':False})
        if not isinstance(command,dict) or set(command)!={'kind','goal'} or command['kind']!='navigate_to':
            raise ValueError('Invalid Rust waypoint reply')
        xy=command['goal']
        if not isinstance(xy,list) or len(xy)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>5 for v in xy):
            raise ValueError('Invalid Rust waypoint coordinates')
        # Rust/Python JSON float parsing can differ by one ULP on grid coordinates.
        if any(not math.isclose(a,b,rel_tol=0.,abs_tol=1e-12) for a,b in zip(xy,goal)):raise ValueError('Rust waypoint mismatch')
        return command

    def dispatch(self,action,arm_available):
        try:
            command=self._request({'action':action,'arm_available':arm_available})
            kind=command['kind']
            expected={'move':{'kind','distance_m'},'turn':{'kind','angle_rad'},'stop':{'kind'},'stay':{'kind'},
                      'no_action':{'kind','reason'},'skill_not_connected':{'kind','skill'},'sound':{'kind','file'}}
            if kind not in expected or set(command)!=expected[kind]:raise ValueError('Invalid Rust command')
            if kind in ('move','turn'):
                value=command['distance_m' if kind=='move' else 'angle_rad']
                bound=1. if kind=='move' else math.pi+1e-9
                if type(value) not in (int,float) or not math.isfinite(value) or not 0<abs(value)<=bound:
                    raise ValueError('Invalid metric Rust target')
            if kind=='no_action' and command['reason']!=action['args']['reason']:raise ValueError('Rust rejection mismatch')
            if kind=='skill_not_connected' and command['skill']!=action['skill']:raise ValueError('Rust skill mismatch')
            if kind=='sound':
                expected_file='greeting.wav' if action['skill']=='greet' else f'{action["args"]["emotion"]}.wav'
                if action['skill'] not in ('greet','express') or command['file']!=expected_file:raise ValueError('Rust sound mismatch')
            elif kind not in ('skill_not_connected',action['skill']):raise ValueError('Rust action mismatch')
            return command
        except (OSError,subprocess.TimeoutExpired,ValueError,TypeError,KeyError,AttributeError) as error:
            raise ValueError(f'Rust Skills unavailable or invalid: {error}') from error
