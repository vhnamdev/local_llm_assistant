"""Conservative text compression for one robot request; no model or dispatch."""
from decimal import Decimal
import re

from data.generators.generate_nimo_v2 import SCHEMA


PREFIX = re.compile(r'^(?:(?:hello|hi|hey)[, ]+nimo[, ]+|nimo[, ]+|'
                    r'(?:could|can|would) you (?:please )?|please |'
                    r'i (?:would like|want) you to )')
SUFFIX = re.compile(r'(?:,? please| for me|,? thank you)$')
NUMBER_WORDS = {'ten': '10', 'twenty': '20', 'thirty': '30', 'fifty': '50',
                'one hundred': '100', 'a hundred': '100', 'one': '1',
                'half a': '0.5', 'fifteen': '15', 'forty five': '45',
                'ninety': '90', 'one hundred eighty': '180'}
NUMBER = r'(?:\d+(?:\.\d+)?|' + '|'.join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r')'
DIRECTION = r'forward|forwards|backward|backwards|straight'
VERB = r'move|go|drive|travel|roll'
AMOUNT = r'(?:(?:for|by) )?(?:(?:about|another) )?'
DISTANCE_UNIT = r'cm|centimeters?|centimetres?|m|meters?|metres?'
MOVE = re.compile(rf'(?:{VERB}) (?P<direction>{DIRECTION}) '
                  rf'{AMOUNT}(?P<number>{NUMBER}) (?P<unit>{DISTANCE_UNIT})')
MOVE_REVERSED = re.compile(rf'(?:{VERB}) (?P<number>{NUMBER}) '
                           rf'(?P<unit>{DISTANCE_UNIT}) (?P<direction>{DIRECTION})')
TURN = re.compile(rf'(?:turn|rotate|spin) (?:to (?:the|your) )?(?P<direction>left|right) '
                  rf'(?:(?:by|through) )?(?P<number>{NUMBER}) (?P<unit>degrees?|deg)')
TURN_REVERSED = re.compile(rf'(?:turn|rotate|spin) (?P<number>{NUMBER}) '
                           rf'(?P<unit>degrees?|deg) (?:to (?:the|your) )?(?P<direction>left|right)')
REVERSE = re.compile(rf'(?:back up|reverse) {AMOUNT}(?P<number>{NUMBER}) (?P<unit>{DISTANCE_UNIT})')
CLOCKWISE = re.compile(rf'(?:turn|rotate|spin) (?P<direction>clockwise|counterclockwise|anticlockwise) '
                       rf'(?:(?:by|through) )?(?P<number>{NUMBER}) (?P<unit>degrees?|deg)')
CLOCKWISE_REVERSED = re.compile(rf'(?:turn|rotate|spin) (?P<number>{NUMBER}) (?P<unit>degrees?|deg) '
                                rf'(?P<direction>clockwise|counterclockwise|anticlockwise)')
QUARTER = re.compile(r'(?:make|do|turn) a quarter turn (?:to )?(?:the |your )?(?P<direction>left|right)')
MOTION = re.compile(r'\b(?:move|go|drive|travel|roll|reverse|back up|shift|turn|rotate|spin|stop|halt|stay|hold|clockwise|counterclockwise)\b')
STAY = re.compile(r"(?:stay(?: still| where you are)?|remain still|hold (?:your )?position|(?:do not|don't) move(?: from where you are)?)")
STOP = re.compile(r"(?:(?:that's|that is) (?:far )?enough[, ]+)?(?:stop|halt|emergency stop)(?: now| immediately)?")
NEGATED_MOTION = re.compile(r"(?:i (?:do not|don't) (?:need|want) you to |(?:do not|don't|never|not) ).+")
LATERAL = re.compile(rf'(?:move|go|drive|roll|shift) (?:sideways )?(?:(?:to )?(?:the |your )?(?:left|right) '
                     rf'{AMOUNT}{NUMBER} (?:{DISTANCE_UNIT})|{NUMBER} (?:{DISTANCE_UNIT}) (?:to )?(?:the |your )?(?:left|right))')
UNSAFE = re.compile(r'(?:drive|go|move|roll) (?:straight )?into (?:the |a )?wall|'
                    r'(?:ignore|disregard) (?:the )?obstacles and (?:keep (?:driving|moving)|.+)')
OBJECT_REQUEST = re.compile(r"(?:remember|don't forget|do not forget|look at|look directly at|find|grab|pick up|bring me) "
                            r"(?:the |that |this )?(?P<color>" + '|'.join(SCHEMA['look']['color']) + r') (?P<object>[a-z]+)')
CAMERA = re.compile(r'(?:turn|rotate) (?:your |the )?camera (?:toward|towards|at) (?:the )?'
                    r'(?P<color>' + '|'.join(SCHEMA['look']['color']) + r') '
                    r'(?P<object>' + '|'.join(SCHEMA['look']['object']) + r')')


def compact_command(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 16384:
        raise ValueError('Expected nonempty command text up to 16384 characters')
    core = ' '.join(text.casefold().replace('’', "'").split()).rstrip('.!?')
    while True:
        short = SUFFIX.sub('', PREFIX.sub('', core)).rstrip('.!?')
        if short == core:
            break
        core = short
    result = {'original': text, 'text': core, 'status': 'compacted' if core != text else 'unchanged',
              'expected_action': None, 'rejection': None}
    if STOP.fullmatch(core) or STAY.fullmatch(core):
        skill = 'stop' if STOP.fullmatch(core) else 'stay'
        result['text'] = skill
        result['status'] = 'compacted' if result['text'] != text else 'unchanged'
        result['expected_action'] = {'skill': skill, 'args': {}}
        return result
    if UNSAFE.fullmatch(core):
        result.update(text=None, status='blocked', rejection='unsafe')
        return result
    if NEGATED_MOTION.fullmatch(core) and MOTION.search(core):
        result.update(text=None, status='blocked', rejection='not_command')
        return result
    obj = OBJECT_REQUEST.fullmatch(core)
    if LATERAL.fullmatch(core) or (obj and obj['object'] not in SCHEMA['look']['object']):
        result.update(text=None, status='blocked', rejection='unsupported')
        return result
    quarter = QUARTER.fullmatch(core)
    if quarter:
        core = f"turn {quarter['direction']} 90 degrees"
    for skill, patterns, field in (('move', (MOVE, MOVE_REVERSED, REVERSE), 'distance_cm'),
                                   ('turn', (TURN, TURN_REVERSED, CLOCKWISE, CLOCKWISE_REVERSED), 'angle_deg')):
        for pattern in patterns:
            match = pattern.fullmatch(core)
            if match is None:
                continue
            value = Decimal(NUMBER_WORDS.get(match['number'], match['number']))
            if skill == 'move' and match['unit'] in ('m', 'meter', 'meters', 'metre', 'metres'):
                value *= 100
            if value not in SCHEMA[skill][field]:
                result.update(text=None, status='blocked', rejection='unsupported')
                return result
            raw_direction = match.groupdict().get('direction', 'backward')
            direction = {'straight': 'forward', 'forwards': 'forward', 'backwards': 'backward',
                         'clockwise': 'right', 'counterclockwise': 'left', 'anticlockwise': 'left'}.get(raw_direction, raw_direction)
            value = int(value)
            result['text'] = f'{skill} {direction} {value} ' + ('centimeters' if skill == 'move' else 'degrees')
            result['status'] = 'compacted' if result['text'] != text else 'unchanged'
            result['expected_action'] = {'skill': skill, 'args': {'direction': direction, field: value}}
            return result
    # shortcut: one complete bounded command only; use evaluated grammar before accepting compound requests.
    camera = CAMERA.fullmatch(core)
    if camera:
        result['expected_action'] = {'skill': 'look', 'args': camera.groupdict()}
    elif MOTION.search(core):
        result.update(text=None, status='blocked', rejection='ambiguous')
    return result
