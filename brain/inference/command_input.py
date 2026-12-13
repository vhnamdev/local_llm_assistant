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
DISTANCE_UNIT = r'cm|centimeters?|centimetres?|m|meters?|metres?'
MOVE = re.compile(rf'(?:move|go|drive|travel) (?P<direction>{DIRECTION}) '
                  rf'(?:(?:for|by) )?(?P<number>{NUMBER}) (?P<unit>{DISTANCE_UNIT})')
MOVE_REVERSED = re.compile(rf'(?:move|go|drive|travel) (?P<number>{NUMBER}) '
                           rf'(?P<unit>{DISTANCE_UNIT}) (?P<direction>{DIRECTION})')
TURN = re.compile(rf'(?:turn|rotate|spin) (?:to (?:the|your) )?(?P<direction>left|right) '
                  rf'(?:(?:by|through) )?(?P<number>{NUMBER}) (?P<unit>degrees?|deg)')
TURN_REVERSED = re.compile(rf'(?:turn|rotate|spin) (?P<number>{NUMBER}) '
                           rf'(?P<unit>degrees?|deg) (?:to (?:the|your) )?(?P<direction>left|right)')
MOTION = re.compile(r'\b(?:move|go|drive|travel|turn|rotate|spin)\b')
CAMERA = re.compile(r'(?:turn|rotate) (?:your |the )?camera (?:toward|towards|at) (?:the )?'
                    r'(?P<color>' + '|'.join(SCHEMA['look']['color']) + r') '
                    r'(?P<object>' + '|'.join(SCHEMA['look']['object']) + r')')


def compact_command(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 16384:
        raise ValueError('Expected nonempty command text up to 16384 characters')
    core = ' '.join(text.casefold().split()).rstrip('.!?')
    while True:
        short = SUFFIX.sub('', PREFIX.sub('', core)).rstrip('.!?')
        if short == core:
            break
        core = short
    result = {'original': text, 'text': core, 'status': 'compacted' if core != text else 'unchanged',
              'expected_action': None, 'rejection': None}
    if core in ('stop', 'halt', 'emergency stop'):
        result['text'] = 'stop'
        result['status'] = 'compacted' if result['text'] != text else 'unchanged'
        result['expected_action'] = {'skill': 'stop', 'args': {}}
        return result
    for skill, patterns, field in (('move', (MOVE, MOVE_REVERSED), 'distance_cm'),
                                   ('turn', (TURN, TURN_REVERSED), 'angle_deg')):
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
            direction = {'straight': 'forward', 'forwards': 'forward', 'backwards': 'backward'}.get(
                match['direction'], match['direction'])
            value = int(value)
            result['text'] = f'{skill} {direction} {value} ' + ('centimeters' if skill == 'move' else 'degrees')
            result['status'] = 'compacted' if result['text'] != text else 'unchanged'
            result['expected_action'] = {'skill': skill, 'args': {'direction': direction, field: value}}
            return result
    # shortcut: only complete metric motion forms are understood; add evaluated grammar before expanding.
    camera = CAMERA.fullmatch(core)
    if camera:
        result['expected_action'] = {'skill': 'look', 'args': camera.groupdict()}
    elif MOTION.search(core):
        result.update(text=None, status='blocked', rejection='ambiguous')
    return result
