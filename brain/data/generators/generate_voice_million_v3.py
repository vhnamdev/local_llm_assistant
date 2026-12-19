"""Build NIMO's synthetic English mission corpus v3 = v2 + many verbs/openers per skill (train only), polite
requests ("can you ...") as commands, out-of-domain chatter and "only ... if" conditions as non-commands, one label
rule for carrying (carry/bring/take ... to Y = fetch; put/place/set ... on Y = pick + place), fewer invented
landmarks. v1/v2 generators are kept unchanged for their recorded checksums. No training or runtime dispatch."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = json.loads((ROOT/'skills/action_schema.json').read_text())['schema']
NOUNS = tuple(SCHEMA['look']['object']) + ('bottle','book','box','object')
COLORS = tuple(SCHEMA['look']['color'])
LANDMARKS = ('door','window','shelf','table','chair','cabinet','sofa','desk','lamp','whiteboard','basket','plant')
RELATIONS = ('beside','in front of','behind','under','to the left of','to the right of')
LOCATIONS = {'on your left':'left','on your right':'right','straight ahead of you':'front',
             'in front of you':'front','behind you':'behind'}
SIZES = ('small','large')
UNITS = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen '
         'sixteen seventeen eighteen nineteen').split()
TENS = ('', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety')
SEED = 20261220
SPLITS = {'train':90,'validation':5,'test':5}
# Counts per hundred. Seed examples are part of their category quota.
MIX = {'interrupt':2,'approach':16,'motion':11,'motion_target':22,'person':4,'fetch':18,
       'pick_place':9,'visibility':6,'pointing':3,'controls':9}
# Outer utterance frames are allocated by split. Slots and primitives deliberately overlap.
# All tokens in a family have identical meaning and argument order.
FRAMES = {
 'interrupt': [
  ['Stop moving toward {t}.','Halt now. I can see {t}.','Stay still. I am looking at {t}.'],
  ['Stop approaching {t}.','Hold your position. I am checking {t}.'],
  ['Stop driving toward {t}.','Stay where you are. I want to look at {t}.']],
 'approach': [
  ['Go to {t}.','Approach {t}.','Move toward {t}.','Drive over to {t}.','Get close to {t}.','Head for {t}.',
   'Walk over to {t}.','Come to {t}.','Go up to {t}.','Get near {t}.'],
  ['Make your way over to {t}.','Please move closer to {t}.'],
  ['Head over toward {t}.','Can you go up to {t}?']],
 'motion': [
  ['{a}.','{a}, then {b}.','First {a}, then {b}, then {c}.','{a} and afterwards {b}, then {c}.'],
  ['Start by doing this: {a}, then {b}, then {c}.','{a}, followed by this: {b}.'],
  ['Nimo, in order: {a}, then {b}, then {c}.','{a}. After that, {b}.']],
 'motion_target': [
  ['{a}, then go to {t}.','First {a} and then approach {t}.','Move over to {t}, then {a}.',
   '{a}, then {b}, then head for {t}.','Go to {t}, then {a}, then {b}.'],
  ['Once you finish this move, {a}, head toward {t}.','Go up to {t} and afterwards {a}.'],
  ['{a} before going to {t}.','Start by approaching {t}, then {a}.']],
 'person': [
  ['Go to {p}.','Approach {p}.','{a}, then go to {p}.','Head toward {p}, then stop.'],
  ['Please make your way to {p}.','After this movement, {a}, approach {p}.'],
  ['Get closer to {p}.','{a} before heading over to {p}.']],
 'fetch': [
  ['Bring me {t}.','Fetch {t} for me.','Get {t} and bring it back to me.',
   '{a}, then bring me {t}.','Go pick up {t} and return it to me.','Bring {t} to {dest}.'],
  ['Please retrieve {t} and deliver it to me.','Take {t} over to {dest}.'],
  ['Could you bring {t} back here to me?','Pick up {t} and carry it to {dest}.']],
 'pick_place': [
  ['Pick up {t}.','Grab {t}, then put it on {dest}.','Lift {t} and set it down on {dest}.',
   '{a}, then pick up {t}.','Pick up {t} and hold it.','Pick up {t} and put it down here.',
   'Grab {t}, then drop it on the floor.','Take {t}, {a}, then release it.','Pick up {t}, then put it into {dest}.',
   'Collect {t} and leave it on {dest}.'],
  ['Please grasp {t}.','Set {t} down on {dest} after picking it up.','Grab {t} and let go of it here.'],
  ['Take hold of {t}.','Pick {t} up, then place it on {dest}.','Pick up {t} and set it down on the floor.']],
 'visibility': [
  ['Do you see {t}?','Is {t} visible?','Can you see {t} from here?','Look for {t}.','Find {t}.'],
  ['Can you tell me whether {t} is in view?','Search for {t}.'],
  ['Is {t} in your camera view?','Try to locate {t}.']],
 'pointing': [
  ['Go to the {n} I am pointing at.','{a}, then go to the {n} I point at after you finish.',
   'Bring me the {m} I am pointing at.','Is the {n} I am pointing at visible?'],
  ['Approach the {n} I point at.','{a}, then approach the {n} I indicate after the move.'],
  ['Go over to the {n} that I am indicating.','{a}, then head toward the {n} I point to after the move.']],
 'controls': [
  ["Don't go to {t}.",'She told me to bring her {t}.','If I wave later, pick up {t}.',
   'Yesterday I asked you to approach {t}.','Tomorrow I will ask you to go to {t}.',
   'Is “bring me {t}” an example of a command?',
   # negation
   "Don't {a}.",'Do not {a}.','Never {a}.','Please do not pick up {t}.','You do not need to go to {t}.',
   'No need to {a}.',"Don't bring me {t}.",'Do not touch {t}.',"You shouldn't approach {t}.",
   # reported speech: someone else's words, not an order to the robot
   'He said {a}.','She asked you to go to {t}.','My friend wants you to bring {t}.','They told me you would {a}.',
   'Someone said to pick up {t}.','My brother keeps saying {a}.','The teacher asked me to grab {t}.',
   'He wanted to know if you could approach {t}.',
   # conditional, waiting and future
   'When I clap, {a}.','After I leave the room, go to {t}.','Later today you might {a}.',
   'Next week we will practice picking up {t}.','Hold on before you {a}.',
   "Wait until I say go, then approach {t}.",'If the light turns red, bring me {t}.',
   # past and narration
   'Earlier you went to {t}.','Last time you tried to {a}.','You already picked up {t} yesterday.',
   'I remember when you used to {a}.',
   # questions, hypotheticals and meta-language
   'Should you go to {t}?','What would happen if you {a}?','How do you pick up {t}?',
   'Could a robot ever {a}?','What does it mean to {a}?','How do I say "{a}" in Korean?',
   'Write a story about a robot that brings {t}.','Explain how to approach {t}.'],
  ['He mentioned going to {t}.','Wait for my signal before going to {t}.','{o}'],
  ['I was talking about picking up {t}.','Only approach {t} if I give you another signal.','{o}']],
}
# Indexes describe clause order explicitly instead of parsing generated text as its own label.
PATTERNS = {
 'interrupt': [['S','S','H'],['S','H'],['S','H']],
 'approach': [['T']*10,['T']*2,['T']*2],
 'motion': [['A','AB','ABC','ABC'],['ABC','AB'],['ABC','AB']],
 'motion_target': [['AT','AT','TA','ABT','TAB'],['AT','TA'],['AT','TA']],
 'person': [['T','T','AT','TS'],['T','AT'],['T','AT']],
 'fetch': [['F','F','F','AF','F','D'],['F','D'],['F','D']],
 'pick_place': [['P','PL','PL','AP','P','PH','PF','PAH','PL','PL'],['P','PL','PH'],['P','PL','PF']],
 'visibility': [['V','V','V','Q','Q'],['V','Q'],['V','Q']],
 'pointing': [['T','AT','F','V'],['T','AT'],['T','AT']],
 'controls': [['']*42,['']*3,['']*3],
}


# ---- v3: train-only breadth. Validation/test keep the v2 held-out frames (plus held-out chatter). ----
POLITE = ('{c}.', 'Please {c}.', '{c}, please.', 'Can you {c}?', 'Could you {c}?', 'Would you {c}?',
          'Can you please {c}?', 'Could you please {c}?', 'I need you to {c}.', 'I want you to {c}.',
          'Go ahead and {c}.', 'Nimo, {c}.', 'Hey Nimo, {c}.', 'Now {c}.', '{c} for me.', '{c} now.',
          'Do me a favour and {c}.', 'Will you {c}?', 'Okay, {c}.', 'Right, {c}.')
VERBS = {
 'T': ('go to', 'approach', 'move toward', 'move towards', 'drive over to', 'get close to', 'head for',
       'walk over to', 'come to', 'go up to', 'get near', 'head to', 'drive to', 'roll over to', 'navigate to',
       'travel to', 'go over to', 'move up to', 'make your way to', 'find your way to', 'proceed to',
       'go near', 'get closer to', 'drive up to', 'move close to', 'roll up to', 'go straight to', 'head over to'),
 'Q': ('find', 'look for', 'search for', 'locate', 'look around for', 'try to find', 'scan for', 'hunt for',
       'seek', 'track down', 'search the room for', 'look everywhere for'),
 'P': ('pick up', 'grab', 'grasp', 'take hold of', 'lift', 'take', 'collect', 'get hold of', 'pick', 'hold onto',
       'lift up', 'scoop up'),
 'F': ('bring me', 'fetch me', 'get me', 'hand me', 'give me', 'bring back', 'fetch', 'retrieve'),
}
CARRY = ('carry it to', 'take it to', 'bring it to', 'deliver it to', 'transport it to', 'move it over to')  # = fetch
PUT = ('put it on', 'place it on', 'set it down on', 'leave it on', 'drop it on', 'put it down on', 'rest it on',
       'lay it on')  # = pick + place
SEE = ('do you see {t}', 'can you see {t}', 'is {t} visible', 'is {t} in view', 'is {t} in your camera view',
       'are you able to see {t}', 'can you notice {t}', 'do you notice {t}', 'is {t} anywhere in sight')
OPEN = ('first {a}, then', '{a}, then', '{a} and then', 'start by doing this: {a}, then', 'begin with {a}, then',
        '{a}. after that,', '{a}, after that', '{a}, next', 'once you {a},', 'after you {a},', '{a}, and once done,')
CONTROLS = (
 # out-of-domain chatter (drawn from a split-specific list)
 '{o}',
 # statements that merely mention an object or a motion
 '{t} is mine.', 'I bought {t} yesterday.', 'My sister likes {t}.', '{t} looks heavy.', 'Where did you get {t}?',
 'I lost {t} last week.', 'That is {t}.', 'This is {t}.', 'I think {t} is pretty.', 'Who left {t} here?',
 'I can see {t} from my desk.', 'Robots usually {a}.', 'I like it when you {a}.', 'It is fun to {a}.',
 # conditions and waiting: not now
 'Only {a} if I say so.', 'Only go to {t} when I tell you.', 'Approach {t} only after I clap.',
 'If I raise my hand, {a}.', 'Get ready to pick up {t}, but wait for me.', 'Do not start until I say go.',
 'When the music stops, go to {t}.', 'Wait for me before you {a}.',
 # hypothetical / capability questions (unlike polite requests, these do not ask for action now)
 'Can robots {a}?', 'Is it possible for a robot to {a}?', 'Do you know how to pick up {t}?',
 'How would you {a}?', 'Why would anyone {a}?', 'In theory, could you {a}?',
)


def out_of_domain():
    when = ('today', 'tomorrow', 'this weekend', 'on monday', 'tonight', 'next week')
    texts = ['good morning', 'good night', 'hello there', 'how are you', 'thank you', 'thanks a lot',
             'nice to meet you', 'see you later', 'i love you', 'you are cute', 'what time is it', 'tell me a joke',
             'who made you', 'what is your name', 'how old are you', 'play some music', 'call my mom', 'sing a song',
             'tell me a story', 'how do you feel', 'are you a robot', 'where are you from', 'i am hungry',
             'i am tired', 'what should i cook', 'turn on the lights', 'open the window', 'lock the door',
             'what is the capital of france', 'translate hello into korean', 'read me the news']
    texts += [f'{q} {w}' for q in ('what is the weather', 'will it rain', 'what day is it', 'what do i have',
                                   'is it cold', 'any plans') for w in when]
    texts += [f'what is {n} plus {m}' for n in range(1, 21) for m in range(1, 21)]
    texts += [f'set an alarm for {n} o clock' for n in range(1, 13)] + [f'remind me in {n} minutes' for n in range(1, 61)]
    texts = sorted(set(texts))
    split = {'train': [], 'validation': [], 'test': []}
    for t in texts:  # deterministic disjoint split
        h = int(hashlib.sha256(t.encode()).hexdigest(), 16) % 10
        split['train' if h < 7 else 'validation' if h < 9 else 'test'].append(t[:1].upper() + t[1:] + '.')
    return split


OUT_OF_DOMAIN = out_of_domain()


def extend_train():
    held_out = {c: set(f[1]) | set(f[2]) for c, f in FRAMES.items()}
    def add(category, template, pattern):
        if template not in held_out[category] and template not in FRAMES[category][0]:
            FRAMES[category][0].append(template); PATTERNS[category][0].append(pattern)
    for wrap in POLITE:
        for op in 'TQP':
            for verb in VERBS[op]:
                add({'T': 'approach', 'Q': 'visibility', 'P': 'pick_place'}[op], wrap.format(c=verb + ' {t}'), op)
                if op == 'T':
                    add('person', wrap.format(c=verb + ' {p}'), 'T')
        for verb in VERBS['F']:
            add('fetch', wrap.format(c=verb + ' {t}'), 'F')
        for verb in VERBS['P']:
            for carry in CARRY:
                add('fetch', wrap.format(c=f'{verb} {{t}} and {carry} {{dest}}'), 'D')
            for put in PUT:
                add('pick_place', wrap.format(c=f'{verb} {{t}} and {put} {{dest}}'), 'PL')
        for opener in OPEN:
            for verb in VERBS['T']:
                add('motion_target', wrap.format(c=f'{opener} {verb} {{t}}'), 'AT')
            add('motion', wrap.format(c=f'{opener} {{b}}'), 'AB')
        add('motion', wrap.format(c='{a}'), 'A')
    for see in SEE:
        add('visibility', see[:1].upper() + see[1:] + '?', 'V')
    for verb in VERBS['T']:
        add('motion_target', f'{verb.capitalize()} {{t}}, then {{a}}.', 'TA')
    for text in ('Stop.', 'Freeze.', 'Stop right there.', 'Hold it.', 'Wait, stop.', 'Stop moving.', 'Halt.',
                 'Stop, I changed my mind about {t}.', 'Freeze, do not touch {t}.', 'Stop going to {t}.'):
        add('interrupt', text, 'S')
    for text in ('Stay where you are.', 'Hold still.', 'Stay put.', 'Do not move from there.', 'Keep still.'):
        add('interrupt', text, 'H')
    for text in CONTROLS:
        add('controls', text, '')


extend_train()


def say(n, rng):
    """An integer 1..999 as English words, in the spoken variants an ASR returns."""
    def below_100(v):
        return UNITS[v] if v < 20 else TENS[v // 10] + ('' if v % 10 == 0 else rng.choice((' ', '-')) + UNITS[v % 10])
    if n < 100:
        return below_100(n)
    head = rng.choice(('one', 'a')) if n // 100 == 1 else UNITS[n // 100]
    rest = n % 100
    return head + ' hundred' + ('' if not rest else rng.choice((' ', ' and ')) + below_100(rest))


def quantity(n, rng):
    return str(n) if rng.random() < .5 else say(n, rng)


def action(skill, **args):
    return {'skill':skill,'args':args}


def describe(rng, nouns):
    noun = rng.choice(nouns)
    slots = {'object':'any' if noun=='object' else noun}
    words = []
    if rng.random()<.4:
        slots['size']=rng.choice(SIZES)
        words.append(slots['size'])
    if rng.random()<.78:
        slots['color']=rng.choice(COLORS)
        words.append(slots['color'])
    words.append(noun)
    if rng.random()<.33:
        phrase=rng.choice(tuple(LOCATIONS))
        slots['position']=LOCATIONS[phrase]
        words.append(phrase)
    if rng.random()<.45:
        rel=rng.choice(RELATIONS)
        landmark=rng.choice(LANDMARKS)
        slots['relation']={'type':rel,'landmark':landmark}
        words.extend((rel,'the',landmark))
    if slots=={'object':'any'}:
        slots['position']='front'
        words.append('in front of you')
    return 'the '+' '.join(words), slots


def person(rng):
    phrase=rng.choice(tuple(LOCATIONS))
    slots={'object':'person','position':LOCATIONS[phrase]}
    text='the person '+phrase
    if rng.random()<.8:
        color=rng.choice(COLORS)
        clothing=rng.choice(('jacket','shirt','coat','sweater','vest','hat'))
        slots['clothing']={'color':color,'item':clothing}
        text+=' wearing '+('an' if color[0] in 'aeiou' else 'a')+' '+color+' '+clothing
    if rng.random()<.65:
        landmark=rng.choice(LANDMARKS)
        slots['relation']={'type':'beside','landmark':landmark}
        text+=' beside the '+landmark
    return text, slots


def motion(rng):
    """Turns, straight and lateral moves with any amount: digits or words, cm or metres."""
    r = rng.random()
    if r < .45:
        d = rng.choice(('left', 'right'))
        verb = rng.choice(('turn', 'rotate', 'pivot', 'swivel', 'spin'))
        text = verb + ' ' + rng.choice(('', 'to the ', 'to your ')) + d
        args = {'direction': d}
        if rng.random() < .8:
            deg = rng.choice((rng.randint(1, 180), rng.choice((15, 30, 45, 60, 90, 120, 180))))
            amount = quantity(deg, rng) + ' ' + rng.choice(('degrees', 'degree', 'deg'))
            text = rng.choice((text + ' ' + amount, verb + ' ' + amount + ' to the ' + d))
            args['angle_deg'] = deg
        return ' '.join(text.split()), action('turn', **args)
    lateral = r > .88
    d = rng.choice(('left', 'right')) if lateral else rng.choice(('forward', 'backward'))
    if rng.random() < .25:  # metres: "1.5 meters", "half a meter", "two meters"
        cm, spoken = rng.choice(((50, 'half a meter'), (50, 'half a metre'), (50, '0.5 meters'),
                                 *[(v * 100, quantity(v, rng) + ' ' + rng.choice(('meters', 'metres', 'meter')))
                                   for v in (1, 2, 3)],
                                 *[(int(v * 100), f'{v} meters') for v in (1.5, 2.5, 0.25, 0.75, 1.2)]))
    else:
        cm = rng.randint(1, 300)
        spoken = quantity(cm, rng) + ' ' + rng.choice(('centimeters', 'centimetres', 'cm', 'centimeter'))
    if lateral:
        verb = rng.choice(('move', 'slide', 'shift', 'strafe', 'go', 'drive'))
        text = rng.choice((f'{verb} {rng.choice(("", "to the ", "to your "))}{d} {spoken}',
                           f'{verb} {spoken} to the {d}', f'{verb} sideways to the {d} {spoken}'))
    elif d == 'backward' and rng.random() < .3:
        text = rng.choice(('back up ', 'reverse ', 'back up by ')) + spoken
    else:
        verb = rng.choice(('move', 'drive', 'roll', 'go', 'head', 'advance' if d == 'forward' else 'go'))
        word = {'forward': rng.choice(('forward', 'forwards', 'straight', 'ahead')),
                'backward': rng.choice(('backward', 'backwards', 'back'))}[d]
        text = rng.choice((f'{verb} {word} {spoken}', f'{verb} {spoken} {word}', f'{verb} {word} for {spoken}'))
    return ' '.join(text.split()), action('move', direction=d, distance_cm=cm)


def record(rng,category,split):
    si=tuple(SPLITS).index(split)
    idx=rng.randrange(len(FRAMES[category][si]))
    template=FRAMES[category][si][idx]
    pattern=PATTERNS[category][si][idx]
    vals={}; ops={}
    if '{t}' in template:
        nouns=NOUNS if category not in ('fetch','pick_place') else tuple(SCHEMA['pick_object']['object'])+('bottle','book')
        vals['t'],target=describe(rng,nouns)
    if '{p}' in template:
        vals['p'],target=person(rng)
    if category=='pointing':
        noun=rng.choice(NOUNS)
        color=rng.choice(COLORS)
        vals['n']=vals['m']=color+' '+noun
        target={'object':'any' if noun=='object' else noun,'color':color,'reference':'pointing'}
    if '{o}' in template:
        vals['o']=rng.choice(OUT_OF_DOMAIN[split])
    if '{dest}' in template:
        dest, destination=describe(rng,('tray','table','shelf','bench'))
        # A support cannot serve as its own relational landmark.
        if destination.get('relation',{}).get('landmark')==destination['object']:
            return None
        vals['dest']=dest
    for k in 'abc':
        if '{'+k+'}' in template:
            vals[k],ops[k.upper()]=motion(rng)
    plan=[]
    for op in pattern:
        if op in ops: step=ops[op]
        elif op=='H' and category=='pick_place': step=action('place_object',source='held_object',destination={'object':'here'})
        elif op=='F' and category=='pick_place': step=action('place_object',source='held_object',destination={'object':'floor'})
        elif op=='S': step=action('stop')
        elif op=='H': step=action('stay')
        elif op=='L': step=action('place_object',source='held_object',destination=destination)
        elif op in 'FD': step=action('fetch_object',target=target,destination='speaker' if op=='F' else destination)
        else:step=action({'T':'approach_object','P':'pick_object','V':'query_visible','Q':'find_object'}[op],target=target)
        plan.append(step)
    text=template.format(**vals)
    return text[:1].upper()+text[1:],plan,f'{category}.{split}.{idx}'


def normalized(text):
    return ' '.join(re.findall(r"[a-z0-9]+", text.casefold().replace('’',"'")))


def encode(value):
    return (json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n').encode()


# Common short utterances are explicitly included; no fabricated quantities.
SHORT = {
 'person':[('Go to the person in front of you.',[action('approach_object',target={'object':'person','position':'front'})])],
 'motion_target':[('Turn left and go to the blue object.',[action('turn',direction='left'),action('approach_object',target={'object':'any','color':'blue'})]),
                  ('Turned right then go green block.',[action('turn',direction='right'),action('approach_object',target={'object':'block','color':'green'})])],
 'pointing':[('Go there.',[action('approach_object',target={'reference':'deictic','object':'any'})])],
 'motion':[(t,[action(skill)]) for t,skill in [('Stop.','stop'),('Halt.','stop'),('Stop now.','stop'),('Emergency stop.','stop'),("Don't move.",'stay'),('Hold your position.','stay')]],
 'controls':[(t,[]) for t in ("He told me to stop.","Don't stop.","She said turn left.","If I wave, stop.")],
}


def reserved_texts():
    owner = ROOT/'deployment/runs/2026-12-15/slm_vnext/owner_reserved_texts.txt'
    texts = owner.read_text().splitlines()
    files = [owner]
    for path in [ROOT/'brain/data/nimo_v42_benchmark/test.jsonl',
                 ROOT/'brain/data/intent_vnext_20261215_daily/test.jsonl',
                 ROOT/'brain/data/intent_vnext_20261215_contrast_v2/test.jsonl',
                 ROOT/'brain/evaluation_reports/ordered_voice_v1/run02/test.json',
                 ROOT/'brain/evaluation_reports/ordered_voice_v1/run02/fresh_text.json']:
        rows = (map(json.loads,path.read_text().splitlines()) if path.suffix=='.jsonl'
                else json.loads(path.read_text()))
        texts.extend(r['text'] for r in rows)
        files.append(path)
    return ({hashlib.sha256(normalized(t).encode()).digest() for t in texts if t.strip()},
            {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


# ASR confusions that never turn into another valid command word (no left<->right, no number words).
SPLITS_ASR = {'forward': ('for word', 'for ward', 'four word', 'for a walk', 'for work'), 'backward': ('back word', 'back ward'),
              'forwards': ('for words',), 'approach': ('a proach', 'up roach'), 'towards': ('to words',),
              'toward': ('to ward',), 'degrees': ('the grease', 'degree s'), 'centimeters': ('centimeter is', 'senti meters')}
SOUNDS = {'turn': ('tern', 'turned'), 'right': ('write', 'rite'), 'left': ('lift', 'let'), 'go': ('goat', 'go oh'),
          'pick': ('pig', 'peek'), 'blue': ('blew',), 'red': ('read',), 'cup': ('cop',), 'ball': ('bowl',),
          'move': ('moove', 'mood'), 'grab': ('grub',), 'stop': ('stopp',)}
FILLER = ('um', 'uh', 'okay', 'so', 'hey nimo', 'nimo', 'please')
NEVER = re.compile(r"\b(not|don't|do|never|no|stop|halt)\b")


def asr(text):
    # keep decimal points ("1.5"), drop sentence punctuation
    return ' '.join(re.sub(r"(?<!\d)\.|\.(?!\d)|[^a-z0-9'.\- ]", ' ', text.casefold()).split()).upper()


def spoken_variant(rng, text):
    """standard text, article omission, clean ASR transcript, or ASR transcript with recoverable confusions.
    Confusions keep numbers, negation and the left/right/forward/backward meaning recoverable."""
    r = rng.random()
    if r < .08:
        return re.sub(r'\bthe ', '', text), 'article_omission'
    if r < .30:
        return asr(text), 'asr'
    if r < .45:
        words = asr(text).casefold().split()
        changed = False
        for i, w in enumerate(words):
            if NEVER.fullmatch(w) or rng.random() > .35:
                continue
            if w in SPLITS_ASR:
                words[i] = rng.choice(SPLITS_ASR[w]); changed = True
            elif w in SOUNDS and (w not in ('left', 'right') or rng.random() < .5):
                words[i] = rng.choice(SOUNDS[w]); changed = True
        joined = ' '.join(words)
        for pair, fused in (('and go', 'angle'), ('and go', 'ango'), ('go to', 'goto'), ('and then', 'anthem')):
            if pair in joined and rng.random() < .3:
                joined = joined.replace(pair, fused, 1); changed = True
        words = joined.split()
        if rng.random() < .4:
            words.insert(rng.randrange(len(words) + 1) if rng.random() < .3 else 0, rng.choice(FILLER)); changed = True
        if changed:
            return ' '.join(words).upper(), 'asr_noisy'
        return asr(text), 'asr'
    return text, 'standard'


def build(out):
    out.mkdir(parents=True,exist_ok=False)
    archive=out/'nimo_voice_missions_1m_v3.zip'
    rng=random.Random(SEED)
    excluded, protected_files = reserved_texts()
    seen=set()
    stats={};samples=[]
    with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=3) as z:
        for split,share in SPLITS.items():
            total=share*10000
            schedule=[k for k,w in MIX.items() for _ in range(total*w//100)]
            rng.shuffle(schedule)
            seeds={k:list(v) for k,v in SHORT.items()} if split=='train' else {}
            counts=Counter();families=Counter();skills=Counter();styles=Counter();summary=hashlib.sha256()
            with z.open(split+'.jsonl','w') as dst:
                for i,k in enumerate(schedule):
                    while True:
                        if seeds.get(k):
                            text,plan=seeds[k].pop();family=k+'.train.common'
                        else:
                            row=record(rng,k,split)
                            if row is None:continue
                            text,plan,family=row
                        style = 'common' if family.endswith('.common') else 'standard'
                        if style != 'common':
                            original=text
                            text,style=spoken_variant(rng,text)
                            if text==original:style='standard'
                        key=hashlib.sha256(normalized(text).encode()).digest()
                        if key not in seen and key not in excluded:break
                    seen.add(key)
                    datum={'id':f'{split}-{i+1:06d}','family':family,'category':k,'style':style,'text':text,'plan':plan}
                    data=encode(datum);dst.write(data);summary.update(data)
                    counts[k]+=1;styles[style]+=1;families[family]+=1;skills.update(s['skill'] for s in plan)
                    if counts[k]<=3:samples.append(datum)
            stats[split]={'rows':total,'styles':dict(styles),'categories':dict(counts),'families':dict(families),
                          'action_occurrences':dict(skills),'jsonl_sha256':summary.hexdigest()}
            print(split,total,flush=True)
        manifest={'version':'nimo.voice.mission.corpus.v3','language':'en','provenance':'synthetic templates; no recordings',
                  'seed':SEED,'protected_sources':protected_files,'excluded_normalized_reference_texts':len(excluded),'rows':len(seen),'splits':stats,'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'labels':'Ordered requested intent; [] means no immediate task. No arm availability or physical execution label. Missing quantity is unspecified. Targets are resolved at step time. Person descriptions use clothing and robot-relative position. A pointing reference requires a contemporaneous gesture. A deictic reference requires context. Fetch includes grasp, transport and delivery; place refers to the preceding held object.',
                  'limitations':'Family IDs separate outer sentence frames by split. Slot vocabulary and inner motion phrases overlap. ASR-style rows are synthetic transcriptions with scripted confusions, not recorded speech. Lateral moves and place-here/floor are intent labels; runtime support is separate. This test is synthetic, not independent human speech.'}
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'sample.jsonl').write_bytes(b''.join(map(encode,samples)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    build(parser.parse_args().output)
