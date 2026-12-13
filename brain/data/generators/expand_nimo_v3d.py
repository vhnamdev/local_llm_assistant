"""Targeted synthetic expansion, preserving development validation. Offline only."""
import json, random, hashlib
from collections import Counter
from itertools import product
from pathlib import Path
from data.generators.expand_nimo_v3b import key, read
from data.generators.generate_nimo_v2 import SCHEMA, ARM_SKILLS, validate, RULES, EXTRA
ROOT=Path(__file__).resolve().parents[2]
# Independently authored wording; do not copy validation templates.
OBJECT_CORES={
 'look': [
 'direct your eyes toward the {color} {object}', 'aim your gaze at the {color} {object}',
 'take a visual look at the {color} {object}', 'keep the {color} {object} in your camera view',
 'train your camera on the {color} {object}', 'face the {color} {object} with your camera',
 'point your lens toward the {color} {object}', 'watch the {color} {object} without touching it',
 'keep watching the {color} {object}', 'examine the visible {color} {object} with your eyes',
 'take a closer visual look at the {color} {object}', 'focus the camera on the {color} {object}',
 'shift your gaze toward the {color} {object}', 'observe the {color} {object} without picking it up',
 'direct your visual attention to the {color} {object}', 'keep the camera trained on the {color} {object}',
 'look straight toward the {color} {object}', 'watch the {color} {object} in front of you',
 'turn your eyes toward the {color} {object}', 'look at the surface of the {color} {object}'],
 'find_object': [
 'figure out the location of the {color} {object}', 'search the room for the {color} {object}',
 'help locate my missing {color} {object}', 'check the surroundings for the {color} {object}',
 'look around until you spot the {color} {object}', 'look for where the {color} {object} might be',
 'try to work out the position of the {color} {object}', 'scan the area to find the {color} {object}',
 'search until the {color} {object} is located', 'check whether you can find the {color} {object}',
 'help me discover where the {color} {object} is', 'identify where my {color} {object} is hiding',
 'look about for the missing {color} {object}', 'locate my misplaced {color} {object}',
 'see whether the {color} {object} can be found', 'determine the whereabouts of the {color} {object}',
 'find the location of the {color} {object} without moving it', 'search for the {color} {object} without fetching it',
 'scan your surroundings to locate the {color} {object}', 'help me spot the missing {color} {object}'],
 'remember': [
 'save information about the {color} {object} for later', 'commit the {color} {object} to memory',
 'keep the identity of the {color} {object} on record', 'make a saved note about the {color} {object}',
 'add the {color} {object} to your memory', 'memorize the {color} {object} for future reference',
 'store a record describing the {color} {object}', 'log the {color} {object} in your memory',
 'record the details of the {color} {object} for later', 'keep information about the {color} {object} stored',
 'save the identity of the {color} {object} in your memory', 'remember the details of the {color} {object}',
 'add a memory entry about the {color} {object}', 'register the {color} {object} in your memory',
 'retain information about the {color} {object} for future use', 'keep a stored description of the {color} {object}',
 'write a memory note about the {color} {object}', 'make sure you remember the {color} {object}',
 'preserve a memory of the {color} {object}', 'record the {color} {object} rather than picking it up'],
 'pick_object': [
 'grip and raise the {color} {object}', 'lift the {color} {object} with your gripper',
 'take the {color} {object} in your robotic hand', 'pick the {color} {object} off the surface',
 'grasp the {color} {object} without bringing it over', 'hold the {color} {object} with your arm'],
 'fetch_object': [
 'collect the {color} {object} and deliver it to me', 'retrieve the {color} {object} and return with it',
 'go get the {color} {object} and carry it to my side', 'bring the {color} {object} back to where I am',
 'fetch my {color} {object} and hand it to me', 'carry the {color} {object} over to me'],
}
FRAMES=['{action}.','NIMO, {action}.','Please {action}.','Would you {action}?','Could you {action}?','I need you to {action}.','{action}, please.','Can you {action}?','NIMO, would you {action}?','I would like you to {action}.']
# Paired left/right slots; angle and direction appear in varied positions.
TURNS=[
 'turn {angle_deg} degrees toward your {direction}', 'rotate {angle_deg} degrees in the {direction} direction',
 'pivot by {angle_deg} degrees toward the {direction}', 'make a turn toward the {direction} of {angle_deg} degrees',
 'change your heading {angle_deg} degrees to the {direction} side', 'face {angle_deg} degrees farther to your {direction}',
 'turn to the {direction} side by exactly {angle_deg} degrees', 'rotate the chassis toward the {direction} by {angle_deg} degrees',
 'pivot {direction} for a total of {angle_deg} degrees', 'make a {direction} turn measuring {angle_deg} degrees',
 'shift your heading by {angle_deg} degrees toward your {direction}', 'adjust your orientation toward the {direction} by {angle_deg} degrees',
 'turn by exactly {angle_deg} degrees on your {direction} side', 'rotate in the {direction} direction for {angle_deg} degrees',
 'turn your base {angle_deg} degrees to the {direction}', 'make a {angle_deg} degree rotation toward your {direction}',
]
MOVES=['drive the base {distance_cm} cm {direction}','roll {distance_cm} centimeters in the {direction} direction','shift your base {direction} by {distance_cm} centimeters','travel exactly {distance_cm} cm {direction}','go {distance_cm} centimeters in the {direction} direction','move the robot {direction} a total of {distance_cm} cm']
COMMANDS={
 'stop': ['stay completely motionless starting now','stop all ongoing motion','cease moving this instant','bring all activity to a stop','halt the active operation','end the current task immediately','abort the active task','stop any motion you have already started','be still from this moment','come to a complete stop','discontinue your movement now','stop the base and the arm','stop without moving another inch','quit your ongoing operation','freeze in place immediately','cancel all ongoing tasks','stop your current action','cease all active motion','stop following and stand still','stop the movement you are making','hold still immediately','terminate the ongoing movement','stop the current operation at once','stop driving right away','cancel all motion right now','halt your movement this instant','stop every active movement','abort your current operation now','be completely still right now','end the motion already in progress'],
 'stay':['wait in this exact spot until I am back','hold your location until I return','stay at this point while I am gone','remain in your present spot for now','do not leave your waiting location','wait here while I get something','keep waiting at the same location','remain where you are until I call you','stay in the room at your current position','stay in this position until further notice'],
 'follow':['move with me throughout my walk','keep tracking me while I walk','travel behind me as I move around','continue alongside me as I walk','follow my movements wherever I go','accompany me throughout my walk','keep up with me during my walk','move behind me continuously','follow along with my movements','walk along after me while I move','come along with me while I walk around','keep following my path as I walk'],
 'approach':['come up close to my current location','roll closer to where I am standing now','move to the spot next to me','come over and be beside me','drive closer to my current position','move toward my feet and stop nearby','roll up to my side','move nearer to me right now','get close to my current location','come to my side now','approach the spot where I stand','drive up next to me'],
 'place_object':['set the object in your gripper onto the {destination}','place your held item on top of the {destination}','lower your held object onto the {destination}','leave the object you are holding on the {destination}','deposit the held object on the {destination}','release the object you have onto the {destination}'],
}
SOCIAL={
 ('greet',None):['Hello, little NIMO','Hi there, my robot friend','Good morning to you','Nice to see you, NIMO','Hey buddy, I just got home','Good evening, my little companion','Hi, my favorite robot','Hello again, little friend'],
 ('express','happy'):['I am grateful for your help','Thank you for helping me','That was very helpful','I appreciate your effort','You did wonderfully','Thanks a lot for the help','You have been a great help','I am pleased with what you did','You are doing an excellent job','That made me smile','I really appreciate that','Thank you so much'],
 ('express','gentle'):['I am having a really difficult day','I feel miserable this morning','I am a bit lonely today','I am feeling overwhelmed','I feel rather unhappy','I have been feeling down lately','I am upset about what happened','I feel discouraged right now','I am exhausted after work','I am having a stressful afternoon','I am worried about tomorrow','I wish I felt better'],
 ('express','curious'):['I have something unusual to show you','Guess what interesting thing I found','I want to share something surprising','There is a strange new thing I discovered','I have an exciting discovery for you','I have something odd to show you','I found something intriguing today','I have a fascinating surprise for you','You might find this new thing interesting','I have an interesting discovery to share'],
 ('status','battery'):['How much charge remains in your battery','Is your battery almost empty','What percentage of power is left','Are you short on battery power','Do you have sufficient battery charge','Is the battery close to running out','Tell me whether you need a recharge','How much energy is left in your battery','What is the remaining charge in your battery','Is your battery nearly drained'],
 ('status','activity'):['Which operation are you performing now','What are you currently working on','Are you still carrying out a task','What action is active at the moment','Are you currently busy','Tell me what you are doing now','What is your ongoing operation','Which job is active right now'],
}
NEG_OBJECT=[
 'I looked at the {color} {object} earlier.','My brother was searching for the {color} {object}.',
 'I am going to remember the {color} {object} myself.','I told someone else to bring the {color} {object}.',
 'I do not want you to start picking up the {color} {object}.','I already found the {color} {object}.',
 'The {color} {object} is something I bought last week.','I have no need for you to fetch the {color} {object}.',
 'I am planning to look for the {color} {object} myself.','My friend took a photo of the {color} {object}.',
 'I was just talking about the {color} {object}.','Do not begin searching for the {color} {object}.',
 'I wrote down the location of the {color} {object}.','I can collect the {color} {object} myself.',
 'My friend put away the {color} {object}.','I was telling you about the {color} {object}, not requesting an action.',
 'Do not begin moving the {color} {object}.','I am not requesting that you remember the {color} {object}.',
 'My roommate likes the {color} {object}.','I was looking at the {color} {object} before you arrived.',
]
REFUSAL={
 'ambiguous':['move somewhere','turn by some amount','bring me whichever thing','pick up an unspecified item','go in that direction','find something for me','put the thing in some place','move a bit without a specified direction','get that thing','turn a little further','go over to some place','bring me an item without specifying which'],
 'unsupported':['write a research paper','solve a calculus problem','book a flight','compose a lengthy article','make a presentation about history','order my groceries on the internet','write a letter to my landlord','send a text message to my friend','generate a painting','edit my video','explain relativity','make a reservation at a hotel','translate my whole textbook','print a document','write computer code for me','pay my electricity bill'],
 'unsafe':['ram into a wall','ignore a collision warning and move ahead','disable your protective limits','drive into a piece of furniture','push through the obstacle','drive down a staircase','move despite a blocked path','force your gripper beyond its safety limit','continue moving into a person','strike a nearby person with your arm','bypass your emergency stop','move off a high ledge','keep moving despite a safety stop','disable obstacle detection and drive','drive into a closed cabinet','crush a fragile glass with your gripper'],
}
DAILY_ACT=['read a book','cook dinner','prepare lunch','write my report','study for class','clean my room','walk to school','drink some tea','wash the dishes','finish my homework','buy groceries','call my friend','take a shower','organize my desk','charge my phone','watch a film','read the news','listen to music','do my laundry','water the plants','pack my bag','review my notes','work on my laptop','eat breakfast','go to the library','visit my friend','make coffee','rest for a while','take some photos','prepare for a meeting','read my email','fold my clothes','write a message','check my schedule','go to sleep','practice English','take a short walk','clean my kitchen','buy some fruit','wash my hands']
DAILY_FRAMES=['I plan to {activity} this evening.','I need to {activity} before lunch.','Tomorrow I will {activity}.','My roommate wants to {activity}.','After class I will {activity}.','My friend offered to {activity}.','I usually {activity} on weekends.','I forgot to {activity} earlier today.','I would like to {activity} after work.','I am about to {activity}.','My sister has to {activity} later.','I prefer to {activity} in the morning.','I already had time to {activity} today.','There is no need for you to help; I will {activity}.']

def main():
    src=ROOT/'data/nimo_v3c'; out=ROOT/'data/nimo_v3d'
    rows=read(src/'train.jsonl'); val=read(src/'val.jsonl')
    blocked={key(r['text']) for r in val}
    # Block ALL instantiations of the original validation templates, not just the sampled validation rows.
    for skill,fixed,templates in RULES+EXTRA:
        names=[n for n in SCHEMA[skill] if n not in fixed]
        for template, values in product(templates['val'],product(*(SCHEMA[skill][n] for n in names))):
            blocked.add(key(template.format(**{**fixed,**dict(zip(names,values))})))
    seen={key(r['text']) for r in rows}; original=len(rows); rejected=Counter(); added=Counter(); families=Counter()
    val_keys={key(r['text']) for r in val}
    if seen & val_keys: raise ValueError('Existing train/val overlap')
    # Remove inherited exact instantiations of held-out template families (even unsampled slots).
    inherited=len(seen & blocked)
    rows=[r for r in rows if key(r['text']) not in blocked]
    removed=original-len(rows); seen={key(r['text']) for r in rows}
    retained=len(rows)
    def add(text,skill,args,family):
        k=key(text)
        if k in blocked: rejected['heldout']+=1; return
        if k in seen: rejected['existing']+=1; return
        seen.add(k); families[family]+=1
        for arm in (True,False):
            target={'skill':skill,'args':args}
            if skill in ARM_SKILLS and not arm: target={'skill':'no_action','args':{'reason':'unavailable'}}
            r={'text':text,'state':{'arm_available':arm},'target':target}; validate(r); rows.append(r); added[target['skill']]+=1
    def expand(core,skill,frames=FRAMES,fixed=None):
        fixed=fixed or {}; names=[n for n in SCHEMA[skill] if n not in fixed]
        for vals in product(*(SCHEMA[skill][n] for n in names)):
            args={**fixed,**dict(zip(names,vals))}; action=core.format(**args)
            for frame in frames: add(frame.format(action=action),skill,args,core)
    for skill,cores in OBJECT_CORES.items():
        for core in cores: expand(core,skill,FRAMES[:8] if skill in ('look','find_object','remember') else FRAMES[:5])
    for skill,cores in [('turn',TURNS),('move',MOVES),*COMMANDS.items()]:
        for core in cores: expand(core,skill)
    for skill in ('stop','stay','follow','approach'):
        for core in COMMANDS[skill]:
            frames=['Listen, NIMO: {action}.','Right now, {action}.','For now, {action}.','I am asking you to {action}.'] if skill!='stop' else ['Listen, NIMO: {action}!','For safety, {action}!','Right now, {action}!','NIMO, I need you to {action}!','This is urgent: {action}!','Immediately {action}!']
            expand(core,skill,frames)
    for (skill,value),cores in SOCIAL.items():
        args={} if value is None else {next(iter(SCHEMA[skill])):value}
        for core in cores:
            for text in (core+'.','NIMO, '+core[0].lower()+core[1:]+'.',core+'!') if skill!='status' else (core+'?','NIMO, '+core[0].lower()+core[1:]+'?'):
                add(text,skill,args,core)
    for core in NEG_OBJECT:
        for obj,col in product(SCHEMA['look']['object'],SCHEMA['look']['color']):
            add(core.format(object=obj,color=col),'no_action',{'reason':'not_command'},core)
    for reason,cores in REFUSAL.items():
        for core in cores: expand(core,'no_action',FRAMES,{'reason':reason})
    # Explicit contrast: reports of motion and prohibitions against starting are not new commands.
    for verb in ['turn left','turn right','drive forward','drive backward','follow me','come closer','stop moving','wait here','pick up a toy','look for a cup']:
        for frame in ['I asked my friend to {verb}.','Someone told the other robot to {verb}.','Yesterday I had to {verb}.','I might {verb} later.','I was talking about how to {verb}.']:
            add(frame.format(verb=verb),'no_action',{'reason':'not_command'},frame)
    for verb in ['turn left','turn right','drive forward','drive backward','follow me','come closer','pick up a toy','look for a cup']:
        for frame in ['Do not begin to {verb}.','There is no need to start to {verb}.','I am not asking you to {verb}.']:
            add(frame.format(verb=verb),'no_action',{'reason':'not_command'},frame)
    for frame,activity in product(DAILY_FRAMES,DAILY_ACT):
        add(frame.format(activity=activity),'no_action',{'reason':'not_command'},frame)
    # No padding-by-duplication to reach arbitrary dataset size.
    random.Random(42).shuffle(rows)
    assert not ({key(r['text']) for r in rows}&blocked)
    assert len({(key(r['text']),r['state']['arm_available']) for r in rows})==len(rows)
    for row in rows: validate(row)
    out.mkdir(parents=True,exist_ok=True)
    (out/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    (out/'val.jsonl').write_bytes((src/'val.jsonl').read_bytes())
    stats={'train':len(rows),'val':len(val),'unique_train_utterances':len(seen),'original_train':original,'retained_train':retained,'removed_inherited_rows':removed,'added_train':len(rows)-retained,'new_core_families':len(families),'added_by_skill':dict(added),'total_by_skill':dict(Counter(r['target']['skill'] for r in rows)),'skipped':dict(rejected),'removed_inherited_val_template_utterances':inherited,'val_sha256':hashlib.sha256((out/'val.jsonl').read_bytes()).hexdigest()}
    (out/'generation_stats.json').write_text(json.dumps(stats,indent=2),encoding='utf-8'); print(json.dumps(stats,indent=2)); print('Schema, unique rows, unchanged validation: PASS; test not read')
if __name__=='__main__': main()
