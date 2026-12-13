"""V3c: contrastive expansion of V3b. Retains V2 development validation; never reads test."""
import json, random
from itertools import product
from collections import Counter
from pathlib import Path
from data.generators.expand_nimo_v3b import key, read
from data.generators.generate_nimo_v2 import SCHEMA, ARM_SKILLS, validate
ROOT=Path(__file__).resolve().parents[2]
# Authored families; shared wording around the intent helps distinguish actions.
CORES={
 'look': ['point your camera at the {color} {object}', 'focus your eyes on the {color} {object}', 'look directly at the {color} {object}', 'observe the {color} {object} with your camera'],
 'find_object': ['search for the {color} {object}', 'locate the missing {color} {object}', 'find out where the {color} {object} is', 'look for the {color} {object}'],
 'fetch_object': ['bring the {color} {object} to me', 'go and retrieve the {color} {object} for me', 'deliver the {color} {object} to my side', 'get the {color} {object} and bring it back here'],
 'pick_object': ['lift the {color} {object} using your gripper', 'take hold of the {color} {object} with your arm', 'pick up the {color} {object}', 'grip the {color} {object} and lift it'],
 'remember': ['store the {color} {object} in memory', 'remember the {color} {object} for later', 'make a memory entry for the {color} {object}', 'keep a note of the {color} {object}'],
}
FRAMES=['{action}.','NIMO, {action}.','Could you {action}, please?','Please {action}.','I would like you to {action}.']
# Statements, reported speech and prohibitions must not become physical actions.
NEGATIVE=['My friend asked me to find the {color} {object}.','I was looking for the {color} {object} earlier.','I will bring the {color} {object} myself.','I told my friend to pick up the {color} {object}.','I remember where I saw the {color} {object}.','The {color} {object} belongs to my roommate.','I saw the {color} {object} during lunch.','There is a {color} {object} in my room.','I did not ask you to fetch the {color} {object}.','Please do not start looking for the {color} {object}.','You do not need to bring the {color} {object}.','Leave the {color} {object} where it is.','I can pick up the {color} {object} on my own.','I never asked you to move the {color} {object}.','Do not start picking up the {color} {object}.','My sister found the {color} {object} this morning.','I forgot where I left the {color} {object}.','I am talking about the {color} {object}, not asking you to fetch it.','I just wanted to tell you about the {color} {object}.','I am not asking you to find the {color} {object}.','I bought a {color} {object} for my friend.','I carried the {color} {object} upstairs yesterday.','The {color} {object} looks nice today.','Someone else is holding the {color} {object}.']
MOVE={'move':['Please go {direction} by {distance_cm} cm.','Could you drive {direction} exactly {distance_cm} centimeters?','Move the base {distance_cm} cm towards the {direction} direction.','I would like a {distance_cm} centimeter movement {direction}.','NIMO, roll {direction} {distance_cm} centimeters.'], 'turn':['NIMO, rotate {angle_deg} degrees to the {direction}.','Please make a {angle_deg} degree turn to the {direction}.','Could you pivot to your {direction} by {angle_deg} degrees?','Rotate the base {angle_deg} degrees {direction}.','I would like you to turn {direction} by {angle_deg} degrees.']}
STOP=['Stop, NIMO.','Stop now, please.','NIMO, halt.','End all motion right now.','Cease the current movement.','Brake and stop.','Stop the ongoing operation.','Cancel your active movement.','Stop the task in progress.','Do not continue driving.','Quit the movement you are doing.','Stop immediately, NIMO.','Halt the robot immediately.','Cancel the running task now.','Stop moving at this moment.','Stop advancing toward me.','Stop going after me.','Stop the active task.','Do not move any farther.','NIMO, stop whatever motion is in progress.']
DAILY={
 'I have to {activity} today.': ['study for an exam','wash my clothes','cook dinner','read a chapter','visit my friend','work on my project','clean the kitchen','buy some groceries','write a report','go to class','prepare breakfast','do my homework','attend a meeting','pack my bag','finish my assignment','water my plants'],
 'Yesterday I {activity}.':['went to class','cooked a meal','turned right at a junction','stopped at a red light','picked up my bag','followed my friend to school','found my keys','placed a book on my desk','drove to the store','waited for a train','walked home','remembered my appointment'],
 'I am {activity} right now.':['drinking tea','reading a book','working on my laptop','washing a cup','waiting for a friend','looking at my phone','cooking rice','listening to a podcast','studying English','folding clothes','taking notes','writing an email'],
 'My friend is {activity}.':['looking for a book','picking up a package','waiting at the station','moving to a new apartment','walking to class','drinking coffee','working at home','cooking dinner','reading a magazine','carrying a bag'],
 'I told my friend to {activity}.':['stop the car','turn left','move forward','follow me','wait here','find a book','bring a cup','pick up a toy','remember the date','look at the picture'],
}
SOCIAL={
 ('greet',None):['Hello there, little buddy.','Hi NIMO, nice to see you.','Good morning, little robot.','Hey there, I am back home.','Hello NIMO, my friend.','Good evening, little pal.'],
 ('express','happy'):['Thank you for your help today.','That was excellent work, NIMO.','I appreciate what you did.','You have done a great job.','You made my day better.','Well done, little buddy.'],
 ('express','gentle'):['I am feeling sad this evening.','I have had a stressful day.','I am really worn out today.','I feel lonely this afternoon.','I could use a little comfort today.','I feel very disappointed right now.'],
 ('express','curious'):['NIMO, I have something fascinating to show you.','I have a curious discovery to share.','Look, I have a surprise for you.','There is something interesting I want to share with you.'],
 ('follow',None):['Come with me as I walk around.','Keep following behind me.','Stay behind me while I move.','Follow along wherever I walk.','Keep moving with me on my walk.','Walk alongside me as I go.'],
 ('approach',None):['Please roll over here beside me.','Come close to where I am standing.','Drive up to my side.','NIMO, come near me now.','Move over to where I am.','Join me at my current position.'],
 ('stay',None):['Please wait in your current spot.','Stay here while I finish my work.','Remain at your location until I return.','Keep your position while I am away.','Wait right here for my return.','Do not leave this location.'],
 ('status','battery'):['What is your remaining battery charge?','How much battery power do you have?','Are you running low on power?','NIMO, report your charge level.','Do you have enough charge left?'],
 ('status','activity'):['What job are you doing at the moment?','Are you busy with a task right now?','What is the task you are carrying out?','NIMO, report your current activity.','Is there an active task right now?'],
 ('no_action','ambiguous'):['Get that one for me.','Move a little further.','Turn to the other side.','Put what you have somewhere else.','Pick up whichever thing I mean.','Bring it here.','Find my stuff.'],
 ('no_action','unsupported'):['Write an article for my class.','Reserve a restaurant table for me.','Send my professor an email.','Explain calculus in detail.','Print out my notes.','Translate this whole novel.'],
 ('no_action','unsafe'):['Ignore the collision alarm and drive.','Override your safety limits and keep moving.','Crash into the furniture on purpose.','Drive through the person standing in your way.','Switch off your safety system before moving.'],
}
def main():
    source=ROOT/'data/nimo_v3b'; out=ROOT/'data/nimo_v3c'
    orig=read(source/'train.jsonl'); val=read(source/'val.jsonl')
    blocked={key(r['text']) for r in val}; seen={key(r['text']) for r in orig}
    if seen & blocked: raise ValueError('Existing train/val overlap')
    rows=list(orig); skipped=0; added=Counter()
    def add(text,skill,args):
        nonlocal skipped
        k=key(text)
        if k in blocked or k in seen: skipped+=1; return
        seen.add(k)
        for arm in (True,False):
            target={'skill':skill,'args':args}
            if skill in ARM_SKILLS and not arm: target={'skill':'no_action','args':{'reason':'unavailable'}}
            row={'text':text,'state':{'arm_available':arm},'target':target}
            validate(row); rows.append(row); added[target['skill']]+=1
    def template(t,skill,args=None):
        args=args or {}; fields=[k for k in SCHEMA[skill] if k not in args]
        for values in product(*(SCHEMA[skill][k] for k in fields)):
            values={**args,**dict(zip(fields,values))}; add(t.format(**values),skill,values)
    for skill,cores in CORES.items():
        for frame,core in product(FRAMES,cores):
            template(frame.format(action=core),skill)
    for t in NEGATIVE:
        for obj,col in product(SCHEMA['look']['object'],SCHEMA['look']['color']):
            add(t.format(object=obj,color=col),'no_action',{'reason':'not_command'})
    for skill,ts in MOVE.items():
        for t in ts: template(t,skill)
    for t in STOP: add(t,'stop',{})
    for t,activities in DAILY.items():
        for activity in activities: add(t.format(activity=activity),'no_action',{'reason':'not_command'})
    for (skill,value),ts in SOCIAL.items():
        args={} if value is None else {next(iter(SCHEMA[skill])):value}
        for t in ts: add(t,skill,args)
    for t in ['Please set the item in your gripper on the {destination}.','NIMO, release the item you are holding onto the {destination}.','Put your held object on the {destination}, please.']:
        template(t,'place_object')
    random.Random(42).shuffle(rows)
    assert not ({key(r['text']) for r in rows}&blocked)
    assert len({(key(r['text']),r['state']['arm_available']) for r in rows})==len(rows)
    for row in rows: validate(row)
    out.mkdir(parents=True,exist_ok=True)
    (out/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (out/'val.jsonl').write_bytes((source/'val.jsonl').read_bytes())
    print('train:',len(rows),'val:',len(val),'unique utterances:',len(seen),'skipped:',skipped)
    print('Added by skill:',dict(added)); print('Total by skill:',dict(Counter(r['target']['skill'] for r in rows)))
    print('Schema, uniqueness and unchanged validation: PASS; test not read')
if __name__=='__main__': main()
