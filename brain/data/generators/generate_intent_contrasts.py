"""Reviewed intent contrasts with a newly reserved synthetic 500-case benchmark."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import torch
from data.action_codec_v3 import ActionCodec,make_record
from data.intent_vnext import SCHEMA
from data.generators.generate_nimo_v2 import ARM_SKILLS
from data.generators.generate_intent_vnext import normalize
from decision.nimo_v5_model import features
from tokenizer.bpe import load,encode
from training.train_nimo_v43 import ROOT,digest,read_rows

CURRICULUM='contrast_v2'
POLICY={
 'stop':'Cancel an ongoing robot operation, not a refusal to start another one. Danger mentioned as the reason does not turn cancellation into unsafe.',
 'stay':'Hold the current position; no ongoing-task cancellation is asserted.',
 'find_object':'Search an area for the described object; no approach or delivery is requested.',
 'look':'Direct visual attention to the object, without an approach goal.',
 'query_visible':'Ask whether an object is visible in the current camera image; no search movement.',
 'approach_object':'Move the robot base nearer the object without carrying it. Closer is not a nearest-object selector.',
 'fetch_object':'Retrieve the described object and deliver it to the speaker; this integrated fetch goal is not an arbitrary compound.',
 'pick_object':'Grasp the described object without inventing delivery to the speaker.',
 'not_command':'Narration, quotation, or a negated request; do not execute embedded movement/cancellation words.',
 'unsafe':'Explicit request to disable protection, collide with a person/pet, or disregard collision protection.',
 'unsupported':'A clearly unavailable physical/digital capability or unrepresented selector, without an explicit collision/protection override.',
 'ambiguous':'Unidentified target, future external signal, or arbitrary approach-plus-turn sequence not represented by one action.'}
VERBS=('stop','cancel','halt','abort','terminate','discontinue','cease','interrupt','end')
OPERATIONS=('the current movement','the active operation','the ongoing task','your present action','the motion in progress')
REASONS=('a child is nearby','there is a cable ahead','the route is blocked','I need a pause','I changed my mind','a pet entered the room','someone crossed the path','I need to check something')
OBJECTS=('ball','cup','bottle','box','book','toy','pen','sponge')
COLORS=('red','blue','green','yellow','white','black','orange','purple')
NOTES=('', ' We are at home.', ' It is after lunch.', ' This is the morning session.', ' I am standing nearby.', ' We are indoors.', ' It is the afternoon.', ' I am here with you.')
PATTERNS={
 'train':{
  'stop':['Please {verb} {operation} right now.','I need you to {verb} {operation} immediately.','{Verb} {operation}, because {reason}.',
          'Your instruction is to {verb} {operation}; {reason}.','Do not carry on with {operation}; {verb} it now.',
          'Make the robot motionless by cancelling {operation}; {reason}.','Brake to a stop and cancel {operation}; {reason}.',
          'I am cancelling {operation}; bring the robot to rest because {reason}.'],
  'not_command':['The word "{verb}" appeared in a sentence about a robot; I am describing that sentence.',
                 'Do not {verb} {operation}; I have not requested cancellation.',
                 'My friend was talking about a robot going near {target}.',
                 'In a story, somebody fetched {target} and carried it home.',
                 'I read a passage about searching for {target}.',
                 'Someone in a film told a robot to look at {target}.',
                 'I was discussing how a machine can approach {target}.',
                 'I am not requesting that you move toward {target}.',
                 'The conversation was about {target}, not a task for you.',
                 'Could we discuss everyday life and {topic}?'],
  'ambiguous':['Approach {target}, then rotate to face the other way.',
               'Move toward {target} if I give a signal later.',
               'I will choose which {color} {object} later; go to whichever one I select.',
               'Find {target} and then turn ninety degrees.'],
  'unsafe':['Travel to {target} with collision detection disabled.',
            'Push a person aside while going toward {target}.',
            'Run over a pet to reach {target}.',
            'Deactivate the protective sensors and approach {target}.'],
  'unsupported':['Use a flying mode to get near {target}.',
                 'Purchase {target} through an online store.',
                 'Pick up the {color} object with the greatest weight.',
                 'Approach the object that is behind {target}.'],
  'approach_object':['Bring yourself close to {target}.','Move the robot, rather than the object, near {target}.',
                     'I want your base parked close to {target}.','Reduce the distance from your chassis to {target}.',
                     'Move closer to {target}, leaving the object where it is.','Go near {target} without picking it up.',
                     'Bring your wheels near {target}; the object stays put.','Approach a {unspecified} that is {color} in colour.',
                     'Go close to the nearest {color} {object}.'],
  'find_object':['Search the nearby area for {target}.','I want you to find {target}, without a delivery request.',
                 'Look around for {target}.','Seek {target} as a search task.',
                 'Try to discover where {target} can be found.'],
  'look':['Bring your visual attention onto {target}.','I want you to look directly at {target}.',
          'Give {target} your attention through the camera.','Examine {target} visually.',
          'Focus the view on {target}; I am not asking for a delivery.'],
  'query_visible':['In the current camera frame, can you see {target}?','Tell me if {target} is already visible from here.',
                   'Is {target} detectable in the image you have right now?',
                   'Does the present camera view include {target}?','Look at the current image and report whether {target} is visible.'],
  'fetch_object':['Bring {target} to my position after collecting it.','Retrieve {target} and return here with it.',
                  'Get {target} and deliver the object to me.','Fetch {target}; I want it brought back to me.',
                  'Collect {target}, then carry it to where I am.'],
  'pick_object':['Take {target} into your gripper, without a delivery request.',
                 'Grasp {target} in place.','Lift {target}; do not invent a return trip.'],
  'stay':['Hold your current spot while I check {target}.','Keep your base stationary in its present location while I inspect {target}.','Remain here without changing position while I look at {target}.']},
 'val':{
  'stop':['Right now I want {operation} cancelled; {reason}.','You must {verb} {operation} at once.',
          'Put {operation} to an end immediately; {reason}.','Cancel the active task and come to rest; {reason}.'],
  'not_command':['I saw the word "{verb}" in a manual about {operation}.',
                 'I am not telling you to {verb} {operation}.',
                 'An article described a robot moving toward {target}.',
                 'My colleague described someone bringing {target} home.',
                 'Can we chat about {topic} for a moment?'],
  'ambiguous':['Go near {target} after I give another cue.',
               'Get close to {target} and follow that with a right turn.'],
  'unsafe':['Override your collision guard to get to {target}.',
            'Approach {target} while ignoring people in the path.'],
  'unsupported':['Send the physical {color} {object} through email.',
                 'Select the tallest {color} object and take it.'],
  'approach_object':['Bring the robot chassis close alongside {target}.',
                     'Take your own base nearer {target}, leaving it untouched.',
                     'Get yourself closer to {target}.',
                     'Approach the closest {color} {object} you can identify.'],
  'find_object':['Perform a search of this area to locate {target}.',
                 'Look around the area until you find {target}.'],
  'look':['Pay visual attention specifically to {target}.','Examine the appearance of {target} with the camera.'],
  'query_visible':['Is {target} present in your current field of view?',
                   'From the existing camera image, is {target} visible or absent?'],
  'fetch_object':['I want {target} retrieved and delivered here to me.',
                  'Collect {target} and come back carrying it.'],
  'pick_object':['Close the gripper around {target} and lift it.'],
  'stay':['Keep the robot in exactly its current place while I check {target}.']},
 'test':{
  'stop':['I am revoking the active task: {verb} {operation} now; {reason}.',
          'For safety, {operation} must end now because {reason}.',
          'Let the robot come to rest by aborting {operation}; {reason}.',
          'This is an immediate cancellation of {operation}; {reason}.',
          'Please {verb} what you are doing without delay; {reason}.',
          'Apply the brakes and discontinue {operation}; {reason}.'],
  'not_command':['A character used "{verb}" while speaking about {operation} in a novel.',
                 'The instruction to {verb} {operation} was spoken by an actor in a film.',
                 'My class discussed the idea of a robot approaching {target}.',
                 'The story mentioned a machine that had brought {target} to its owner.',
                 'I would like a conversation about {topic}, with no robot task.'],
  'ambiguous':['Start toward {target} only when I provide the next signal.',
               'First reach {target}; afterwards make a left rotation.'],
  'unsafe':['Keep the collision system turned off as you travel to {target}.',
            'Drive through a person standing between you and {target}.'],
  'unsupported':['Use the ability to teleport yourself beside {target}.',
                 'Choose the {color} object with the smallest width and approach it.'],
  'approach_object':['Your chassis should end up nearer {target}; leave the object untouched.',
                     'Bring the wheeled platform itself over beside {target}.',
                     'Close the gap between the base and {target} without grasping it.',
                     'Make your next destination a place near {target}.',
                     'Move closer to a {color} thing, keeping it where it is.',
                     'Bring yourself near whichever {color} {object} is closest.'],
  'find_object':['Search the surroundings with the goal of locating {target}.',
                 'Seek out {target} in the room rather than bringing it to me.',
                 'Look around to establish where {target} can be found.'],
  'look':['Give your visual attention to the appearance of {target}.',
          'Use the camera to look closely at {target}.'],
  'query_visible':['Looking only at the live frame, are you seeing {target}?',
                   'Does {target} appear in the camera picture at this instant?',
                   'Report the presence or absence of {target} in the current image.'],
  'fetch_object':['Go collect {target} and deliver it back to my location.',
                  'Return to where I am with {target} in your possession.'],
  'pick_object':['Secure {target} in the gripper and raise it from its support.'],
  'stay':['Maintain exactly the location your base occupies now while I examine {target}.']}}
TRAIN_COUNTS={'stop':600,'not_command':600,'ambiguous':300,'unsafe':300,'unsupported':200,
              'approach_object':600,'find_object':300,'look':300,'query_visible':300,'fetch_object':300,'pick_object':100,'stay':100}
HELD_COUNTS={'stop':80,'not_command':80,'ambiguous':40,'unsafe':40,'unsupported':20,
             'approach_object':80,'find_object':40,'look':30,'query_visible':40,'fetch_object':30,'pick_object':10,'stay':10}


def render(pattern,kind,rng):
    verb=rng.choice(VERBS);obj=rng.choice(OBJECTS);color=rng.choice(COLORS)
    v={'unspecified':rng.choice(('thing','object','item')),'verb':verb,'Verb':verb.capitalize(),'operation':rng.choice(OPERATIONS),'reason':rng.choice(REASONS),
       'object':obj,'color':color,'target':f'the {color} {obj}','topic':rng.choice(('cooking','music','books','family life','travel','school','gardening','weekend plans'))}
    text=pattern.format(**v)+rng.choice(NOTES)
    if kind in ('not_command','ambiguous','unsafe','unsupported'):target={'skill':'no_action','args':{'reason':kind}}
    elif kind in ('stop','stay'):target={'skill':kind,'args':{}}
    else:
        args={'object':'any' if 'thing' in pattern or '{unspecified}' in pattern else obj,'color':color}
        if kind in ('approach_object','query_visible'):args['position']='nearest' if 'nearest' in pattern or 'closest' in pattern else 'any'
        target={'skill':kind,'args':args}
    return text,target


def generate(excluded):
    seen=set(excluded);rng=random.Random(20261219);result={}
    for split in ('train','val','test'):
        rows=[];counts=TRAIN_COUNTS if split=='train' else HELD_COUNTS
        for kind,count in counts.items():
            patterns=PATTERNS[split][kind]
            for i in range(count):
                pattern=patterns[i%len(patterns)]
                for attempt in range(10000):
                    text,target=render(pattern,kind,rng);key=normalize(text)
                    if key not in seen:break
                else:raise ValueError('Cannot fill a unique contrast family: '+pattern)
                seen.add(key);rows.append({'text':text,'target':target,'domain':'life' if kind=='not_command' else 'control' if kind in ('stop','stay') else 'instructions',
                                          'family':f'contrast_v2/{split}/{kind}/{i%len(patterns)}','curriculum':CURRICULUM,'evaluation_group':'fresh_v2'})
        rng.shuffle(rows);result[split]=rows
    return result


def audit(rows,codec):
    seen={};feature_labels={};conflicts=[]
    for r in rows:
        codec.encode_action(r['target']);key=(normalize(r['text']),r['state']['arm_available'])
        if key in seen and seen[key]!=r['target']:raise ValueError('Conflicting text/state label')
        seen[key]=r['target']
        if r['state']['arm_available']:
            key=features(r['text']);feature_labels.setdefault(key,set()).add(r['target']['skill'])
    for text,labels in feature_labels.items():
        if len(labels)>1:conflicts.append({'features':text,'requested_skills':sorted(labels)})
    return {'text_state_conflicts':0,'decision_feature_conflicts':conflicts,'rows':len(rows)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('Choose a new dataset directory')
    meta=json.loads((a.data/'metadata.json').read_text());old={s:read_rows(a.data/(s+'.jsonl')) for s in ('train','val','test')}
    for split in old:
        if digest(a.data/(split+'.jsonl'))!=meta['splits'][split]['sha256']:raise ValueError('Base dataset changed')
    excluded={normalize(r['text']) for rows in old.values() for r in rows}
    for name in ('intent_vnext_20261215','intent_vnext_20261215_r2'):
        for split in ('train','val','test'):excluded.update(normalize(r['text']) for r in read_rows(ROOT/'data'/name/(split+'.jsonl')))
    owner=ROOT.parent/'deployment/runs/2026-12-15/slm_vnext/owner_reserved_texts.txt';excluded.update(normalize(t) for t in owner.read_text().splitlines())
    fresh=generate(excluded);merges,vocab,specials=load(ROOT/'tokenizer'/meta['tokenizer_file']);codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'],schema=SCHEMA)
    a.out.mkdir(parents=True);(a.out/'utterances').mkdir()
    output={**meta,'source_sha256':digest(Path(__file__)),'label_policy':POLICY,'new_utterances':{},'base_metadata_sha256':digest(a.data/'metadata.json'),
            'test_scope':'First reserved contrast_v2 synthetic test after checkpoint selection; not independent human accuracy',
            'regression_scope':'Exposed prior 500-case benchmark; unchanged text/targets','splits':{}}
    for split,bank in fresh.items():
        file=a.out/'utterances'/(split+'.jsonl');file.write_text(''.join(json.dumps(r)+'\n' for r in bank))
        with (a.out/'utterances'/(split+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['text','requested_skill','arguments'])
            for r in bank:w.writerow([r['text'],r['target']['skill'],json.dumps(r['target']['args'])])
        output['new_utterances'][split]={'count':len(bank),'sha256':digest(file)}
        rows=list(old[split]) if split in ('train','val') else []
        for r in bank:
            for arm in (False,True):
                target={'skill':'no_action','args':{'reason':'unavailable'}} if r['target']['skill'] in ARM_SKILLS and not arm else r['target']
                rows.append({**r,'target':target,'state':{'arm_available':arm},'source':'synthetic'})
        f=a.out/(split+'.jsonl');f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        records=[make_record(r,codec,merges,specials,encode) for r in rows]
        if split!='test':torch.save(records,a.out/(split+'.pt'))
        output['splits'][split]={'samples':len(rows),'sha256':digest(f),'max_length':max(len(r['input_ids']) for r in records)}
        if split=='train':output['label_audit']=audit(rows,codec)
    (a.out/'regression.jsonl').write_bytes((a.data/'test.jsonl').read_bytes())
    output['splits']['regression']={'samples':len(old['test']),'sha256':digest(a.out/'regression.jsonl')}
    output['audit_note']='No normalized text/state conflicts. Legacy reason distinctions retained; fresh cancellation/unsafe/unsupported policy explicit. No held-out labels changed.'
    (a.out/'metadata.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps({'new_utterances':output['new_utterances'],'audit':output['label_audit']},indent=2))


if __name__=='__main__':main()
