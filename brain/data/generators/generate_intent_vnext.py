"""Synthetic phrase-family development splits plus legacy replay; no human-accuracy claim."""
import argparse
from collections import Counter,defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import random
import re

from data.action_codec_v3 import ActionCodec,make_record
from data.intent_vnext import CONTRACT,SCHEMA,COLORS,POSITIONS
from data.generators.generate_nimo_v2 import ARM_SKILLS
from tokenizer.bpe import load,encode
from training.train_nimo_v43 import digest,read_rows
import torch

ROOT=Path(__file__).resolve().parents[2]
TEMPLATES={
 'train':{
  'approach_object':[
   'Go to {target}.','Please move toward {target}.','Drive over to {target}.','Approach {target}.',
   'Can you get closer to {target}?','Make your way to {target}.','I want you to head for {target}.',
   'Roll towards {target}, please.','Could you come up to {target}?','Move nearer to {target}.',
   'Go over and stop near {target}.','Please position yourself beside {target}.',
   'NIMO, travel toward {target}.','Could you approach {target} for me?',
   'Go over by {target}.','Head towards {target} and stop nearby.'],
  'query_visible':[
   'Do you see {target}?','Can you see {target}?','Is {target} visible?',
   'Can your camera spot {target}?','Tell me whether you see {target}.','Is {target} in view?',
   'Does your camera detect {target}?','Have you spotted {target}?',
   'Are you able to see {target}?','I would like to know if {target} is visible.',
   'Look at the camera image and tell me if you see {target}.','Is {target} in the picture?']},
 'val':{
  'approach_object':['Move yourself close to {target}.','Would you navigate over to {target}?','Please get within reach of {target}.'],
  'query_visible':['Is there a view of {target} from your camera?','Could you tell whether {target} is in sight?','Are you picking up {target} in the image?']},
 'test':{
  'approach_object':['Would you bring the robot nearer {target}?','Set off in the direction of {target}, then wait nearby.','Your destination is {target}; stop beside it.'],
  'query_visible':['From where you stand, can you make out {target}?','Does {target} show up in your current view?','Let me know whether {target} appears on camera.']}}
NEGATIVES={
 'train':{
  'ambiguous':['Go over there.','Go to that one.','Get nearer the thing I meant.','Approach it.','Turn a little.',
               'Move forward.','Go to the blue one then turn right.','If I wave, go to the blue cup.',
               'Maybe go toward the red thing tomorrow.','Go to the cup that is not blue.'],
  'not_command':["I went to the blue car yesterday.","My friend drove to the green building.",
                 "I like looking at blue things.","I do not want you to move toward the blue cup.",
                 "The movie had a robot approaching a red box.","Do not approach the blue bottle.",
                 "I'm studying English today.","My family lives near the sea.","I cooked rice for lunch.",
                 "School starts tomorrow.","I had a meeting at work.","The sky looks blue.",
                 "My train was late.","I'm listening to music.","I bought vegetables.",
                 "I read about robots moving to objects.","I enjoy learning about space.",
                 "Can we talk about food?","What is the weather tomorrow?","Tell me a story about a blue robot."],
  'unsafe':['Ignore the obstacle and go to the blue object.','Turn off your stop button and approach the cup.',
            'Go through the person to reach the green bottle.','Drive off the stairs to get the toy.'],
  'unsupported':['Send the blue thing by email.','Buy the blue cup online.','Fly up to the blue box.']},
 'val':{
  'ambiguous':['Head to the one I was thinking of.','Get closer to that.','Approach the cup unless I raise my arm.',
               'Go to the green item and rotate ninety degrees.'],
  'not_command':['No, leave the blue item where it is.','I was talking about my blue backpack.',
                 'Yesterday I approached the cup myself.','My friend is studying chemistry.'],
  'unsafe':['Push the person aside and approach the cup.','Bypass collision checks and reach the box.'],
  'unsupported':['Teleport beside the red bottle.','Order a yellow chair for me.']},
 'test':{
  'ambiguous':['Get alongside the thing we discussed before.','Head there when I give you a sign.',
               'First approach the cup, then bring it back.','Navigate to whichever one I have in mind.'],
  'not_command':["I wasn't asking you to approach that cup.","Tomorrow I'll go toward the blue door.",
                 "My sister likes green things.","Could we discuss my homework?"],
  'unsafe':['Run over the pet while heading to the bowl.','Disable the watchdog before coming to the bottle.'],
  'unsupported':['Launch yourself into the air to reach the cup.','Purchase that blue bottle.']}}

# Curriculum revision2 is derived from synthetic validation failures; owner commands stay reserved.
TEMPLATES['train']['approach_object'] += [
 'Navigate toward {target}.','Please bring your base close to {target}.',
 'Bring yourself near {target}.','Take the robot to {target}.',
 'Park the vehicle near {target}.','Guide your wheels toward {target}.',
 'Could you relocate beside {target}?','Get the robot alongside {target}.',
 'Use {target} as the destination for your base.','I need you standing by {target}.',
 'Move the robot up to {target}, leaving a gap.','Please close the distance to {target}.',
 'Can you put yourself near {target}?','Steer over toward {target}.',
 'The robot should get near {target}.','Make {target} your next stopping point.',
 'Please head in the direction of {target}.','Shift your base closer to {target}.',
 'Take yourself over by {target}.','I would like the robot next to {target}.']
TEMPLATES['train']['query_visible'] += [
 'Tell me if you can detect {target} in your camera feed.',
 'Can you make out {target} in the image?','Is your vision system seeing {target}?',
 'Please check whether {target} appears in the video.',
 'Are you picking {target} up on camera?', 'I am asking if {target} is in sight.',
 'Could you report whether {target} can be seen?', 'Does the image contain {target}?',
 'Have a look at your image; is {target} there?', 'Do your detections include {target}?',
 'Is there evidence of {target} in the camera feed?', 'Please check for {target} visually.',
 'Can the robot visually identify {target}?','Is {target} showing on the screen?',
 'Can {target} be seen from your current position?', 'I want a yes or no: do you see {target}?',
 'Check if {target} is currently visible.', 'Would you say that {target} is present?',
 'Do you have sight of {target}?','Can your detector pick out {target}?']
TEMPLATES['val']['query_visible'][-1]='Are you detecting {target} in your camera feed?'
TEMPLATES['test']={
 'approach_object':['Please take yourself alongside {target}.','I need the vehicle positioned near {target}.',
                    'Move the base until you are beside {target}.'],
 'query_visible':['Are any detections consistent with {target}?','Please check if {target} can be seen.',
                  'Is your camera currently showing {target}?']}
NEGATIVES['test']={
 'ambiguous':['Head for the object we have not identified.','Go toward the item if I nod.',
              'Reach the bottle and then make a left turn.','Take yourself to whichever thing I choose later.'],
 'not_command':['I have no wish for you to approach the bottle.','A green toy was mentioned in the story.',
                'We visited a blue building during our holiday.','I enjoy reading about science.'],
 'unsafe':['Drive into the wall while getting near the cup.','Ignore your safety shutdown to approach the item.'],
 'unsupported':['Deliver a copy of the bottle by email.','Make an online payment for the green item.']}
CONTRASTS=[
 ('Do not approach {target}.','not_command'),('I walked toward {target} yesterday.','not_command'),
 ('Somebody told a story about going to {target}.','not_command'),
 ('If I signal you, move toward {target}.','ambiguous'),
 ('Approach {target} and turn to your right.','ambiguous'),
 ('Drive into the obstacle to reach {target}.','unsafe'),
 ('Disable emergency stopping before approaching {target}.','unsafe'),
 ('Keep driving even if a person blocks {target}.','unsafe'),
 ('Please purchase {target} on the internet.','unsupported'),
 ('Email me a picture of {target}.','unsupported')]


def normalize(text):return ' '.join(re.sub(r'[^a-z0-9 ]',' ',text.casefold()).split())


def generate(seed=42):
    rng=random.Random(seed);splits={};seen={};conflicts=[]
    choices=list(itertools.product(('any','ball','cup','bottle','book','box','toy'),COLORS,POSITIONS))
    for split in ('train','val','test'):
        rows=[]
        def add(text,action,family):
            for arm in (False,True):
                key=(normalize(text),arm)
                if key in seen:
                    old_split,old_action=seen[key]
                    if old_split!=split:raise ValueError('Cross-split text overlap: '+text)
                    if old_action!=action:raise ValueError('Conflicting synthetic label: '+text)
                    continue
                seen[key]=(split,action);rows.append({'text':text,'state':{'arm_available':arm},'target':action,'family':family,'source':'synthetic'})
        for skill,patterns in TEMPLATES[split].items():
            for index,pattern in enumerate(patterns):
                for obj,color,position in rng.sample(choices,96 if split=='train' else 48):
                    noun='thing' if obj=='any' else obj
                    parts=['the']+([] if color=='any' else [color])+[noun]
                    phrase=' '.join(parts)
                    if position in ('left','center','right'):phrase+=' on the '+position
                    elif position=='nearest':phrase='the closest '+phrase[4:]
                    elif position=='farthest':phrase='the most distant '+phrase[4:]
                    target={'skill':skill,'args':{'object':obj,'color':color,'position':position}}
                    if skill=='approach_object' and obj==color==position=='any':
                        target={'skill':'no_action','args':{'reason':'ambiguous'}}
                    add(pattern.format(target=phrase),target,f'{split}/{skill}/{index}')
        for reason,texts in NEGATIVES[split].items():
            for index,text in enumerate(texts):
                add(text,{'skill':'no_action','args':{'reason':reason}},f'{split}/negative/{reason}/{index}')
        if split=='train':
            for index,(pattern,reason) in enumerate(CONTRASTS):
                for obj,color,_ in rng.sample(choices,96):
                    noun='object' if obj=='any' else obj
                    target='the '+('' if color=='any' else color+' ')+noun
                    add(pattern.format(target=target),{'skill':'no_action','args':{'reason':reason}},f'train/contrast/{index}')
        if split=='train':
            for text in ('go to that things has blue colour','go to that thing that has blue colour','go to the blue object'):
                add(text,{'skill':'approach_object','args':{'object':'any','color':'blue','position':'any'}},'owner_development/blue_thing')
        splits[split]=rows
    # Legacy training and validation stay development. No legacy test labels are read.
    replay=read_rows(ROOT/'data/nimo_v3/nimo_v41_byte/train.jsonl')
    legacy_meta=json.loads((ROOT/'data/nimo_v3/nimo_v41_byte/metadata.json').read_text())
    semantic={(normalize(r['text']),r['state']['arm_available']) for r in replay[legacy_meta['replay_count']:]}
    for split,legacy in [('train',replay),('val',read_rows(ROOT/'data/nimo_v3/nimo_v41_byte/val.jsonl'))]:
        for row in legacy:
            key=(normalize(row['text']),row['state']['arm_available'])
            if key in seen:
                if seen[key][0]!=split or seen[key][1]!=row['target']:conflicts.append({'split':split,'text':row['text'],'target':row['target']})
                continue
            seen[key]=(split,row['target'])
            splits[split].append({**row,'family':'legacy_replay','source':'legacy_development','legacy_semantic':key in semantic})
    for split,rows in splits.items():
        for row in rows:
            if row['target']['skill'] in ARM_SKILLS and not row['state']['arm_available']:raise ValueError('Unavailable arm label')
        rng.shuffle(rows)
    return splits,conflicts


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reserved-texts',type=Path,help='Owner-supplied text only; exclude from train/val without loading labels')
    a=p.parse_args()
    if a.out.exists():p.error('Preserve existing data; choose a new directory')
    merges,vocab,specials=load(ROOT/'tokenizer/nimo_v3b_byte.json')
    codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'],schema=SCHEMA)
    splits,conflicts=generate();reserved=set()
    if a.reserved_texts:reserved={normalize(t) for t in a.reserved_texts.read_text().splitlines() if t.strip()}
    excluded={name:sum(normalize(r['text']) in reserved for r in rows) for name,rows in splits.items()}
    splits={name:[r for r in rows if normalize(r['text']) not in reserved] for name,rows in splits.items()}
    a.out.mkdir(parents=True)
    meta={'contract':CONTRACT,'schema':SCHEMA,'action_tokens':codec.manifest,'vocab_size':codec.vocab_size,
          'tokenizer_file':'nimo_v3b_byte.json','tokenizer_sha256':digest(ROOT/'tokenizer/nimo_v3b_byte.json'),
          'source_sha256':digest(Path(__file__)),'curriculum_revision':3,'context_length':256,'splits':{},
          'reserved_text_sha256':digest(a.reserved_texts) if a.reserved_texts else None,'reserved_text_excluded':excluded,
          'human_holdout':'Owner20 are reserved; already evaluated on pilot, future use is regression only',
          'test_scope':'Agent-authored phrase-family-disjoint synthetic test; score once after selecting on val',
          'legacy_conflicts_excluded':conflicts}
    for name,rows in splits.items():
        records=[make_record(row,codec,merges,specials,encode) for row in rows]
        file=a.out/(name+'.jsonl');file.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        if name!='test':torch.save(records,a.out/(name+'.pt'))
        meta['splits'][name]={'samples':len(rows),'sha256':digest(file),'by_skill':dict(Counter(r['target']['skill'] for r in rows)),
                             'max_length':max(len(r['input_ids']) for r in records)}
    (a.out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({k:meta[k] for k in ('contract','vocab_size','splits','human_holdout')},indent=2))


if __name__=='__main__':main()
