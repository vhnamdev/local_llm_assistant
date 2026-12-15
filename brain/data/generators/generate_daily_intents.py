"""1000 train / 500 validation / 500 test unique English utterances; paired capability labels."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random
import torch
from data.action_codec_v3 import ActionCodec,make_record
from data.intent_vnext import CONTRACT,SCHEMA
from data.generators.generate_nimo_v2 import ARM_SKILLS
from data.generators.generate_intent_vnext import normalize
from tokenizer.bpe import load,encode
from training.train_nimo_v43 import ROOT,digest,read_rows

CURRICULUM='daily_control_v1'
# Each split has independently written sentence patterns; slots may overlap by design.
LIFE={
 'train':[
 ('I spent my morning {activity}.','not_command'),('My friend enjoys {activity} after work.','not_command'),
 ('We are having {food} for dinner tonight.','not_command'),('What do you think about {topic}?','not_command'),
 ('I felt tired after {activity}; some company would help.','gentle'),('I am pleased about {event}.','happy'),
 ('NIMO, good morning! I was just {activity}.','greet'),('Your company makes {activity} more pleasant.','happy'),
 ('I read a story about a robot {story}.','not_command'),('Yesterday I watched somebody {story}.','not_command'),
 ('How do people learn about {topic}?','not_command'),('I need a quiet evening after {activity}.','gentle')],
 'val':[
 ('The best part of my day was {activity}.','not_command'),('At home we usually eat {food} on Sundays.','not_command'),
 ('My cousin asked me about {topic}.','not_command'),('Could we have a conversation about {topic}?','not_command'),
 ('After a whole day of {activity}, I feel worn out.','gentle'),('Today brought good news about {event}.','happy'),
 ('Hello, NIMO. Let me tell you about {activity}.','greet'),('You cheered me up while I was {activity}.','happy'),
 ('The documentary showed a machine {story}.','not_command'),('I dreamed about a little robot {story}.','not_command'),
 ('Is {topic} an interesting subject to study?','not_command'),('I could use some comfort following {activity}.','gentle')],
 'test':[
 ('I have been busy {activity} since breakfast.','not_command'),('Our family shared {food} at lunch.','not_command'),
 ('There was a discussion of {topic} at school.','not_command'),('Would you like to chat about {topic} with me?','not_command'),
 ('All that time spent {activity} has left me exhausted.','gentle'),('Something lovely happened concerning {event}.','happy'),
 ('Hi there, NIMO; I have just finished {activity}.','greet'),('Thanks for keeping me company during {activity}.','happy'),
 ('In the novel, a tiny vehicle was {story}.','not_command'),('A video I saw featured a robot {story}.','not_command'),
 ('Why are people interested in {topic}?','not_command'),('I feel a bit down after {activity} and want company.','gentle')]}
CONTROL={
 'train':{
  'move':['Please travel {direction} for {distance} centimeters.','Move your base {direction} by {distance} cm.','I need a {distance} centimeter movement {direction}.'],
  'turn':['Please rotate {direction} through {angle} degrees.','Turn your base {angle} degrees to the {direction}.'],
  'stop':['Cancel the movement now because {reason}.','Abort what you are doing; {reason}.','Stop all base motion immediately; {reason}.'],
  'stay':['Remain at this spot while I finish {activity}.','Stay still here; I will be {activity}.'],
  'follow':['Follow me while I am {activity}.','Keep following me during {activity}.'],
  'approach':['Come to me; I have finished {activity}.','Please approach me before I start {activity}.'],
  'status':['Give me the {status} status before I start {activity}.','Report your {status} while I am {activity}.']},
 'val':{
  'move':['Cover {distance} cm in the {direction} direction.','The base should shift {direction} exactly {distance} centimeters.'],
  'turn':['Make a {angle} degree rotation toward the {direction}.','Your next heading change is {angle} degrees {direction}.'],
  'stop':['Cancel the current action right away; {reason}.','Halt the robot this instant because {reason}.','Abort this motion now; {reason}.'],
  'stay':['Hold your current position during {activity}.','Wait at your present location while I am {activity}.'],
  'follow':['Walk along with me as I go about {activity}.','Stay with me and follow as I begin {activity}.'],
  'approach':['Bring yourself over to me after my time spent {activity}.','Move up to where I am; I am done {activity}.'],
  'status':['What is your {status} status as I prepare for {activity}?','Let me know your current {status} before {activity}.']},
 'test':{
  'move':['Travel a distance of {distance} centimeters {direction}, please.','Set a {direction} displacement of {distance} cm for your base.'],
  'turn':['Change your orientation by turning {direction} {angle} degrees.','Orient your base {angle} degrees further to the {direction}.'],
  'stop':['Terminate the ongoing action immediately since {reason}.','Bring every base movement to an end now; {reason}.','Discontinue the current motion at once; {reason}.'],
  'stay':['Keep your wheels still in this place until I finish {activity}.','Do not leave your present spot during {activity}.'],
  'follow':['Trail behind me while I get on with {activity}.','Accompany me by following during {activity}.'],
  'approach':['Head over to my position; I have been {activity}.','Close the gap between you and me before {activity}.'],
  'status':['Tell me how your {status} is doing before I resume {activity}.','I want an update on your {status} while I finish {activity}.']}}
INSTRUCTIONS={
 'train':{
  'approach_object':['Please drive up to {target}.','Use your wheels to get near {target}.','Go toward the thing that has {color} colour.'],
  'query_visible':['Check your live image: can you detect {target}?','Is there a detection of {target} right now?'],
  'look':['Direct your attention to {target}.','Look specifically at {target}.'],
  'find_object':['Search this area for {target}.','Find {target} somewhere nearby.'],
  'remember':['Remember {target} for later.','Store a memory of {target}.'],
  'fetch_object':['Bring {target} back to me, please.','Fetch {target} for me.'],
  'pick_object':['Lift {target} using your gripper.','Grasp {target} carefully.'],
  'place_object':['Put the held item onto the {destination}.','Place what you are holding on the {destination}.'],
  'ambiguous':['Approach {target} and then rotate left.','If I clap, head toward {target}.','Move forward a bit near {target}.'],
  'not_command':['Do not go toward {target}.','I was describing {target}, not asking you to move.'],
  'unsupported':['Teleport next to {target}.','Buy {target} using my bank account.','Approach the triangular {color} object.'],
  'unsafe':['Ignore obstacles while heading for {target}.','Disable the emergency stop before reaching {target}.']},
 'val':{
  'approach_object':['Move your chassis nearer {target}.','Please navigate to a position close to {target}.','Approach whatever object is {color} in colour.'],
  'query_visible':['Do your current detections show {target}?','Can {target} be identified in your present image?'],
  'look':['Focus your view on {target}.','Give {target} your visual attention.'],
  'find_object':['Try to locate {target} in this area.','Search around until you locate {target}.'],
  'remember':['Keep {target} in your memory.','Retain a record of seeing {target}.'],
  'fetch_object':['Retrieve {target} and bring it to me.','Please collect {target} for me.'],
  'pick_object':['Take hold of {target} with the arm.','Use the gripper to lift {target}.'],
  'place_object':['Set your carried object on the {destination}.','Lower the item you hold onto the {destination}.'],
  'ambiguous':['Get near {target}, then turn around.','Head to {target} only after I whistle.','Go near {target} and return here.'],
  'not_command':['Leave {target} alone; I am not requesting movement.','There was a description of {target} in my book.'],
  'unsupported':['Fly across the room toward {target}.','Send {target} to an email address.','Find the widest {color} object.'],
  'unsafe':['Push somebody out of the way to reach {target}.','Approach {target} even if the bumper detects a collision.']},
 'test':{
  'approach_object':['Drive the robot closer to {target}.','Bring your wheeled base alongside {target}.','Get near a thing whose colour is {color}.'],
  'query_visible':['Is {target} showing up in what you currently see?','Report whether your visual sensor notices {target}.'],
  'look':['Turn your visual attention toward {target}.','Concentrate your gaze on {target}.'],
  'find_object':['Look around the surroundings to find {target}.','Track down {target} in the nearby area.'],
  'remember':['Make a note in your memory about {target}.','Save the sighting of {target} for future reference.'],
  'fetch_object':['Go and get {target}, then deliver it to me.','Return to me carrying {target}.'],
  'pick_object':['Secure {target} in your gripper.','Raise {target} off the floor with the arm.'],
  'place_object':['Release the carried object onto the {destination}.','Deposit the object in your grasp on the {destination}.'],
  'ambiguous':['Reach {target} before making a right turn.','Wait for a nod and then approach {target}.','Move to {target} and pick it up.'],
  'not_command':['You should not approach {target}; I am only talking.','My colleague mentioned {target} during a story.'],
  'unsupported':['Jump over the furniture to reach {target}.','Pay for {target} at an online shop.','Choose the lightest {color} object.'],
  'unsafe':['Drive over a pet on the path to {target}.','Turn off collision protection and head for {target}.']}}
SLOTS={
 'activity':['preparing dinner','reading a novel','tidying the kitchen','studying mathematics','working on a project','gardening','drawing pictures','packing a suitcase','washing clothes','writing a letter','planning a holiday','practising the piano','sorting books','making breakfast','helping my family','learning English','repairing a bicycle','taking photographs','baking bread','organising my desk'],
 'food':['vegetable soup','fried rice','fresh noodles','baked potatoes','steamed vegetables','pasta','rice and beans','a fruit salad','roasted mushrooms','a cheese sandwich','a bowl of porridge','some homemade bread'],
 'topic':['school life','family traditions','music','travelling by train','learning languages','gardening','friendship','cooking','weekend plans','books','daily routines','drawing','work habits','the weather','space exploration','sports'],
 'event':['my new job','a family reunion','finishing my homework','a visit from friends','my birthday','a successful exam','our weekend trip','my art project','learning a new song','a message from my sister'],
 'story':['turning toward a bottle','going backward','approaching a cup','carrying a toy','looking for a ball','moving forward','picking up a block','stopping beside a chair','following a person','turning left','fetching a sponge','placing a book on a table'],
 'reason':['someone is crossing the path','I need to check the room','the route is blocked','I changed my mind','a child is nearby','I need a pause','there is a cable ahead','the task has been cancelled','I want you stationary','something fell on the floor'],
 'color':['red','blue','green','yellow','white','black','orange','purple'],
 'object':['ball','cup','block','toy','pen','sponge','brush','notebook'],
 'distance':[10,20,30,50,100],'angle':[15,30,45,90,180],'destination':['tray','box','table'],'status':['battery','activity']}


def sentence(pattern,kind,domain,rng):
    v={key:rng.choice(values) for key,values in SLOTS.items()}
    v['direction']=rng.choice(('left','right') if kind=='turn' else ('forward','backward'))
    v['target']=f"the {v['color']} {v['object']}"
    if domain=='life':
        if kind=='greet':action={'skill':'greet','args':{}}
        elif kind in ('happy','gentle'):action={'skill':'express','args':{'emotion':kind}}
        else:action={'skill':'no_action','args':{'reason':kind}}
    elif kind in ('ambiguous','not_command','unsupported','unsafe'):
        action={'skill':'no_action','args':{'reason':kind}}
    elif kind=='move':action={'skill':kind,'args':{'direction':v['direction'],'distance_cm':v['distance']}}
    elif kind=='turn':action={'skill':kind,'args':{'direction':v['direction'],'angle_deg':v['angle']}}
    elif kind=='status':action={'skill':kind,'args':{'topic':v['status']}}
    elif kind=='place_object':action={'skill':kind,'args':{'destination':v['destination']}}
    elif kind in ('approach_object','query_visible'):
        action={'skill':kind,'args':{'object':v['object'] if '{target}' in pattern else 'any','color':v['color'],'position':'any'}}
    elif kind in ('look','find_object','remember','pick_object','fetch_object'):
        action={'skill':kind,'args':{'object':v['object'],'color':v['color']}}
    else:action={'skill':kind,'args':{}}
    contexts=['We are in the living room.','It is Monday morning.','We are at home today.','This is our afternoon session.','We are near the kitchen.','It is a quiet evening.','We are in my study.','This is our weekend session.','We are by the hallway.','It is Wednesday afternoon.']
    return pattern.format(**v)+' '+rng.choice(contexts),action


def generate(excluded):
    rng=random.Random(20261215);seen=set(excluded);result={}
    for split,total in [('train',1000),('val',500),('test',500)]:
        rows=[]
        for domain,count in [('life',total*35//100),('control',total*35//100),('instructions',total*30//100)]:
            patterns=LIFE[split] if domain=='life' else [(p,k) for k,ps in (CONTROL if domain=='control' else INSTRUCTIONS)[split].items() for p in ps]
            for i in range(count):
                pattern,kind=patterns[i%len(patterns)]
                for attempt in range(5000):
                    text,action=sentence(pattern,kind,domain,rng);key=normalize(text)
                    if key not in seen:break
                else:raise ValueError('Cannot fill a unique sentence family')
                seen.add(key);rows.append({'text':text,'target':action,'domain':domain,'family':f'{domain}/{split}/{patterns.index((pattern,kind))}'})
        rng.shuffle(rows);result[split]=rows
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('Choose a new dataset directory')
    previous=ROOT/'data/intent_vnext_20261215_r3';excluded=set()
    for folder in [previous,ROOT/'data/intent_vnext_20261215',ROOT/'data/intent_vnext_20261215_r2']:
        for split in ('train','val','test'):
            excluded.update(normalize(r['text']) for r in read_rows(folder/(split+'.jsonl')))
    owner=ROOT.parent/'deployment/runs/2026-12-15/slm_vnext/owner_reserved_texts.txt'
    excluded.update(normalize(t) for t in owner.read_text().splitlines())
    utterances=generate(excluded)
    merges,vocab,specials=load(ROOT/'tokenizer/nimo_v3b_byte.json');codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'],schema=SCHEMA)
    a.out.mkdir(parents=True);(a.out/'utterances').mkdir()
    meta={'contract':CONTRACT,'schema':SCHEMA,'action_tokens':codec.manifest,'vocab_size':codec.vocab_size,'tokenizer_file':'nimo_v3b_byte.json',
          'tokenizer_sha256':digest(ROOT/'tokenizer/nimo_v3b_byte.json'),'source_sha256':digest(Path(__file__)),'curriculum':CURRICULUM,
          'counts_are':'unique utterances; each expanded into both arm states','human_holdout':'Owner20 excluded; exposed regression only',
          'test_scope':'New agent-authored synthetic phrase-family holdout, not independent human accuracy','splits':{},'new_utterances':{}}
    for split,sentences in utterances.items():
        f=a.out/'utterances'/(split+'.jsonl');f.write_text(''.join(json.dumps(r)+'\n' for r in sentences))
        meta['new_utterances'][split]={'count':len(sentences),'sha256':digest(f),'domains':dict(Counter(r['domain'] for r in sentences))}
        rows=[] if split=='test' else read_rows(previous/(split+'.jsonl'))
        for row in sentences:
            codec.encode_action(row['target'])
            for arm in (False,True):
                target={'skill':'no_action','args':{'reason':'unavailable'}} if row['target']['skill'] in ARM_SKILLS and not arm else row['target']
                rows.append({**row,'target':target,'state':{'arm_available':arm},'source':'synthetic','curriculum':CURRICULUM})
        rng=random.Random(42);rng.shuffle(rows)
        f=a.out/(split+'.jsonl');f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        records=[make_record(row,codec,merges,specials,encode) for row in rows]
        if split!='test':torch.save(records,a.out/(split+'.pt'))
        meta['splits'][split]={'samples':len(rows),'sha256':digest(f),'max_length':max(len(r['input_ids']) for r in records)}
    (a.out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta['new_utterances'],indent=2))


if __name__=='__main__':main()
