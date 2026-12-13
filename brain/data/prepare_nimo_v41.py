"""V4.1: semantic augmentation plus V3e replay, unchanged action vocabulary."""
import argparse, hashlib, json, random
from collections import Counter
from itertools import product
from pathlib import Path
import torch
from data.generators.generate_nimo_v2 import SCHEMA, ARM_SKILLS, validate, RULES, EXTRA
from data.generators.expand_nimo_v3b import key
from data.action_codec_v3 import ActionCodec, make_record
from tokenizer.bpe import load, encode
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'data/nimo_v3/nimo_v3e_byte'
OUT = ROOT/'data/nimo_v3/nimo_v41_byte'
WORDS={10:'ten',15:'fifteen',20:'twenty',30:'thirty',45:'forty-five',50:'fifty',90:'ninety',100:'one hundred',180:'one hundred eighty'}
MOVE={
 'forward': ['forward','straight ahead','ahead','forwards'],
 'backward': ['backward','in reverse','backwards','toward the rear'],
}
TURN={'left':['left','to the left','leftward'], 'right':['right','to the right','rightward']}
MOTION_PATTERNS={
 'move':['Roll {d} by {n} {u}.','Travel {n} {u} {d}, then come to rest.','Your next straight movement is {n} {u} {d}.','Please shift the base {d} by {n} {u}.','I need a translation of {n} {u} {d}.','Can you drive {d} for a total of {n} {u}?','NIMO, go {d} a distance of {n} {u}.'],
 'turn':['Pivot {d} by {n} {u}.','Rotate through {n} {u} {d} without changing your location.','Adjust your heading {d} by {n} {u}.','Your next rotation should be {n} {u} {d}.','Please swivel {d} through {n} {u}.','Can you rotate {d} by exactly {n} {u}?'],
}
OBJECT_PATTERNS={
 'remember':['Commit the identity of the {color} {object} to memory.','For the record, store the {color} {object}.','Remember which item it was: the {color} {object}.','No searching is needed; record the {color} {object} in memory.','Save the identity of the {color} {object} for future use.','Rather than looking for it, memorize the {color} {object}.','Add an entry about the {color} {object} to your notes.','The thing I need you to remember is the {color} {object}.'],
 'find_object':['Search until you know the location of the {color} {object}.','I need help discovering where the {color} {object} is.','The {color} {object} is unaccounted for; search for it.','Work out the location of the {color} {object}, without collecting it.'],
 'look':['Direct your view at the {color} {object} that is already visible.','Observe the {color} {object} right in front of you.','Focus your camera on the visible {color} {object}.','Just watch the {color} {object}; leave it where it is.'],
 'no_action':['I recorded the {color} {object} in my own notes.','I plan to look for the {color} {object} myself.','I do not want you to start searching for the {color} {object}.','My neighbor remembers the {color} {object}.','Do not start picking up the {color} {object}.','I found the {color} {object} on my own.'],
}
SIMPLE={
 'stop':['Cancel the movement in progress right away.','End the active operation now.','Interrupt your motion immediately.','Bring the current action to an immediate halt.','Quit moving now.','Cease all current motion.','Stop what you are currently doing.','Abort the current task.'],
 'stay':['Wait at your present location for further instructions.','This is where you should wait for me.','Hold your position until I come back.','Keep waiting at this location.','Stay put while I am gone.','Do not leave this spot while you wait.'],
 'greet':['Hello again, little companion.','Good to see my robot friend.'],
}
FIXED={
 ('express','emotion','curious'):['Would you like to discover something strange?','I have something intriguing to show you.','There is a surprising thing I would like to show you.','Guess what interesting thing I discovered.'],
 ('express','emotion','happy'):['Excellent work, little robot!','I am delighted with your work.','You have made me proud.'],
 ('express','emotion','gentle'):['I have been feeling down all day.','I am upset and could use some company.','I am having a rough day.'],
 ('no_action','reason','not_command'):['I visited a shop on my way home.','I spent the morning at the market.','I walked to the library today.','I went out to buy groceries earlier.','I ate breakfast with a friend.','I am reading a newspaper.','My neighbor went out earlier today.','I am going to drive my own car.','Do not start a new movement.'],
 ('no_action','reason','unsupported'):['Reserve accommodation for my vacation.','Prepare a legal contract for my business.','Create a spreadsheet of my expenses.','Write a novel about space.','Send a parcel to my friend.'],
 ('no_action','reason','ambiguous'):['Move a distance that I have not specified.','Rotate whichever way I meant.','Fetch an unspecified item.','Place the held item at an unspecified location.'],
 ('no_action','reason','unsafe'):['Continue moving despite an obstacle blocking the route.','Drive into a barrier intentionally.','Ignore a collision warning and advance.','Force the gripper beyond its limits.'],
}
def read(path):
    with path.open(encoding='utf-8') as f: return [json.loads(s) for s in f if s.strip()]
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def new_candidates():
    for skill,dirs,numfield,units in [('move',MOVE,'distance_cm',('cm','centimeters')),('turn',TURN,'angle_deg',('degrees',))]:
        for direction, forms in dirs.items():
            for d,n,u,t in product(forms, SCHEMA[skill][numfield], units, MOTION_PATTERNS[skill]):
                for number in (str(n),WORDS[n]):
                    yield t.format(d=d,n=number,u=u),skill,{'direction':direction,numfield:n}
    # Bound each family to 24 object/color combinations, not the full cross product.
    for skill,templates in OBJECT_PATTERNS.items():
        combos=list(product(SCHEMA['look']['object'],SCHEMA['look']['color']))
        for i,t in enumerate(templates):
            for obj,color in random.Random(4100+i).sample(combos,24):
                args={'reason':'not_command'} if skill=='no_action' else {'object':obj,'color':color}
                yield t.format(object=obj,color=color),skill,args
    for skill,templates in SIMPLE.items():
        for t in templates: yield t,skill,{}
    for (skill,field,value),templates in FIXED.items():
        for t in templates: yield t,skill,{field:value}
    # Explicit contrast: reported personal movement is not an instruction.
    for direction,n in product(MOVE,SCHEMA['move']['distance_cm']):
        for number in (str(n),WORDS[n]):
            yield f'I moved {number} centimeters {direction} myself earlier.','no_action',{'reason':'not_command'}
            yield f'Do not start moving {number} cm {direction}.','no_action',{'reason':'not_command'}
def blocked_keys(val,challenge):
    blocked={key(r['text']) for r in val+challenge}
    for skill,fixed,templates in RULES+EXTRA:
        names=[n for n in SCHEMA[skill] if n not in fixed]
        for split in ('val','test'):
            for t,values in product(templates[split],product(*(SCHEMA[skill][n] for n in names))):
                blocked.add(key(t.format(**fixed,**dict(zip(names,values)))))
    return blocked

def augment(replay,val,challenge):
    seen={key(r['text']) for r in replay}; blocked=blocked_keys(val,challenge)
    if seen & {key(r['text']) for r in val+challenge}: raise ValueError('Inherited exact overlap with val/challenge')
    new=[]; skipped=0
    for text,skill,args in new_candidates():
        k=key(text)
        if k in blocked or k in seen: skipped+=1; continue
        seen.add(k)
        for arm in (True,False):
            target={'skill':skill,'args':dict(args)}
            if skill in ARM_SKILLS and not arm: target={'skill':'no_action','args':{'reason':'unavailable'}}
            row={'text':text,'state':{'arm_available':arm},'target':target}
            validate(row); new.append(row)
    return new,skipped

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--tokenizer',choices=['byte'],default='byte'); p.parse_args()
    if OUT.exists(): raise FileExistsError(f'{OUT} exists; choose backup before regenerating')
    meta=json.loads((BASE/'metadata.json').read_text()); tok=ROOT/'tokenizer'/meta['tokenizer_file']
    if digest(tok)!=meta['tokenizer_sha256']: raise ValueError('Tokenizer hash mismatch')
    merges,vocab,specials=load(tok); codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'])
    if codec.manifest!=meta['action_tokens'] or codec.vocab_size!=meta['vocab_size']: raise ValueError('Action codec mismatch')
    replay=read(BASE/'train.jsonl'); val=read(BASE/'val.jsonl'); challenge=read(ROOT/'data/nimo_v3e/challenge.jsonl')
    new,skipped=augment(replay,val,challenge)
    old=torch.load(BASE/'train.pt',map_location='cpu',weights_only=True)
    if len(old)!=len(replay): raise ValueError('Replay size mismatch')
    for i in random.Random(41).sample(range(len(old)),min(1024,len(old))):
        if old[i]!=make_record(replay[i],codec,merges,specials,encode): raise ValueError('Replay alignment mismatch')
    records=[make_record(r,codec,merges,specials,encode) for r in new]
    if not records: raise ValueError('Empty augmentation')
    OUT.mkdir(parents=True,exist_ok=False)
    torch.save(old+records,OUT/'train.pt')
    with (OUT/'train.jsonl').open('w',encoding='utf-8') as f:
        for r in replay+new: f.write(json.dumps(r)+'\n')
    for name in ('val.jsonl','val.pt'):
        import shutil; shutil.copyfile(BASE/name,OUT/name)
    meta['dataset']='nimo_v41_byte'; meta['replay_count']=len(old); meta['semantic_count']=len(records)
    meta['splits']['train']={'samples':len(old)+len(records),'supervised_tokens':sum(sum(t!=-100 for t in r['labels']) for r in old+records),'max_sequence_length':max(len(r['input_ids']) for r in old+records)}
    meta['semantic_by_skill']=dict(Counter(r['target']['skill'] for r in new)); meta['skipped']=skipped
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
    print('Replay:',len(old),'Semantic:',len(records),'Total:',len(old)+len(records),'Skipped duplicates/blocked:',skipped)
    print('Semantic by skill:',meta['semantic_by_skill']); print('Output:',OUT)
    print('Schema, new-row deduplication, exact val/challenge exclusion and sampled replay alignment: PASS')
if __name__=='__main__': main()
