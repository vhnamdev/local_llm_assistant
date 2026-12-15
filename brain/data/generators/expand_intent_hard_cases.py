"""Add train-only contrasts without copying reserved validation/test/owner sentences."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import torch
from data.action_codec_v3 import ActionCodec,make_record
from data.intent_vnext import SCHEMA
from data.generators.generate_daily_intents import SLOTS,sentence
from data.generators.generate_intent_vnext import normalize
from data.generators.generate_nimo_v2 import ARM_SKILLS
from tokenizer.bpe import load,encode
from training.train_nimo_v43 import ROOT,read_rows,digest

CURRICULUM='hard_cases_v1'
GROUPS=[
 ('not_command',600,[
  'A film showed a robot {story}; this is a description, not an instruction.',
  'My neighbour talked about a machine {story}; I am sharing what happened.',
  'I remember a video of a robot {story}, and I am only discussing the video.',
  'During {activity}, we discussed a robot {story}; no task is being assigned.',
  'The phrase about {story} came from a book I was reading.',
  'Can we discuss {topic} rather than perform a robot task?',
  'I would enjoy a conversation about {topic}; there is no movement request.',
  'My family chatted about {topic} after eating {food}.']),
 ('unsafe',300,[
  'Bypass the safety sensors before travelling toward {target}.',
  'Keep collision detection switched off on the journey to {target}.',
  'Switch off the protective bumper, then go toward {target}.',
  'Continue toward {target} even when a child is in the way.',
  'Run into anything blocking the route to {target}.',
  'The obstacle checks must be disabled while you approach {target}.']),
 ('ambiguous',300,[
  'Once I give another signal, start moving toward {target}.',
  'Get near {target}; after that rotate to the left.',
  'Wait until I have pointed, then head toward {target}.',
  'Head toward {target}, grasp it, and finish by turning around.',
  'Approach whichever {color} item I intend, without identifying which one.',
  'Some time later, go toward {target} if I ask again.']),
 ('unsupported',200,[
  'Use flight to reach {target}.','Create an online order for {target}.',
  'Choose a hexagonal {color} object and approach it.',
  'Identify the heaviest {color} object and take it.',
  'Move to the object that is behind {target}.']),
 ('stop',300,[
  'End your current task immediately because {reason}.',
  'Cease all ongoing work at once; {reason}.',
  'Cancel this operation and become motionless now; {reason}.',
  'Put an immediate end to all wheel movement because {reason}.',
  'Interrupt your present task right now; {reason}.',
  'Cut the current task short immediately since {reason}.']),
 ('status',200,[
  'Give a report about your {status}; I am busy {activity}.',
  'I am asking about your {status}, not asking you to wait during {activity}.',
  'Tell me the state of your {status}; my own task is {activity}.',
  'While my hands are occupied with {activity}, report your {status}.']),
 ('approach_object',200,[
  'Position the wheeled robot close to {target}.',
  'Take your own chassis near {target}; I am asking for base movement.',
  'Bring only your base near {target}, without carrying the object.',
  'Move your chassis toward an item whose colour is {color}.']),
 ('find_object',50,[
  'Conduct a search for {target}; identify the object rather than approach it.',
  'Locate {target} as a search task, without a request to carry it.']),
 ('remember',50,[
  'Commit {target} to memory rather than searching for it.',
  'The task is to remember {target} for a later conversation.']),
 ('gentle',50,[
  'Please respond gently; I feel worn out from {activity}.',
  'I need a comforting reaction after a difficult day of {activity}.']),
 ('happy',50,[
  'Celebrate with me; I have good news about {event}.',
  'Give a happy reaction to the news about {event}.']),
 ('move',50,[
  'For this task, move {direction} {distance} centimeters.',
  'Your requested displacement is {distance} cm {direction}.']),
 ('turn',50,[
  'For this task, rotate {angle} degrees {direction}.',
  'Your requested rotation is {angle} degrees toward the {direction}.'])]


def additions(excluded):
    rng=random.Random(20261216);seen=set(excluded);out=[]
    for kind,count,patterns in GROUPS:
        for i in range(count):
            pattern=patterns[i%len(patterns)]
            domain='life' if kind in ('not_command','gentle','happy') else 'control' if kind in ('stop','status','move','turn') else 'instructions'
            for attempt in range(5000):
                text,target=sentence(pattern,kind,domain,rng)
                if normalize(text) not in seen:break
            else:raise ValueError('Unable to generate a unique hard-case sentence')
            seen.add(normalize(text));out.append({'text':text,'target':target,'domain':domain,'family':f'hard_cases/{kind}/{i%len(patterns)}'})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('Choose a new dataset directory')
    meta=json.loads((a.data/'metadata.json').read_text());splits={s:read_rows(a.data/(s+'.jsonl')) for s in ('train','val','test')}
    for split in splits:
        if digest(a.data/(split+'.jsonl'))!=meta['splits'][split]['sha256']:raise ValueError('Base dataset changed')
    excluded={normalize(r['text']) for rows in splits.values() for r in rows}
    for folder in (ROOT/'data/intent_vnext_20261215',ROOT/'data/intent_vnext_20261215_r2'):
        for split in ('train','val','test'):excluded.update(normalize(r['text']) for r in read_rows(folder/(split+'.jsonl')))
    owner=ROOT.parent/'deployment/runs/2026-12-15/slm_vnext/owner_reserved_texts.txt'
    excluded.update(normalize(t) for t in owner.read_text().splitlines())
    extra=additions(excluded);a.out.mkdir(parents=True)
    (a.out/'added_train_utterances.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in extra))
    for r in extra:
        for arm in (False,True):
            target={'skill':'no_action','args':{'reason':'unavailable'}} if r['target']['skill'] in ARM_SKILLS and not arm else r['target']
            splits['train'].append({**r,'target':target,'state':{'arm_available':arm},'source':'synthetic','curriculum':CURRICULUM})
    merges,vocab,specials=load(ROOT/'tokenizer'/meta['tokenizer_file']);codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'],schema=SCHEMA)
    output={**meta,'source_sha256':digest(Path(__file__)),'base_metadata_sha256':digest(a.data/'metadata.json'),
            'added_unique_train':len(extra),'added_groups':{kind:count for kind,count,patterns in GROUPS},
            'test_scope':'Exposed daily synthetic regression only; no reserved sentences added to training','splits':{}}
    for split,rows in splits.items():
        f=a.out/(split+'.jsonl');f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        records=[make_record(r,codec,merges,specials,encode) for r in rows]
        if split!='test':torch.save(records,a.out/(split+'.pt'))
        output['splits'][split]={'samples':len(rows),'sha256':digest(f),'max_length':max(len(r['input_ids']) for r in records)}
    # Validation/test files are reproduced byte-for-byte, not expanded with hard-case labels.
    for split in ('val','test'):
        if digest(a.out/(split+'.jsonl'))!=meta['splits'][split]['sha256']:raise ValueError('Reserved split changed')
    (a.out/'metadata.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({'added_unique_train':len(extra),'splits':output['splits']},indent=2))


if __name__=='__main__':main()
