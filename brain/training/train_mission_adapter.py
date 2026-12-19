"""Bounded CPU-only mission paraphrase study. Run from the repository root."""
import argparse
import json
from pathlib import Path

import torch
from sklearn.linear_model import LogisticRegression

from decision.nimo_v5_model import bytes_ids, digest, load_decision, pad
from inference.mission_adapter import LABELS, MissionAdapter, PARENT
from navigation.voice_mission import mission_plan

# Each clause frame belongs to exactly one split. Synthetic families share
# vocabulary by design. Training sees only single clauses.
FRAMES = {
    'train': (
        ('face {d}', 'make a turn to the {d}', 'pivot to your {d}', 'rotate {d}',
         'please swivel {d}', 'turn toward your {d}', 'point yourself {d}', 'turn {d}'),
        ('approach the {c} {n}', 'go to the {c} {n}', 'head for the {c} {n}',
         'drive toward that {c} {n}', 'move closer to the {c} {n}', 'roll up to that {c} {n}',
         'get close to the {c} {n}', 'travel to the {c} {n}'),
        ('is the {c} {n} visible', 'remember the {c} {n}', 'look at the {c} {n}',
         'the {c} {n} is here', 'she can face {d}', 'i saw you turn {d}', 'do not pivot {d}',
         'if ready approach the {c} {n}', 'the {c} {n} is on the {d}')),
    'validation': (
        ('please face {d}', 'pivot {d}', 'turn to your {d}'),
        ('drive toward the {c} {n}', 'please head for that {c} {n}', 'roll up to the {c} {n}'),
        ('she said pivot {d}', 'is that {c} {n} close', 'remember that {c} {n}',
         'can i turn {d}', 'if i move go to the {c} {n}')),
    'test': (
        ('please pivot to the {d}', 'swivel to your {d}', 'please rotate {d}',
         'face toward the {d}', 'swing round to the {d}'),
        ('please move closer to that {c} {n}', 'get close to that {c} {n}',
         'please travel to that {c} {n}', 'head toward the {c} {n}', 'make your way to the {c} {n}'),
        ('we could turn {d}', 'look toward that {c} {n}', 'yesterday i said face {d}',
         'the {c} {n} can turn {d}', 'if i point then approach the {c} {n}',
         'approach the {c} {n} next to the door', 'tell me how to face {d}',
         'keep the {c} {n} in view', 'do not get close to the {c} {n}')),
}
VALUES = [('left','blue','object'),('right','green','block'),('right','red','cup'),('left','yellow','ball')]


def cases(split):
    result = {}
    for label, frames in zip(('turn','approach_object','reject'), FRAMES[split]):
        for frame in frames:
            for d,c,n in VALUES:
                text = frame.format(d=d,c=c,n=n)
                if label == 'turn':
                    plan = [{'skill':label,'args':{'direction':d,'angle_deg':90},'angle_source':'simulation_default'}]
                elif label == 'approach_object':
                    plan = [{'skill':label,'args':{'color':c,'object':'any' if n=='object' else n}}]
                else:
                    plan = []
                result[text] = {'text':text,'expected':plan,'category':label,'family':frame}
    if split != 'train':
        # Held-out combinations include reverse order, an invalid second clause,
        # three steps and different argument bindings across the two turns.
        for i, (d,c,n) in enumerate(VALUES):
            tf, af, rf = FRAMES[split]
            for j, turn_frame in enumerate(tf):
                turn = turn_frame.format(d=d)
                approach = af[(j+i)%len(af)].format(c=c,n=n)
                reject = rf[(j+i)%len(rf)].format(c=c,n=n,d=d)
                other = tf[(j+1)%len(tf)].format(d='left' if d=='right' else 'right')
                for parts in ((turn,approach),(approach,turn),(turn,approach,other),(turn,reject),(reject,approach)):
                    text = ' then '.join(parts)
                    expected = [step for t in parts for step in result[t]['expected']] if all(result[t]['expected'] for t in parts) else []
                    result[text] = {'text':text,'expected':expected,'category':'compound','family':' | '.join(result[t]['family'] for t in parts)}
    return list(result.values())


def score(rows, predict):
    items = [{**r, 'predicted':predict(r['text'])} for r in rows]
    return {'total':len(rows), 'exact':sum(r['expected']==r['predicted'] for r in items),
            'controls':sum(not r['expected'] for r in items),
            'false_activation':sum(not r['expected'] and bool(r['predicted']) for r in items)}, items


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--require-command-opener', action='store_true',
                        help='Require learned clauses to start with a positive training predicate')
    args=parser.parse_args()
    run=args.output
    run.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    splits={s:cases(s) for s in FRAMES}
    seen=set()
    for split,rows in splits.items():
        texts={r['text'] for r in rows}
        assert not seen.intersection(texts)
        seen.update(texts)
        (run/(split+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
    protocol={'data':'assistant-authored synthetic, clause-frame split, single-clause training',
              'require_command_opener':args.require_command_opener,
              'selection':'validation only: fewest false activations, most exact plans, higher threshold',
              'gates':'require test exact gain and no additional false activations versus rules; simulation only',
              'thresholds':[.55,.7,.85,.95], 'parent_sha256':digest(PARENT),
              'split_hashes':{s:digest(run/(s+'.json')) for s in splits}}
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    train=splits['train']
    texts=[r['text'] for r in train]
    encoder,_=load_decision(PARENT,'cpu')
    with torch.inference_mode():
        x=encoder.encode(*pad([bytes_ids(t) for t in texts])).numpy()
    classifier=LogisticRegression(C=1.,class_weight='balanced',max_iter=1000,random_state=42)
    classifier.fit(x,[LABELS.index(r['category']) for r in train])
    assert classifier.classes_.tolist()==list(range(len(LABELS)))
    ck={'version':1,'parent_sha256':digest(PARENT),'weights':torch.tensor(classifier.coef_,dtype=torch.float),
        'bias':torch.tensor(classifier.intercept_,dtype=torch.float),'threshold':.7,
        'vocabulary':sorted(set(' '.join(texts).split()))}
    if args.require_command_opener:
        ck['command_openers'] = sorted({r['text'].removeprefix('please ').split()[0]
                                       for r in train if r['expected']})
    path=run/'adapter.pt'
    torch.save(ck,path)
    model=MissionAdapter(path)
    validation=[]
    for threshold in protocol['thresholds']:
        model.threshold=threshold
        metrics,_=score(splits['validation'],model.plan)
        validation.append({'threshold':threshold,**metrics})
    best=min(validation,key=lambda r:(r['false_activation'],-r['exact'],-r['threshold']))
    model.threshold=ck['threshold']=best['threshold']
    torch.save(ck,path)
    test=splits['test']
    baseline,brows=score(test,mission_plan)
    selected,rows=score(test,model.plan)
    for row,b in zip(rows,brows):
        row['baseline']=b['predicted']
    (run/'predictions.json').write_text(json.dumps(rows,indent=2)+'\n')
    report={'training_clauses':len(train),'head_parameters':ck['weights'].numel()+ck['bias'].numel(),
            'validation':validation,'selected_threshold':model.threshold,'baseline':baseline,'candidate':selected,
            'fixed':sum(r['expected']==r['predicted'] and r['expected']!=r['baseline'] for r in rows),
            'regressed':sum(r['expected']!=r['predicted'] and r['expected']==r['baseline'] for r in rows),
            'checkpoint_sha256':digest(path)}
    (run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
