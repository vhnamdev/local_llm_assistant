"""Offline error breakdown from an existing eval_val_constrained.jsonl."""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
from data.generators.generate_nimo_v2 import ARM_SKILLS

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,required=True); a=p.parse_args()
    rows=[json.loads(l) for l in a.results.read_text().splitlines() if l.strip()]
    confusion=Counter(); arg=Counter(); reasons=Counter(); unsafe=Counter(); examples=defaultdict(list)
    for r in rows:
        target,pred=r['target'],r['prediction']; s=target['skill']; g=pred['skill'] if pred is not None else 'INVALID'
        if pred==target: continue
        if s!=g: confusion[s,g]+=1
        elif pred is not None:
            for k,v in target['args'].items():
                if pred['args'].get(k)!=v: arg[s,k]+=1
        if s=='no_action':
            reasons[target['args']['reason'],g]+=1
            if g in {'move','turn','approach','follow','look','find_object',*ARM_SKILLS}: unsafe[g]+=1
        if len(examples[s])<2: examples[s].append({'text':r['text'],'state':r['state'],'target':target,'prediction':pred})
    print('Wrong skill pairs (expected -> predicted):',confusion.most_common())
    print('Argument errors given correct skill:',arg.most_common())
    print('No-action errors by reason:',reasons.most_common())
    print('Potential motion-related predictions on no_action:',dict(unsafe))
    for s,rs in sorted(examples.items()):
        print('\n'+s)
        for r in rs: print(json.dumps(r,ensure_ascii=False))
if __name__=='__main__': main()
