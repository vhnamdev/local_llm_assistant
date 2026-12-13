"""Train only the independent decision model on existing V4.1 training data."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from decision.nimo_v5_model import (ROOT,DATA,REGRESSION,SKILLS,CATEGORIES,SKILL_CAT,
    FEATURE_VERSION, DecisionModel,parameter_count,read_rows,digest,requested_examples,
    features,normalized,bytes_ids,pad,get_device,decision_probs)


def deduplicate(examples):
    # Intent-only model can share examples differing only by a known item pair.
    unique={}
    for text,y in examples:
        f=features(text)
        if f in unique and unique[f][1]!=y:
            raise ValueError('Conflicting labels after feature normalization: '+f)
        unique.setdefault(f,(text,y))
    return list(unique.values())


def collate(rows):
    x,l=pad([r[0] for r in rows]); y=torch.tensor([r[1] for r in rows],dtype=torch.long)
    return x,l,y


@torch.inference_mode()
def assess(model, rows, device):
    p,q=decision_probs(model,rows,device)
    y=torch.tensor([SKILLS.index(r['target']['skill']) for r in rows])
    cat=torch.tensor(SKILL_CAT)[y]
    pred=p.argmax(1); hit=pred.eq(y)
    per={s:[int(hit[y==i].sum()),int((y==i).sum())] for i,s in enumerate(SKILLS) if (y==i).any()}
    stop=y.eq(SKILLS.index('stop'))
    return {'micro':hit.float().mean().item(), 'macro':sum(c/n for c,n in per.values())/len(per),
            'category':q.argmax(1).eq(cat).float().mean().item(), 'missed_stop':int((stop & ~hit).sum()),
            'stop_count':int(stop.sum()),'per_skill':per}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--run-dir',type=Path,default=Path('checkpoints/nimo_v5_decision'))
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--patience',type=int,default=15)
    p.add_argument('--batch-size',type=int,default=64); p.add_argument('--samples-per-epoch',type=int,default=8192)
    p.add_argument('--lr',type=float,default=0.001); p.add_argument('--category-weight',type=float,default=0.3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--save-epochs',action='store_true',help='Preserve every epoch for validation-only hybrid checkpoint selection')
    p.add_argument('--label-smoothing',type=float,default=0.,help='Training cross-entropy smoothing; zero preserves the pilot loss')
    a=p.parse_args()
    if a.run_dir.exists(): p.error('Run directory already exists; choose a new one (no overwrite)')
    if min(a.epochs,a.patience,a.batch_size,a.samples_per_epoch)<1 or a.lr<=0 or a.category_weight<0: p.error('Invalid hyperparameters')
    if not 0 <= a.label_smoothing < 1: p.error('Label smoothing must be in [0,1)')
    torch.manual_seed(a.seed); random.seed(a.seed); device=get_device(a.device)
    if device.type=='cuda': torch.cuda.manual_seed_all(a.seed)
    train_path=DATA/'train.jsonl'; val_path=DATA/'val.jsonl'
    # Check frozen source hashes when available, without reading test labels.
    manifest=json.loads((REGRESSION/'manifest.json').read_text())
    if digest(REGRESSION/'test.jsonl')!=manifest['test_sha256']: raise ValueError('Regression test hash mismatch')
    for name,expected in manifest['excluded_source_sha256'].items():
        if digest(ROOT/name)!=expected: raise ValueError('Source changed since freeze: '+name)
    train=read_rows(train_path); val=read_rows(val_path)
    examples=requested_examples(train); val_examples=requested_examples(val)
    if {normalized(t) for t,_ in examples} & {normalized(t) for t,_ in val_examples}:
        raise ValueError('Exact normalized train/val overlap')
    unique=deduplicate(examples)
    val_features={features(t) for t,_ in val_examples}
    before=len(unique)
    # Prevent exact feature leakage after object masking; no test labels consulted.
    unique=[(t,y) for t,y in unique if features(t) not in val_features]
    print(f'Train utterances {len(examples)} | Unique features {before} | Removed val feature overlaps {before-len(unique)} | Used {len(unique)}',flush=True)
    counts=Counter(y for _,y in unique)
    if set(counts)!=set(range(len(SKILLS))): raise ValueError('Missing skill in decision training data')
    print('Training feature counts:',{SKILLS[i]:counts[i] for i in range(len(SKILLS))})
    encoded=[(bytes_ids(t),y) for t,y in unique]
    # Equalize somewhat, but preserve variation rather than repeat all object combinations.
    weights=[1/math.sqrt(counts[y]) for _,y in unique]
    gen=torch.Generator().manual_seed(a.seed+1)
    sampler=WeightedRandomSampler(weights,a.samples_per_epoch,replacement=True,generator=gen)
    loader=DataLoader(encoded,batch_size=a.batch_size,sampler=sampler,collate_fn=collate,num_workers=0)
    model=DecisionModel().to(device)
    n=parameter_count(model)
    print(f'Device {device} | Decision params {n:,} | Reference hybrid params {4881920+n:,}',flush=True)
    if n+4881920>5_000_000: raise ValueError('Hybrid exceeds target parameter budget')
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.lr*0.1)
    cat_map=torch.tensor(SKILL_CAT,device=device)
    a.run_dir.mkdir(parents=True,exist_ok=False)
    config={'feature_version':FEATURE_VERSION,'skills':list(SKILLS),'categories':list(CATEGORIES),
            'train_sha256':digest(train_path),'val_sha256':digest(val_path),'parameters':n,
            'test_sha256':manifest['test_sha256'],'training_features':len(unique),
            'hyperparameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}}
    (a.run_dir/'run_config.json').write_text(json.dumps(config,indent=2))
    best=(-1.0,-1.0); best_epoch=0
    with (a.run_dir/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','loss','micro','macro','category','missed_stop','stop_count','score'])
        writer.writeheader()
        for epoch in range(1,a.epochs+1):
            start=time.monotonic(); model.train(); total=0.; seen=0
            for ids,lengths,y in loader:
                ids,y=ids.to(device),y.to(device)
                opt.zero_grad(set_to_none=True); si,ca=model(ids,lengths)
                loss=F.cross_entropy(si,y,label_smoothing=a.label_smoothing)+a.category_weight*F.cross_entropy(ca,cat_map[y],label_smoothing=a.label_smoothing)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
                total+=loss.item()*len(y); seen+=len(y)
            sched.step(); stats=assess(model,val,device); score=(stats['micro']+stats['macro'])/2
            ranking=(score,-stats['missed_stop'])
            improved=ranking>best
            ck={**config,'epoch':epoch,'model':model.state_dict(),'val_metrics':stats}
            torch.save(ck,a.run_dir/'last.pt')
            if a.save_epochs: torch.save(ck,a.run_dir/f'epoch_{epoch:03d}.pt')
            if improved:
                best=ranking; best_epoch=epoch; torch.save(ck,a.run_dir/'best.pt')
            writer.writerow({'epoch':epoch,'loss':total/seen,'score':score,**{k:v for k,v in stats.items() if k!='per_skill'}}); f.flush()
            print(f'Epoch {epoch}/{a.epochs} | Loss {total/seen:.5f} | Skill {stats["micro"]:.2%} | Macro {stats["macro"]:.2%} | Category {stats["category"]:.2%} | Missed stop {stats["missed_stop"]}/{stats["stop_count"]} | Best {best_epoch} | {time.monotonic()-start:.1f}s',flush=True)
            if epoch-best_epoch>=a.patience: break
    print('Best:',a.run_dir/'best.pt','epoch',best_epoch,'score',best[0],flush=True)
    print('SLM weights unchanged. No robot execution. Decision accuracy is not action exact match.')

if __name__=='__main__': main()
