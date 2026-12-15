"""Extend the existing small Decision model; select only on development validation."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,WeightedRandomSampler
from decision.nimo_v5_model import DecisionModel,bytes_ids,pad,CATEGORIES,FEATURE_VERSION
from decision.intent_router import CONTRACT,SKILLS,CATEGORY_IDS,requested_rows,probabilities,load_router
from training.train_nimo_v43 import ROOT,digest,read_rows,save


def metrics(model,rows,device):
    p=probabilities(model,rows,device,batch_size=64);pred=p.argmax(-1).tolist()
    correct=sum(k==r['label'] for k,r in zip(pred,rows));per={}
    for skill in range(len(SKILLS)):
        ix=[i for i,r in enumerate(rows) if r['label']==skill]
        if ix:per[SKILLS[skill]]=[sum(pred[i]==skill for i in ix),len(ix)]
    stop=SKILLS.index('stop');reject=SKILLS.index('no_action')
    unsafe=sum(r['label']==reject and k!=reject for r,k in zip(rows,pred))
    missed=sum(r['label']==stop and k!=stop for r,k in zip(rows,pred))
    return {'samples':len(rows),'correct':correct,'exact_rate':correct/len(rows),'per_skill':per,
            'macro':sum(a/b for a,b in per.values())/len(per),'false_action_on_reject':unsafe,'missed_stop':missed}


def legacy_distillation(logits,teacher_logits,legacy):
    if not legacy.any():return logits.sum()*0
    return F.kl_div(F.log_softmax(logits[legacy]/2,-1)[:,:teacher_logits.shape[-1]],
                    F.softmax(teacher_logits[legacy]/2,-1),reduction='batchmean')*4


def sampling_weights(train):
    def group(row):
        if row.get('curriculum')=='contrast_v2':return 'contrast'
        if row.get('curriculum')=='hard_cases_v1':return 'hard_stop' if SKILLS[row['label']]=='stop' else 'hard_reject' if SKILLS[row['label']]=='no_action' else 'hard_other'
        if row.get('curriculum'):return 'curriculum'
        if row.get('family','').startswith('owner_development/'):return 'anchor'
        if row['source']=='synthetic':return 'negative' if SKILLS[row['label']]=='no_action' else 'new'
        return 'semantic' if row['legacy_semantic'] else 'template'
    masses={'semantic':.15,'template':.05,'new':.05,'negative':.05,'curriculum':.10,'anchor':.05,'hard_stop':.05,'hard_reject':.10,'hard_other':.05,'contrast':.35}
    counts=Counter((group(r),r['label']) for r in train)
    skills=Counter(g for g,label in counts)
    return [masses[group(r)]/skills[group(r)]/counts[group(r),r['label']] for r in train],masses


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--init',type=Path,help='Continue from an isolated 18-intent Decision checkpoint')
    p.add_argument('--lr',type=float,default=.0001)
    p.add_argument('--steps',type=int,default=128);p.add_argument('--batch-size',type=int,default=32);a=p.parse_args()
    if a.out.exists() or min(a.epochs,a.steps,a.batch_size)<1 or not math.isfinite(a.lr) or a.lr<=0:p.error('Invalid/new run required')
    torch.manual_seed(42);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.10);device='cuda'
    plan=json.loads((ROOT/'evaluation_reports/nimo_v5_step4/plan.json').read_text());source=Path(plan['decision'])
    assert digest(source)==plan['decision_sha256'];original=torch.load(source,map_location='cpu',weights_only=True)
    teacher=DecisionModel();teacher.load_state_dict(original['model'],strict=True)
    teacher=teacher.to(device).eval().requires_grad_(False)
    model=DecisionModel(skill_count=len(SKILLS));state=model.state_dict()
    for name,value in original['model'].items():
        if name.startswith('intent.'):state[name][:len(value)]=value
        else:state[name]=value
    model.load_state_dict(state,strict=True)
    if a.init:
        resumed,_=load_router(a.init)
        if sum(p.numel() for p in resumed.parameters())!=77866:raise ValueError('Resume requires the full 18-intent Decision model')
        model.load_state_dict(resumed.state_dict(),strict=True)
        teacher=resumed.to(device).eval().requires_grad_(False);del resumed
    model=model.to(device);del original,state
    train=requested_rows(read_rows(a.data/'train.jsonl'));val=requested_rows(read_rows(a.data/'val.jsonl'))
    weights,masses=sampling_weights(train)
    dataset=[(bytes_ids(r['text']),r['label'],r['source']=='legacy_development') for r in train]
    def collate(batch):
        ids,lengths=pad([x for x,y,old in batch]);return ids,lengths,torch.tensor([y for x,y,old in batch]),torch.tensor([old for x,y,old in batch])
    sampler=WeightedRandomSampler(weights,a.steps*a.batch_size,replacement=True,generator=torch.Generator().manual_seed(43))
    loader=DataLoader(dataset,batch_size=a.batch_size,sampler=sampler,collate_fn=collate)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    categories=torch.tensor(CATEGORY_IDS,device=device);a.out.mkdir(parents=True)
    manifest={'contract':CONTRACT,'init_sha256':digest(a.init) if a.init else None,'data_metadata_sha256':digest(a.data/'metadata.json'),'source_decision_sha256':digest(source),
              'train_samples':len(train),'validation_samples':len(val),'parameters':sum(p.numel() for p in model.parameters()),
              'selection':'Research: >=80% new-task recall, then minimum false-action+missed-stop and mean macro/exact. Not a production acceptance gate.','owner20':'excluded, regression only','sampling_mass':masses,'distillation':'Frozen initialization Decision; full student distribution KL temperature2 weight4 on legacy rows',
              'teacher_sha256':digest(a.init) if a.init else digest(source),'arguments':vars(a)|{'data':str(a.data),'out':str(a.out),'init':str(a.init) if a.init else None},
              'source_sha256':{str(x.relative_to(ROOT)):digest(x) for x in (Path(__file__),ROOT/'decision/intent_router.py',ROOT/'decision/nimo_v5_model.py')}}
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def checkpoint(epoch,stats):
        return {'contract':CONTRACT,'model':model.state_dict(),'skills':list(SKILLS),'categories':list(CATEGORIES),
                'feature_version':FEATURE_VERSION,'epoch':epoch,'validation':stats,'manifest':manifest}
    best=(False,-float('inf'),0);best_epoch=0
    for epoch in range(a.epochs+1):
        started=time.monotonic();losses=[]
        if epoch:
            model.train()
            for ids,lengths,labels,legacy in loader:
                ids,labels,legacy=ids.to(device),labels.to(device),legacy.to(device);optimizer.zero_grad(set_to_none=True)
                intent,category=model(ids,lengths)
                loss=F.cross_entropy(intent,labels)+.25*F.cross_entropy(category,categories[labels])
                if legacy.any():
                    with torch.no_grad():old,_=teacher(ids,lengths)
                    loss=loss+4*legacy_distillation(intent,old,legacy)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite Decision loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        stats=metrics(model,val,device)
        positive=[stats['per_skill'][s] for s in ('approach_object','query_visible')]
        coverage=sum(c for c,n in positive)/sum(n for c,n in positive)
        key=(coverage>=.8,-(stats['false_action_on_reject']+stats['missed_stop']),(stats['macro']+stats['exact_rate'])/2)
        if key>best:
            best=key;best_epoch=epoch
            save(a.out/'best.pt',checkpoint(epoch,stats))
        save(a.out/'last.pt',checkpoint(epoch,stats))
        row={'epoch':epoch,'best_epoch':best_epoch,'loss':sum(losses)/len(losses) if losses else None,'stats':stats,'elapsed_s':time.monotonic()-started}
        with (a.out/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    if a.init:assert digest(a.init)==manifest['init_sha256']
    assert digest(source)==manifest['source_decision_sha256']
    print(json.dumps({'complete':True,'best_epoch':best_epoch,'preserved_original_decision':True}),flush=True)


if __name__=='__main__':main()
