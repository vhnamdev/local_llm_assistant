"""Matched PC-only two-stage versus flat Decision trial. No runtime integration."""
import argparse
import json
import math
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,WeightedRandomSampler
from decision.intent_router import SKILLS,CATEGORY_IDS,load_router,requested_rows
from decision.nimo_v5_model import bytes_ids,pad
from decision.two_stage import TwoStageDecision,REJECT,ACTION_IDS
from training.train_intent_router import metrics,legacy_distillation,sampling_weights
from training.train_nimo_v43 import ROOT,digest,read_rows,save


def rank(stats):
    positive=[stats['per_skill'][s] for s in ('approach_object','query_visible')]
    return (sum(c for c,n in positive)/sum(n for c,n in positive)>=.8,
            -(stats['false_action_on_reject']+stats['missed_stop']),
            (stats['macro']+stats['exact_rate'])/2)


def conditional_loss(gate,action,labels):
    execute=labels!=REJECT
    loss=F.binary_cross_entropy_with_logits(gate,execute.float())
    if execute.any():
        targets=(labels[execute,None]==labels.new_tensor(ACTION_IDS)[None,:]).long().argmax(-1)
        loss=loss+F.cross_entropy(action[execute],targets,reduction='sum')/len(labels)
    return loss


def collate(batch):
    ids,lengths=pad([x for x,y,old in batch])
    return ids,lengths,torch.tensor([y for x,y,old in batch]),torch.tensor([old for x,y,old in batch])


def report(model,rows,device):
    from decision.intent_router import probabilities
    stats=metrics(model,rows,device)
    pred=probabilities(model,rows,device).argmax(-1).tolist()
    errors=[{'text':r['text'],'expected':SKILLS[r['label']],'prediction':SKILLS[k],
             'family':r.get('family'),'curriculum':r.get('curriculum')}
            for r,k in zip(rows,pred) if r['label']!=k]
    return stats,errors


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','init','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=16);p.add_argument('--steps',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--lr',type=float,default=.00003)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');a=p.parse_args()
    if a.out.exists() or min(a.epochs,a.steps,a.batch_size)<1 or not math.isfinite(a.lr) or a.lr<=0:p.error('Choose a new directory and positive finite budget')
    torch.set_num_threads(2)
    if a.device=='cuda':torch.cuda.set_per_process_memory_fraction(.10)
    meta=json.loads((a.data/'metadata.json').read_text())
    input_hashes={s:digest(a.data/(s+'.jsonl')) for s in meta['splits']}
    if any(sha!=meta['splits'][s]['sha256'] for s,sha in input_hashes.items()):raise ValueError('Dataset hash mismatch')
    init_sha=digest(a.init)
    teacher,_=load_router(a.init,a.device);teacher.eval().requires_grad_(False)
    if sum(x.numel() for x in teacher.parameters())!=77866:raise ValueError('Expected flat 18-intent parent')
    train=requested_rows(read_rows(a.data/'train.jsonl'));val=requested_rows(read_rows(a.data/'val.jsonl'))
    weights,masses=sampling_weights(train)
    dataset=[(bytes_ids(r['text']),r['label'],r['source']=='legacy_development') for r in train]
    a.out.mkdir(parents=True)
    protocol={'scope':'PC research only; all test cases are exposed regression. No SLM training or deployment.',
              'data_metadata_sha256':digest(a.data/'metadata.json'),'input_sha256':input_hashes,'init_sha256':init_sha,
              'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'sampling_mass':masses,
              'selection':'Validation only: >=80% scene-intent recall, minimum false-action+missed-stop, macro/exact. Fixed binary gate threshold 0.5.',
              'hypothesis':'A learned binary gate before conditional action classification reduces false commands without losing stops or legacy skills.',
              'acceptance':'Compared with both frozen parent and matched flat control: fewer false commands, no more missed stops, no lower exact/legacy exact on validation; then check exposed regression.',
              'sources':{str(x.relative_to(ROOT)):digest(x) for x in (Path(__file__),ROOT/'decision/two_stage.py',ROOT/'training/train_intent_router.py',ROOT/'decision/intent_router.py',ROOT/'decision/nimo_v5_model.py')}}
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    summary={'parent':{'validation':metrics(teacher,val,a.device)},'trials':{}}
    label_categories=torch.tensor(CATEGORY_IDS,device=a.device)
    for kind in ('flat','two_stage'):
        torch.manual_seed(42)
        if kind=='flat':model,_=load_router(a.init,a.device)
        else:
            model=TwoStageDecision()
            missing=model.load_state_dict(teacher.state_dict(),strict=False)
            if set(missing.missing_keys)!={'execute.weight','execute.bias'} or missing.unexpected_keys:raise ValueError('Parent mismatch')
            model=model.to(a.device)
        parameters=sum(x.numel() for x in model.parameters())
        assert parameters+4_885_760<5_000_000
        sampler=WeightedRandomSampler(weights,a.steps*a.batch_size,replacement=True,generator=torch.Generator().manual_seed(43))
        loader=DataLoader(dataset,batch_size=a.batch_size,sampler=sampler,collate_fn=collate)
        optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
        torch.manual_seed(44);best=None;directory=a.out/kind;directory.mkdir()
        for epoch in range(a.epochs+1):
            started=time.monotonic();losses=[]
            if epoch:
                model.train()
                for ids,lengths,labels,legacy in loader:
                    ids,labels,legacy=ids.to(a.device),labels.to(a.device),legacy.to(a.device)
                    optimizer.zero_grad(set_to_none=True)
                    if kind=='flat':
                        logits,category=model(ids,lengths);loss=F.cross_entropy(logits,labels)
                    else:
                        gate,action,category=model.parts(ids,lengths)
                        logits=model.joint_log_probs(gate,action);loss=conditional_loss(gate,action,labels)
                    loss=loss+.25*F.cross_entropy(category,label_categories[labels])
                    if legacy.any():
                        with torch.no_grad():old,_=teacher(ids,lengths)
                        loss=loss+4*legacy_distillation(logits,old,legacy)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
            stats=metrics(model,val,a.device);key=rank(stats)
            if best is None or key>best:
                best=key
                save(directory/'best.pt',{'model':model.state_dict(),'kind':kind,'epoch':epoch,'validation':stats,
                                         'protocol_sha256':digest(a.out/'protocol.json'),'parameters':parameters,'production_allowed':False})
            row={'kind':kind,'epoch':epoch,'stats':stats,'loss':sum(losses)/len(losses) if losses else None,'elapsed_s':time.monotonic()-started}
            with (directory/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        ck=torch.load(directory/'best.pt',map_location=a.device,weights_only=True);model.load_state_dict(ck['model'])
        legacy=[r for r in val if r['source']=='legacy_development']
        summary['trials'][kind]={'selected_epoch':ck['epoch'],'parameters':parameters,'validation':ck['validation'],
                                'legacy_validation':metrics(model,legacy,a.device),'checkpoint_sha256':digest(directory/'best.pt')}
        del model,optimizer
    # Both candidates are selected before any regression output is inspected.
    for kind in ('parent','flat','two_stage'):
        if kind=='parent':model=teacher
        else:
            if kind=='flat':model,_=load_router(a.init,a.device)
            else:model=TwoStageDecision().to(a.device)
            model.load_state_dict(torch.load(a.out/kind/'best.pt',map_location=a.device,weights_only=True)['model'])
        destination=summary['parent'] if kind=='parent' else summary['trials'][kind]
        destination['legacy_validation']=metrics(model,[r for r in val if r['source']=='legacy_development'],a.device)
        for split in ('test','regression'):
            if split not in meta['splits']:continue
            rows=requested_rows(read_rows(a.data/(split+'.jsonl')))
            stats,errors=report(model,rows,a.device);destination[split]=stats
            (a.out/(kind+'_'+split+'_errors.json')).write_text(json.dumps(errors,indent=2)+'\n')
        if kind!='parent':del model
    if digest(a.init)!=init_sha or any(digest(a.data/(s+'.jsonl'))!=sha for s,sha in input_hashes.items()):raise ValueError('Input changed')
    if any(digest(ROOT/name)!=sha for name,sha in protocol['sources'].items()):raise ValueError('Source changed')
    summary['production_allowed']=False
    candidate=summary['trials']['two_stage'];comparisons={}
    for name,control in (('parent',summary['parent']),('flat',summary['trials']['flat'])):
        comparisons[name]={}
        for split in ('validation','test','regression'):
            if split not in control:continue
            new,old=candidate[split],control[split]
            comparisons[name][split]=bool(new['false_action_on_reject']<old['false_action_on_reject']
                                         and new['missed_stop']<=old['missed_stop'] and new['correct']>=old['correct'])
        comparisons[name]['legacy_validation']=candidate['legacy_validation']['correct']>=control['legacy_validation']['correct']
    summary['comparison_passes']=comparisons
    summary['proceed_to_slm']=all(v for checks in comparisons.values() for v in checks.values())
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'complete':True,'summary':str(a.out/'summary.json')}),flush=True)


if __name__=='__main__':main()
