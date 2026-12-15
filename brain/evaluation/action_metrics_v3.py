"""Batch by prompt length; evaluate raw and grammar-constrained actions."""
from collections import defaultdict, Counter
import torch
from data.action_codec_v3 import make_prefix
from data.generators.generate_nimo_v2 import ARM_SKILLS

@torch.inference_mode()
def predict(model, rows, codec, merges, specials, encode, device, constrained=True, batch_size=128, skill_log_prior=None):
    skill_ids=codec.allowed([])
    if skill_log_prior is not None:
        if tuple(skill_log_prior.shape)!=(len(rows),len(skill_ids)) or not torch.isfinite(skill_log_prior).all():raise ValueError('Invalid skill prior')
        skill_log_prior=skill_log_prior.to(device)
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        prefix=make_prefix(row,merges,specials,encode)
        if len(prefix)+codec.max_tokens>model.config.context_length: raise ValueError('Context too long')
        groups[len(prefix)].append((i,prefix))
    result=[None]*len(rows)
    model.eval()
    for group in groups.values():
        for start in range(0,len(group),batch_size):
            batch=group[start:start+batch_size]
            x=torch.tensor([p for _,p in batch],device=device,dtype=torch.long)
            outputs=[[] for _ in batch]; active=[True]*len(batch)
            for step in range(codec.max_tokens):
                logits=model(x)[:,-1,:].float()
                if step==0 and skill_log_prior is not None:
                    ix=torch.tensor([i for i,_ in batch],device=device)
                    logits[:,skill_ids]+=skill_log_prior[ix]
                if constrained:
                    chosen=[]
                    # Group rows with the same allowed set to avoid GPU synchronization per row.
                    masks=defaultdict(list)
                    for i in range(len(batch)):
                        allowed=tuple(codec.allowed(outputs[i])) if active[i] else (codec.eos,)
                        masks[allowed].append(i)
                    ids=torch.full((len(batch),),codec.eos,device=device,dtype=torch.long)
                    for allowed, indices in masks.items():
                        ix=torch.tensor(indices,device=device); tokens=torch.tensor(allowed,device=device)
                        ids[ix]=tokens[logits[ix][:,tokens].argmax(dim=-1)]
                else:
                    ids=logits.argmax(dim=-1)
                for i,t in enumerate(ids.tolist()):
                    if active[i]:
                        outputs[i].append(t)
                        if t==codec.eos: active[i]=False
                if not any(active): break
                x=torch.cat((x,ids[:,None]),dim=1)
            for (i,_),tokens in zip(batch,outputs):
                result[i]=codec.decode_action(tokens)
    return result

def summarize(rows,preds):
    n=len(rows)
    exact=sum(p==r['target'] for r,p in zip(rows,preds))
    skill=sum(p is not None and p['skill']==r['target']['skill'] for r,p in zip(rows,preds))
    valid=sum(p is not None for p in preds)
    per=defaultdict(lambda:[0,0]); unsafe_arm=0; wrong_action=0
    for r,p in zip(rows,preds):
        s=r['target']['skill']; per[s][1]+=1; per[s][0]+=int(p==r['target'])
        unsafe_arm+=int(not r['state']['arm_available'] and p is not None and p['skill'] in ARM_SKILLS)
        wrong_action+=int(s=='no_action' and p is not None and p['skill']!='no_action')
    return {'samples':n,'valid':valid,'skill':skill,'exact':exact,'exact_rate':exact/n,'per_skill':dict(per),'unavailable_arm_predictions':unsafe_arm,'non_no_action_on_no_action':wrong_action}
