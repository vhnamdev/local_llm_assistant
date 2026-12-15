"""Research routing between the preserved base and expanded intent decoder; no action authority."""
from collections import defaultdict
import torch
from data.generators.generate_nimo_v2 import ARM_SKILLS
from data.generators.generate_intent_vnext import normalize
from data.intent_vnext import SCHEMA
from decision.nimo_v5_model import DecisionModel,SKILL_TO_CAT,CATEGORIES,FEATURE_VERSION,bytes_ids,pad,project_capability

SKILLS=tuple(SCHEMA)
GROUPS={**SKILL_TO_CAT,'approach_object':'navigation','query_visible':'perception'}
CATEGORY_IDS=[CATEGORIES.index(GROUPS[s]) for s in SKILLS]
CONTRACT='nimo.intent.router.v1'


class FrozenIntentRouter(torch.nn.Module):
    """Learn new labels without changing the original conditional legacy distribution."""
    def __init__(self):
        super().__init__()
        self.base=DecisionModel().requires_grad_(False)
        self.extra=torch.nn.Sequential(torch.nn.Linear(64,32),torch.nn.GELU(),torch.nn.Linear(32,2))

    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self,ids,lengths):
        with torch.no_grad():
            z=self.base.encode(ids,lengths)
            old,category=self.base.intent(z),self.base.category(z)
        return torch.cat((old,self.extra(z)),dim=-1),category


def routing_priors(probs,rows):
    legacy=probs[:,:16];legacy=legacy/legacy.sum(-1,keepdim=True).clamp_min(1e-8)
    category=torch.full((len(rows),len(CATEGORIES)),1/len(CATEGORIES))
    legacy,category=project_capability(legacy,category,[r['state']['arm_available'] for r in rows])
    rejection=probs[:,SKILLS.index('no_action')].clone()
    absent=torch.tensor([not r['state']['arm_available'] for r in rows])
    rejection[absent]+=probs[absent][:,[SKILLS.index(s) for s in ARM_SKILLS]].sum(-1)
    scene=torch.stack((rejection,probs[:,SKILLS.index('approach_object')],probs[:,SKILLS.index('query_visible')]),-1)
    scene=scene/scene.sum(-1,keepdim=True).clamp_min(1e-8)
    return legacy,category,(.98*scene+.02/3).log()


def full_intent_prior(probs,rows):
    """Execution-skill evidence for the expanded grammar, never action permission."""
    if probs.shape!=(len(rows),len(SKILLS)) or not torch.isfinite(probs).all() or (probs<0).any() or (probs.sum(-1)<=0).any():
        raise ValueError('Invalid expanded intent probabilities')
    p=probs.clone()
    absent=torch.tensor([not r['state']['arm_available'] for r in rows],device=p.device)
    arms=[SKILLS.index(s) for s in ARM_SKILLS]
    p[absent,SKILLS.index('no_action')]+=p[absent][:,arms].sum(-1)
    for i in arms:p[absent,i]=0
    p=p/p.sum(-1,keepdim=True).clamp_min(1e-8)
    return (.98*p+.02/len(SKILLS)).log()


def requested_rows(rows):
    pairs=defaultdict(dict)
    for row in rows:
        key=normalize(row['text']);arm=row['state']['arm_available']
        if arm in pairs[key] and pairs[key][arm]['target']!=row['target']:raise ValueError('Conflicting router state pair')
        pairs[key][arm]=row
    result=[]
    for states in pairs.values():
        if set(states)!={False,True}:raise ValueError('Router needs both capability states')
        true,false=states[True],states[False];action=true['target']
        expected={'skill':'no_action','args':{'reason':'unavailable'}} if action['skill'] in ARM_SKILLS else action
        if false['target']!=expected:raise ValueError('Incorrect capability pair')
        result.append({'text':true['text'],'label':SKILLS.index(action['skill']),'source':true['source'],
                       'legacy_semantic':true.get('legacy_semantic',False),'curriculum':true.get('curriculum'),'family':true.get('family','')})
    return result


@torch.inference_mode()
def probabilities(model,rows,device='cpu',batch_size=64):
    model.eval();out=[]
    for start in range(0,len(rows),batch_size):
        ids,lengths=pad([bytes_ids(r['text']) for r in rows[start:start+batch_size]])
        logits,_=model(ids.to(device),lengths)
        out.append(logits.float().softmax(-1).cpu())
    return torch.cat(out)


def load_router(path,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck.get('contract')!=CONTRACT or ck.get('skills')!=list(SKILLS) or ck.get('feature_version')!=FEATURE_VERSION:
        raise ValueError('Router contract mismatch')
    frozen=ck.get('model_class')=='FrozenIntentRouter'
    if ck.get('model_class') not in (None,'FrozenIntentRouter'):raise ValueError('Unknown router architecture')
    model=FrozenIntentRouter() if frozen else DecisionModel(skill_count=len(SKILLS))
    model.load_state_dict(ck['model'],strict=True)
    if sum(p.numel() for p in model.parameters())!=(79882 if frozen else 77866):raise ValueError('Unexpected router budget')
    return model.to(device).eval(),ck
