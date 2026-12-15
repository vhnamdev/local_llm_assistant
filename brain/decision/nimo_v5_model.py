"""Small independent decision model; the autoregressive SLM is unchanged."""
from collections import Counter
import hashlib
import json
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from data.generators.generate_nimo_v2 import SCHEMA, ARM_SKILLS, validate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/nimo_v3/nimo_v41_byte'
DEV = ROOT / 'data/nimo_v3e/challenge.jsonl'
REGRESSION = ROOT / 'data/nimo_v42_benchmark'
SKILLS = tuple(SCHEMA)
GROUPS = {
    'navigation': ('move','turn','approach','follow','stay'),
    'perception': ('find_object','look'),
    'manipulation': ('pick_object','place_object','fetch_object'),
    'memory': ('remember',),
    'interaction': ('greet','express'),
    'system': ('status',),
    'interrupt': ('stop',),
    'rejection': ('no_action',),
}
CATEGORIES = tuple(GROUPS)
SKILL_TO_CAT = {s: c for c, skills in GROUPS.items() for s in skills}
assert set(SKILL_TO_CAT) == set(SKILLS)
SKILL_CAT = [CATEGORIES.index(SKILL_TO_CAT[s]) for s in SKILLS]
ARM_IDS = [SKILLS.index(s) for s in SKILLS if s in ARM_SKILLS]
REJECT_ID = SKILLS.index('no_action')
REJECT_CAT = CATEGORIES.index('rejection')
ARM_CAT = CATEGORIES.index('manipulation')
MAX_BYTES = 256
# Mask only known color + object pairs, not verbs, negation, directions or units.
def alternatives(values):
    return '|'.join(re.escape(str(v).casefold()) for v in sorted(values, key=lambda v: (-len(str(v)),str(v))))
ITEM_RE = re.compile(r'\b(?:' + alternatives(SCHEMA['look']['color']) + r')\s+(?:' + alternatives(SCHEMA['look']['object']) + r')\b')
FEATURE_VERSION = 'byte_lower_mask_known_color_object_v1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read_rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def normalized(text):
    return ' '.join(text.casefold().split())


def features(text):
    return ITEM_RE.sub('<item>', normalized(text))


def bytes_ids(text):
    ids = [b+1 for b in features(text).encode('utf-8')]
    if not ids or len(ids)>MAX_BYTES:
        raise ValueError(f'Decision input must contain 1..{MAX_BYTES} feature bytes; no silent truncation')
    return torch.tensor(ids, dtype=torch.long)


def pad(sequences):
    lengths = torch.tensor([len(x) for x in sequences], dtype=torch.long)
    return nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0), lengths


def requested_examples(rows):
    """Use paired ground truth to recover requested intent, not execution skill."""
    by_text = {}
    for r in rows:
        validate(r)
        if set(r['state']) != {'arm_available'}:
            raise ValueError('Unexpected state schema')
        states = by_text.setdefault(r['text'], {})
        arm = r['state']['arm_available']
        if arm in states:
            raise ValueError('Duplicate text/state: '+r['text'])
        states[arm] = r['target']
    out = []
    for text, states in by_text.items():
        if set(states) != {True, False}:
            raise ValueError('Missing arm pair: '+text)
        t = states[True]
        expected = {'skill':'no_action','args':{'reason':'unavailable'}} if t['skill'] in ARM_SKILLS else t
        if states[False] != expected:
            raise ValueError('Unexpected capability-dependent label: '+text)
        out.append((text, SKILLS.index(t['skill'])))
    return out


class DecisionModel(nn.Module):
    """Byte embedding -> local convolution -> bidirectional GRU -> two heads."""
    def __init__(self,skill_count=len(SKILLS)):
        super().__init__()
        self.embedding = nn.Embedding(257, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 48, 5, padding=2)
        self.gru = nn.GRU(48, 64, batch_first=True, bidirectional=True)
        self.shared = nn.Sequential(nn.Linear(256,64),nn.GELU(),nn.Dropout(0.15))
        self.intent = nn.Linear(64,skill_count)
        self.category = nn.Linear(64,len(CATEGORIES))

    def encode(self, ids, lengths):
        # lengths stays on CPU for pack_padded_sequence.
        mask = torch.arange(ids.size(1),device=ids.device)[None,:] < lengths.to(ids.device)[:,None]
        x = F.gelu(self.conv(self.embedding(ids).transpose(1,2)).transpose(1,2))
        x = x.masked_fill(~mask[:,:,None],0)
        packed = pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        packed,h = self.gru(packed)
        output,_ = pad_packed_sequence(packed,batch_first=True,total_length=ids.size(1))
        pooled = output.masked_fill(~mask[:,:,None],float('-inf')).amax(1)
        z = self.shared(torch.cat((h[0],h[1],pooled),dim=1))
        return z

    def forward(self, ids, lengths):
        z = self.encode(ids, lengths)
        return self.intent(z), self.category(z)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def project_capability(skill_probs, cat_probs, arms):
    """Probability transfer only; never authorize a physical action."""
    p,q = skill_probs.clone(),cat_probs.clone()
    absent = ~torch.as_tensor(arms,device=p.device,dtype=torch.bool)
    if absent.any():
        # Transfer manipulation mass to rejection for the execution-skill prior.
        p[absent,REJECT_ID] += p[absent][:,ARM_IDS].sum(1)
        for i in ARM_IDS:
            p[absent,i] = 0
        q[absent,REJECT_CAT] += q[absent,ARM_CAT]
        q[absent,ARM_CAT] = 0
    return p,q


@torch.inference_mode()
def decision_probs(model, rows, device, batch_size=128):
    model.eval()
    ps,qs=[],[]
    for start in range(0,len(rows),batch_size):
        batch=rows[start:start+batch_size]
        ids,lengths=pad([bytes_ids(r['text']) for r in batch])
        a,b=model(ids.to(device),lengths)
        p,q=project_capability(a.float().softmax(-1),b.float().softmax(-1),
                               [r['state']['arm_available'] for r in batch])
        ps.append(p.cpu()); qs.append(q.cpu())
    return torch.cat(ps),torch.cat(qs)


def get_device(name):
    if name=='auto': name='cuda' if torch.cuda.is_available() else 'cpu'
    if name=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA unavailable')
    return torch.device(name)


def load_decision(path, device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['feature_version']!=FEATURE_VERSION or ck['skills']!=list(SKILLS) or ck['categories']!=list(CATEGORIES):
        raise ValueError('Decision model feature or schema mismatch')
    model=DecisionModel().to(device)
    model.load_state_dict(ck['model'],strict=True); model.eval()
    return model,ck
