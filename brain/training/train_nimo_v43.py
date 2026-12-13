"""NIMO V4.3: paired-state training with optional skill-distribution JS loss."""
import argparse
import csv
import hashlib
import importlib
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import asdict
from functools import partial, lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler, Sampler
from data.generators.generate_nimo_v2 import ARM_SKILLS
from data.instruction_dataset import InstructionDataset, collate_instruction, IGNORE_INDEX
from data.action_codec_v3 import ActionCodec, make_record
from data.generators.generate_nimo_v2 import SCHEMA, validate
from evaluation.action_metrics_v3 import predict, summarize
from model.config import ModelConfig
from tokenizer.bpe import load, encode

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=1)
def family_patterns():
    patterns = []
    for field in ('object', 'color', 'direction', 'destination'):
        values = {str(v).casefold() for args in SCHEMA.values() for v in args.get(field, [])}
        if values:
            pattern = r'\b(?:' + '|'.join(re.escape(v) for v in sorted(values, key=lambda v: (-len(v), v))) + r')\b'
            patterns.append((re.compile(pattern), '@'+field+'@'))
    return patterns


def family(text):
    # Heuristic grouping for sampling only. Never modify model inputs or targets.
    text = text.casefold()
    for pattern, replacement in family_patterns():
        text = pattern.sub(replacement, text)
    text = re.sub(r'\b\d+(?:\.\d+)?\b', '@number@', text)
    text = re.sub(r'^\s*(?:nimo\s*[,!:]?\s*|please\s+)+', '', text)
    text = re.sub(r'[,;:!?\.]+', ' ', text)
    text = re.sub(r'\s+please\s*$', '', text)
    return ' '.join(text.split())


def sampling_weights(rows, family_mix=0.5):
    # Total mass per class: mix uniform and sqrt-frequency. Within a class,
    # mix uniform-by-example and uniform-by-template-family.
    skills = [r['target']['skill'] for r in rows]
    groups = [(s, family(r['text'])) for s, r in zip(skills, rows)]
    counts = Counter(skills)
    group_counts = Counter(groups)
    families = Counter(s for s, _ in group_counts)
    sqrt_total = sum(math.sqrt(n) for n in counts.values())
    priority = {'remember': 1.4, 'find_object': 1.4}
    mass = {s: (0.5/len(counts) + 0.5*math.sqrt(n)/sqrt_total)*priority.get(s, 1.0)
            for s,n in counts.items()}
    weights = [mass[s]*((1-family_mix)/counts[s] + family_mix/(families[s]*group_counts[g]))
               for s,g in zip(skills, groups)]
    print('Training skill counts:', dict(counts))
    print('Heuristic template families:', dict(families))
    return weights


def objective(logits, y, skill_ids, argument_groups, skill_weight, arg_weight, smoothing):
    mask = y.ne(IGNORE_INDEX)
    first = mask.long().argmax(dim=1)
    batch = torch.arange(y.size(0), device=y.device)
    target = y[batch, first]
    mapping = target[:,None].eq(skill_ids[None,:])
    if not mapping.any(dim=1).all(): raise ValueError('Expected skill token')
    action = F.cross_entropy(logits[mask].float(), y[mask])
    intent = F.cross_entropy(logits[batch,first].float().index_select(1,skill_ids),
                            mapping.long().argmax(dim=1),label_smoothing=smoothing)
    # Auxiliary classification only among allowed values of the target field.
    # EOS, skill tokens and masked prompt tokens are excluded from argument loss.
    z=logits[mask].float(); targets=y[mask]
    arg_sum=action.new_zeros(()); arg_count=action.new_zeros(())
    for ids in argument_groups:
        match=targets[:,None].eq(ids[None,:])
        valid=match.any(dim=1)
        # Avoid empty reductions: mask each per-token CE rather than divide by zero.
        per=F.cross_entropy(z.index_select(1,ids),match.long().argmax(dim=1),reduction='none',label_smoothing=smoothing)
        arg_sum=arg_sum+(per*valid).sum(); arg_count=arg_count+valid.sum()
    args=arg_sum/arg_count.clamp_min(1)
    return action+skill_weight*intent+arg_weight*args, action.detach(), intent.detach(), args.detach()


def build_pairs(rows, weights=None):
    # Strict exact-text pairing; never pair distinct paraphrases.
    groups = {}
    for i, row in enumerate(rows):
        state = row['state']
        if set(state) != {'arm_available'} or type(state['arm_available']) is not bool:
            raise ValueError('Unexpected robot state schema')
        arms = groups.setdefault(row['text'], {})
        arm = state['arm_available']
        if arm in arms:
            raise ValueError(f'Duplicate text/state: {row["text"]!r}')
        arms[arm] = i
    pairs, masses = [], []
    invariant = 0
    for text, arms in groups.items():
        if set(arms) != {True, False}:
            raise ValueError(f'Missing state pair: {text!r}')
        i, j = arms[True], arms[False]
        t, f = rows[i]['target'], rows[j]['target']
        if t['skill'] in ARM_SKILLS:
            if f != {'skill':'no_action','args':{'reason':'unavailable'}}:
                raise ValueError(f'Invalid capability-dependent pair: {text!r}')
        elif t != f:
            raise ValueError(f'Unexpected state-dependent targets: {text!r}')
        else:
            invariant += 1
        pairs.append((i,j))
        if weights is not None:
            masses.append(weights[i]+weights[j])
    if not pairs:
        raise ValueError('Empty paired split')
    return pairs, masses, invariant


class PairBatchSampler(Sampler):
    def __init__(self, pairs, masses, samples, batch_size, seed):
        if batch_size % 2 or samples % batch_size:
            raise ValueError('Require even batch size and samples divisible by batch size')
        self.pairs = pairs
        self.weights = torch.as_tensor(masses, dtype=torch.double)
        self.samples = samples
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
    def __len__(self):
        return self.samples // self.batch_size
    def __iter__(self):
        picks = torch.multinomial(self.weights, self.samples//2, replacement=True, generator=self.generator).tolist()
        k = self.batch_size//2
        for start in range(0, len(picks), k):
            yield [i for p in picks[start:start+k] for i in self.pairs[p]]


def consistency_loss(logits, y, skill_ids):
    # Adjacent rows are validated true/false pairs. Only equal target skills
    # are invariant (build_pairs has already checked full target equality).
    if y.size(0)%2:
        raise ValueError('Odd paired batch')
    first = y.ne(IGNORE_INDEX).long().argmax(dim=1)
    ix = torch.arange(y.size(0), device=y.device)
    targets = y[ix, first]
    mask = targets[0::2].eq(targets[1::2])
    logp = F.log_softmax(logits[ix, first].float().index_select(1, skill_ids), dim=-1)
    p, q = logp[0::2], logp[1::2]
    m = torch.logaddexp(p,q)-math.log(2.)
    js = .5*((p.exp()*(p-m)).sum(-1)+(q.exp()*(q-m)).sum(-1))
    return (js*mask).sum()/mask.sum().clamp_min(1)


def paired_stats(rows, preds, pairs):
    invariant = consistent = both = dependent = dependent_correct = 0
    for i,j in pairs:
        t,f = rows[i]['target'], rows[j]['target']
        p,q = preds[i], preds[j]
        correct = p==t and q==f
        both += int(correct)
        if t==f:
            invariant += 1
            consistent += int(p is not None and q is not None and p==q)
        else:
            dependent += 1
            dependent_correct += int(correct)
    missed_stop = sum(r['target']['skill']=='stop' and (p is None or p['skill']!='stop') for r,p in zip(rows,preds))
    stops = sum(r['target']['skill']=='stop' for r in rows)
    return {'pairs':len(pairs),'both_correct':both,'both_rate':both/len(pairs),
            'invariant_pairs':invariant,'invariant_consistent':consistent,
            'invariant_rate':consistent/max(1,invariant),'dependent_pairs':dependent,
            'dependent_both_correct':dependent_correct,'missed_stop':missed_stop,'stop_count':stops}


@torch.inference_mode()
def evaluate(model, loader, rows, codec, merges, specials, device, pairs):
    model.eval()
    loss, count = 0., 0
    for x,y in loader:
        x,y = x.to(device),y.to(device)
        z = model(x).float()
        loss += F.cross_entropy(z.reshape(-1,z.size(-1)), y.reshape(-1),
                                ignore_index=IGNORE_INDEX,reduction='sum').item()
        count += y.ne(IGNORE_INDEX).sum().item()
    preds=predict(model,rows,codec,merges,specials,encode,device,constrained=True)
    stats = summarize(rows,preds)
    stats['paired']=paired_stats(rows,preds,pairs)
    arg_rows=[(r,p) for r,p in zip(rows,preds) if r['target']['args']]
    arg_correct=sum(p==r['target'] for r,p in arg_rows)
    arg_cond=sum(p is not None and p['skill']==r['target']['skill'] for r,p in arg_rows)
    stats['arg_exact']=arg_correct/max(1,len(arg_rows))
    stats['arg_conditional']=arg_correct/max(1,arg_cond)
    stats['arg_count']=len(arg_rows)
    stats['macro'] = sum(c/n for c,n in stats['per_skill'].values())/len(stats['per_skill'])
    stats['loss'] = loss/count
    stats['score'] = (stats['macro']+stats['exact_rate'])/2
    return stats


def save(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-checkpoint',type=Path,default=ROOT/'checkpoints/nimo_v4_pretrain/best.pt')
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--samples-per-epoch',type=int,default=65536)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--patience',type=int,default=100)
    p.add_argument('--skill-weight',type=float,default=0.25)
    p.add_argument('--arg-weight',type=float,default=0.5)
    p.add_argument('--semantic-mix',type=float,default=0.20)
    p.add_argument('--consistency-weight',type=float,default=0.1)
    p.add_argument('--smoothing',type=float,default=0.01)
    p.add_argument('--family-mix',type=float,default=0.5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--full-alignment-check', action='store_true', help='Re-encode every train row instead of checking a deterministic sample of 1024')
    a=p.parse_args()
    if not (0<a.semantic_mix<1 and math.isfinite(a.arg_weight) and a.arg_weight>=0): p.error('Invalid semantic/argument settings')
    if min(a.epochs,a.batch_size,a.samples_per_epoch,a.patience)<1 or not (0<=a.smoothing<1 and 0<=a.family_mix<=1 and math.isfinite(a.skill_weight) and a.skill_weight>=0 and math.isfinite(a.lr) and a.lr>0):
        p.error('Invalid training settings')
    if a.batch_size%2 or a.samples_per_epoch%a.batch_size or not math.isfinite(a.consistency_weight) or a.consistency_weight<0:
        p.error('Require even batch size, divisible sample count and finite nonnegative consistency weight')
    if a.run_dir.exists():
        p.error('Run directory already exists; choose a new one (no overwrite)')
    torch.manual_seed(a.seed); random.seed(a.seed)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    if device.type=='cuda': torch.cuda.manual_seed_all(a.seed)
    bf16=device.type=='cuda' and torch.cuda.is_bf16_supported()
    ck=torch.load(a.init_checkpoint,map_location='cpu',weights_only=True)
    data=ROOT/'data/nimo_v3/nimo_v41_byte'
    meta=json.loads((data/'metadata.json').read_text())
    tok=ROOT/'tokenizer'/meta['tokenizer_file']
    if digest(tok)!=meta['tokenizer_sha256'] or digest(tok)!=ck['tokenizer_sha256']:
        raise ValueError('Tokenizer mismatch')
    merges,vocab,specials=load(tok)
    codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'])
    if codec.manifest!=meta['action_tokens'] or codec.manifest!=ck['action_tokens'] or codec.vocab_size!=ck['config']['vocab_size'] or codec.vocab_size!=meta['vocab_size'] or meta['context_length']!=ck['config']['context_length']:
        raise ValueError('Action vocabulary or context mismatch')
    if ck.get('stage') != 'v4_language_pretraining':
        raise ValueError('V4.3 requires language-pretraining checkpoint (not instruction weights)')
    # Verify frozen held-out manifest; do not load or score its labels during training.
    holdout=ROOT/'data/nimo_v42_benchmark'
    frozen=json.loads((holdout/'manifest.json').read_text())
    if frozen['kind']!='synthetic_heldout_v42' or digest(holdout/'test.jsonl')!=frozen['test_sha256']:
        raise ValueError('Frozen benchmark integrity failed')
    for name, expected in frozen['excluded_source_sha256'].items():
        if digest(ROOT/name)!=expected: raise ValueError('Dataset changed since benchmark freeze: '+name)
    dev_path=ROOT/'data/nimo_v3e/challenge.jsonl'
    dev_manifest=json.loads((dev_path.parent/'generation_stats.json').read_text())
    if digest(dev_path)!=dev_manifest['sha256']['challenge']: raise ValueError('Development challenge changed')
    dev_rows=read_rows(dev_path)
    for r in dev_rows: validate(r)
    train_rows=read_rows(data/'train.jsonl'); val_rows=read_rows(data/'val.jsonl')
    train_ds=InstructionDataset(data/'train.pt'); val_ds=InstructionDataset(data/'val.pt')
    # Check alignment before training; all validation rows and deterministic train sample by default.
    for rows,ds in [(train_rows,train_ds),(val_rows,val_ds)]:
        if len(rows)!=len(ds): raise ValueError('Tokenized row count mismatch')
        indices = range(len(rows)) if a.full_alignment_check or rows is val_rows else random.Random(0).sample(range(len(rows)),min(1024,len(rows)))
        for i in indices:
            if ds.rows[i]!=make_record(rows[i],codec,merges,specials,encode):
                raise ValueError('Tokenized data does not match source rows')
    print('Token alignment check: PASS (all val; '+('all train' if a.full_alignment_check else 'up to 1024 train rows')+')',flush=True)
    replay_n=int(meta['replay_count'])
    if not 0<replay_n<len(train_rows) or len(train_rows)-replay_n!=meta['semantic_count']: raise ValueError('Replay metadata mismatch')
    replay_weights=sampling_weights(train_rows[:replay_n],a.family_mix)
    semantic_weights=sampling_weights(train_rows[replay_n:],a.family_mix)
    rs,ss=sum(replay_weights),sum(semantic_weights)
    weights=[w*(1-a.semantic_mix)/rs for w in replay_weights]+[w*a.semantic_mix/ss for w in semantic_weights]
    print('Semantic sampling mass:',a.semantic_mix, 'Replay:',1-a.semantic_mix)
    rp, rw, ri = build_pairs(train_rows[:replay_n], weights[:replay_n])
    sp, sw, si = build_pairs(train_rows[replay_n:], weights[replay_n:])
    pairs=rp+[(i+replay_n,j+replay_n) for i,j in sp]
    sampler=PairBatchSampler(pairs,rw+sw,a.samples_per_epoch,a.batch_size,a.seed+1)
    val_pairs, _, _=build_pairs(val_rows)
    dev_pairs, _, _=build_pairs(dev_rows)
    print(f'Paired replay: {len(rp)} ({ri} invariant); semantic: {len(sp)} ({si} invariant)')
    collate=partial(collate_instruction,pad_id=specials['<PAD>'])
    train_loader=DataLoader(train_ds,batch_sampler=sampler,collate_fn=collate)
    val_loader=DataLoader(val_ds,batch_size=a.batch_size,shuffle=False,collate_fn=collate)
    module,cls=ck['model_class'].split(':',1)
    config=ModelConfig(**ck['config'])
    model=getattr(importlib.import_module(module),cls)(config).to(device)
    model.load_state_dict(ck['model'],strict=True)
    skill_ids=torch.tensor(codec.allowed([]),device=device,dtype=torch.long)
    argument_groups=[torch.tensor([i for (f,_),i in codec.ids.items() if f==field],device=device,dtype=torch.long) for field in sorted({f for f,_ in codec.ids if f!='skill'})]
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01)
    # Short warmup followed by cosine decay to 10% of initial LR.
    warmup=min(128,max(1,len(train_loader)//2))
    total_steps=a.epochs*len(train_loader)
    def scale(step):
        if step<warmup: return (step+1)/warmup
        progress=min(1.,(step-warmup)/max(1,total_steps-warmup-1))
        return 0.1+0.9*(1+math.cos(math.pi*progress))/2
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,scale)
    a.run_dir.mkdir(parents=True,exist_ok=False)
    manifest={**vars(a),'init_checkpoint':str(a.init_checkpoint),'run_dir':str(a.run_dir),
              'init_sha256':digest(a.init_checkpoint),'frozen_test_sha256':frozen['test_sha256'],'dev_sha256':digest(dev_path),'selection':'0.75 val mean micro/macro + 0.25 dev mean micro/macro (same as V4.2); separate safety/pair checkpoints','data_hashes':{name:digest(data/name) for name in ('metadata.json','train.pt','val.pt','train.jsonl','val.jsonl')}}
    (a.run_dir/'run_config.json').write_text(json.dumps(manifest,indent=2))
    def assess():
        stats=evaluate(model,val_loader,val_rows,codec,merges,specials,device,val_pairs)
        dev_preds=predict(model,dev_rows,codec,merges,specials,encode,device,constrained=True)
        dev=summarize(dev_rows,dev_preds)
        dev['paired']=paired_stats(dev_rows,dev_preds,dev_pairs)
        dev['macro']=sum(c/n for c,n in dev['per_skill'].values())/len(dev['per_skill'])
        stats['dev']=dev
        stats['val_score']=stats['score']
        # Pre-registered selection: 75% legacy validation, 25% old development challenge.
        stats['score']=.75*stats['val_score']+.25*(dev['exact_rate']+dev['macro'])/2
        return stats
    base=assess()
    best=base; best_epoch=0; bad=0
    def checkpoint(epoch,stats):
        return {'model':model.state_dict(),'config':asdict(config),'model_class':ck['model_class'],
                'tokenizer_file':meta['tokenizer_file'],'tokenizer_sha256':meta['tokenizer_sha256'],
                'action_tokens':codec.manifest,'dataset':'nimo_v41_byte','metadata_sha256':digest(data/'metadata.json'),
                'val_jsonl_sha256':digest(data/'val.jsonl'),'epoch':epoch,'val_loss':stats['loss'],
                'val_exact_rate':stats['exact_rate'],'val_macro_exact_rate':stats['macro'],
                'val_skill_rate':stats['skill']/len(val_rows),'selection_score':stats['score'],
                'dev_exact_rate':stats['dev']['exact_rate'],'dev_macro_exact_rate':stats['dev']['macro'],'frozen_test_sha256':frozen['test_sha256'],'val_arg_exact_rate':stats['arg_exact'],'val_arg_conditional_rate':stats['arg_conditional'],'paired_val':stats['paired'],'paired_dev':stats['dev']['paired'],'consistency_weight':a.consistency_weight,'source_epoch':ck['epoch'],'init_checkpoint_sha256':manifest['init_sha256']}
    criteria={'best_micro':lambda v:(v['exact_rate'],v['macro'],-v['loss']),
              'best_macro':lambda v:(v['macro'],v['exact_rate'],-v['loss']),
              'best_args':lambda v:(v['arg_exact'],v['exact_rate'],-v['loss']),
              'best_loss':lambda v:(-v['loss'],v['exact_rate']),
              'best':lambda v:(v['score'],v['exact_rate'],-v['loss']),
              'best_val':lambda v:(v['val_score'],v['exact_rate'],-v['loss']),
              'best_dev':lambda v:(v['dev']['exact_rate'],v['dev']['macro'],v['exact_rate']),
              'best_pair':lambda v:(.75*v['paired']['both_rate']+.25*v['dev']['paired']['both_rate'],v['score']),
              'best_safety':lambda v:(-sum(vv['paired']['missed_stop']+vv['non_no_action_on_no_action']+vv['unavailable_arm_predictions'] for vv in (v,v['dev'])),v['score'])}
    leaders={name:(fn(base),0) for name,fn in criteria.items()}
    for name in criteria: save(a.run_dir/(name+'.pt'),checkpoint(0,base))
    (a.run_dir/'baseline.json').write_text(json.dumps(base,indent=2))
    print(f'Device {device} | Parameters {sum(p.numel() for p in model.parameters()):,} | BF16 {bf16}')
    print(f'Baseline epoch 0: micro {base["exact_rate"]:.2%} | macro {base["macro"]:.2%} | score {base["score"]:.4f}')
    print('Selection: validation + old challenge development only. Frozen test never evaluated here. No physical safety certification.')
    fields=['epoch','action_loss','intent_loss','argument_loss','consistency_loss','val_loss','micro','macro','arg_exact','arg_conditional','score','dev_exact','dev_macro','dev_wrong_action','dev_arm_unavailable','val_both_rate','dev_both_rate','val_consistency','dev_consistency','val_missed_stop','dev_missed_stop','saved','seconds']
    with (a.run_dir/'metrics.csv').open('w',newline='') as f:
        csv.writer(f).writerow(fields)
    del train_rows,weights
    for epoch in range(1,a.epochs+1):
        start=time.perf_counter(); model.train(); action_total=intent_total=arg_total=cons_total=0.
        for i,(x,y) in enumerate(train_loader,1):
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):
                z=model(x)
                loss,action,intent,args=objective(z,y,skill_ids,argument_groups,a.skill_weight,a.arg_weight,a.smoothing)
                cons=consistency_loss(z,y,skill_ids)
                loss=loss+a.consistency_weight*cons
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite objective')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step(); scheduler.step()
            action_total+=action.item(); intent_total+=intent.item(); arg_total+=args.item(); cons_total+=cons.item()
            if i==1 or i%20==0 or i==len(train_loader):
                print(f'Epoch {epoch}/{a.epochs} | Step {i}/{len(train_loader)} | Action {action.item():.4f} | Intent {intent.item():.4f} | Args {args.item():.4f} | JS {cons.item():.5f} | LR {optimizer.param_groups[0]["lr"]:.3e}',flush=True)
        stats=assess()
        updated=[]
        for name,fn in criteria.items():
            value=fn(stats)
            if value>leaders[name][0]:
                leaders[name]=(value,epoch)
                save(a.run_dir/(name+'.pt'),checkpoint(epoch,stats)); updated.append(name)
        improved='best' in updated
        if improved: best=stats; best_epoch=epoch; bad=0
        else: bad+=1
        save(a.run_dir/'last.pt',checkpoint(epoch,stats))
        with (a.run_dir/'metrics.csv').open('a',newline='') as f:
            csv.writer(f).writerow([epoch,action_total/len(train_loader),intent_total/len(train_loader),arg_total/len(train_loader),cons_total/len(train_loader),stats['loss'],stats['exact_rate'],stats['macro'],stats['arg_exact'],stats['arg_conditional'],stats['score'],stats['dev']['exact_rate'],stats['dev']['macro'],stats['dev']['non_no_action_on_no_action'],stats['dev']['unavailable_arm_predictions'],stats['paired']['both_rate'],stats['dev']['paired']['both_rate'],stats['paired']['invariant_rate'],stats['dev']['paired']['invariant_rate'],stats['paired']['missed_stop'],stats['dev']['paired']['missed_stop'],';'.join(updated),time.perf_counter()-start])
        print(f'Epoch {epoch} | Val loss {stats["loss"]:.6f} | Micro {stats["exact_rate"]:.2%} | Macro {stats["macro"]:.2%} | Dev {stats["dev"]["exact_rate"]:.2%} | Joint {stats["score"]:.2%} | Best epoch {best_epoch} | Patience {bad}/{a.patience}',flush=True)
        print('Arguments exact:',f"{stats['arg_exact']:.2%}",'Conditional:',f"{stats['arg_conditional']:.2%}",'Saved:',updated,flush=True)
        print('Paired val:',stats['paired'],'Paired dev:',stats['dev']['paired'],flush=True)
        print('Per-skill:',stats['per_skill'],'| Unexpected actions:',stats['non_no_action_on_no_action'],flush=True)
        if bad>=a.patience: break
    print(f'Best epoch {best_epoch} | Micro {best["exact_rate"]:.2%} | Macro {best["macro"]:.2%} | {a.run_dir / "best.pt"}')
    print('Selected epochs:',{name:epoch for name,(_,epoch) in leaders.items()})
    if best_epoch==0: print('Combined metric did not improve; best.pt retains initialization weights.')


if __name__=='__main__': main()
