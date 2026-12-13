"""Offline skill-token fusion. Calibrate on val only, then evaluate fixed weights."""
import argparse
from collections import defaultdict, Counter
import importlib
import json
import time
from pathlib import Path

import torch
from decision.nimo_v5_model import (ROOT,DATA,DEV,REGRESSION,SKILLS,SKILL_CAT,CATEGORIES,
    digest,read_rows,get_device,load_decision,decision_probs,parameter_count,normalized,features)
from tokenizer.bpe import load,encode
from data.action_codec_v3 import ActionCodec,make_prefix
from model.config import ModelConfig
from evaluation.action_metrics_v3 import predict,summarize

FLOOR_MIX=0.02


def load_slm(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    tok=ROOT/'tokenizer'/ck['tokenizer_file']
    if digest(tok)!=ck['tokenizer_sha256']: raise ValueError('SLM tokenizer hash mismatch')
    merges,vocab,specials=load(tok)
    codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'])
    if codec.manifest!=ck['action_tokens'] or codec.vocab_size!=ck['config']['vocab_size']:
        raise ValueError('SLM action schema mismatch')
    if digest(DATA/'val.jsonl')!=ck['val_jsonl_sha256'] or digest(DATA/'metadata.json')!=ck['metadata_sha256']:
        raise ValueError('SLM dataset mismatch')
    module,cls=ck['model_class'].split(':',1)
    model=getattr(importlib.import_module(module),cls)(ModelConfig(**ck['config'])).to(device)
    model.load_state_dict(ck['model'],strict=True); model.eval()
    return model,codec,merges,specials,ck


def prior(p,q,mode):
    if mode=='skill':
        return ((1-FLOOR_MIX)*p+FLOOR_MIX/len(SKILLS)).log()
    if mode=='category':
        return ((1-FLOOR_MIX)*q+FLOOR_MIX/len(CATEGORIES)).log()[:,SKILL_CAT]
    raise ValueError('Unknown guidance mode')


@torch.inference_mode()
def guided_predict(model,rows,codec,merges,specials,device,p,q,mode='skill',alpha=0.5,batch_size=128):
    """Same grammar as existing evaluator. Add soft evidence ONLY at first token."""
    if alpha==0:
        return predict(model,rows,codec,merges,specials,encode,device,constrained=True,batch_size=batch_size)
    if alpha<0 or not torch.isfinite(torch.tensor(alpha)): raise ValueError('Invalid fusion weight')
    evidence=prior(p,q,mode).to(device)
    skill_ids=torch.tensor([codec.ids['skill',s] for s in SKILLS],device=device)
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        prefix=make_prefix(r,merges,specials,encode)
        if len(prefix)+4>model.config.context_length: raise ValueError('Context too long')
        groups[len(prefix)].append((i,prefix))
    result=[None]*len(rows); model.eval()
    for group in groups.values():
        for start in range(0,len(group),batch_size):
            batch=group[start:start+batch_size]
            x=torch.tensor([prefix for _,prefix in batch],dtype=torch.long,device=device)
            original_ix=torch.tensor([i for i,_ in batch],device=device)
            outputs=[[] for _ in batch]; active=[True]*len(batch)
            for step in range(4):
                logits=model(x)[:,-1,:].float()
                if step==0:
                    scores=logits.index_select(1,skill_ids)+alpha*evidence[original_ix]
                    ids=skill_ids[scores.argmax(1)]
                else:
                    masks=defaultdict(list)
                    for i in range(len(batch)):
                        masks[tuple(codec.allowed(outputs[i])) if active[i] else (codec.eos,)].append(i)
                    ids=torch.full((len(batch),),codec.eos,device=device,dtype=torch.long)
                    for allowed,indices in masks.items():
                        ix=torch.tensor(indices,device=device); tokens=torch.tensor(allowed,device=device)
                        ids[ix]=tokens[logits[ix][:,tokens].argmax(-1)]
                for i,t in enumerate(ids.tolist()):
                    if active[i]:
                        outputs[i].append(t)
                        if t==codec.eos: active[i]=False
                if not any(active): break
                x=torch.cat((x,ids[:,None]),1)
            for (i,_),tokens in zip(batch,outputs): result[i]=codec.decode_action(tokens)
    return result


def metrics(rows,preds,base=None):
    s=summarize(rows,preds)
    s['macro']=sum(c/n for c,n in s['per_skill'].values())/len(s['per_skill'])
    s['missed_stop']=sum(r['target']['skill']=='stop' and p!=r['target'] for r,p in zip(rows,preds))
    s['stop_total']=sum(r['target']['skill']=='stop' for r in rows)
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[r['text']].append(i)
    pairs=[ix for ix in groups.values() if len(ix)==2 and {rows[i]['state']['arm_available'] for i in ix}=={True,False}]
    invariant=[ix for ix in pairs if rows[ix[0]]['target']==rows[ix[1]]['target']]
    s['paired_total']=len(pairs); s['paired_exact']=sum(all(preds[i]==rows[i]['target'] for i in ix) for ix in pairs)
    s['invariant_total']=len(invariant); s['invariant_consistent']=sum(preds[ix[0]]==preds[ix[1]] for ix in invariant)
    if base is not None:
        s['fixed']=sum(b!=r['target'] and p==r['target'] for r,b,p in zip(rows,base,preds))
        s['regressed']=sum(b==r['target'] and p!=r['target'] for r,b,p in zip(rows,base,preds))
        s['changed_skill']=sum((b or {}).get('skill')!=(p or {}).get('skill') for b,p in zip(base,preds))
    return s


def no_regression(s,b):
    return all(s[k]<=b[k] for k in ('missed_stop','non_no_action_on_no_action','unavailable_arm_predictions')) and s['exact']>=b['exact']


def select(records,baseline):
    # Alpha zero remains eligible. Prefer the smallest intervention on ties.
    eligible=[r for r in records if no_regression(r,baseline)]
    return max(eligible,key=lambda r:(r['exact'],r['macro'],-r['alpha']))


def verify_regression():
    manifest=json.loads((REGRESSION/'manifest.json').read_text())
    if manifest['kind']!='synthetic_heldout_v42' or digest(REGRESSION/'test.jsonl')!=manifest['test_sha256']:
        raise ValueError('Regression benchmark integrity failure')
    for name,expected in manifest['excluded_source_sha256'].items():
        if digest(ROOT/name)!=expected: raise ValueError('Frozen source changed: '+name)
    return manifest


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    a.add_argument('--slm',type=Path,default=Path('checkpoints/nimo_v43_js00/best.pt'))
    a.add_argument('--decision',type=Path,default=Path('checkpoints/nimo_v5_decision/best.pt'))
    a.add_argument('--split',choices=['val','dev','regression'],default='val')
    a.add_argument('--calibrate',action='store_true'); a.add_argument('--calibration',type=Path)
    a.add_argument('--report-dir',type=Path,required=True); a.add_argument('--batch-size',type=int,default=128)
    a.add_argument('--text'); a.add_argument('--arm',choices=['true','false'],default='false')
    args=a.parse_args()
    if args.report_dir.exists(): a.error('Report directory already exists; choose a new one')
    if args.batch_size<1: a.error('Invalid batch size')
    if args.calibrate and (args.split!='val' or args.text is not None or args.calibration): a.error('Calibration permitted only on val, no other calibration file')
    if not args.calibrate and args.calibration is None: a.error('Provide --calibration from val run')
    device=get_device(args.device); manifest=verify_regression()
    model,codec,merges,specials,ck=load_slm(args.slm,device)
    dm,dck=load_decision(args.decision,device)
    if dck['train_sha256']!=digest(DATA/'train.jsonl') or dck['val_sha256']!=digest(DATA/'val.jsonl') or dck['test_sha256']!=manifest['test_sha256']:
        raise ValueError('Decision checkpoint dataset mismatch')
    identity={'slm_sha256':digest(args.slm),'decision_sha256':digest(args.decision),'val_sha256':digest(DATA/'val.jsonl'),
              'test_sha256':manifest['test_sha256'],'floor_mix':FLOOR_MIX}
    total=parameter_count(model)+parameter_count(dm)
    print(f'SLM {parameter_count(model):,} + Decision {parameter_count(dm):,} = {total:,} params',flush=True)
    if not args.calibrate:
        cal=json.loads(args.calibration.read_text())
        if cal['identity']!=identity: raise ValueError('Calibration checkpoint/data mismatch')
    if args.text is not None:
        rows=[{'text':args.text,'state':{'arm_available':args.arm=='true'}}]
    else:
        path={'val':DATA/'val.jsonl','dev':DEV,'regression':REGRESSION/'test.jsonl'}[args.split]
        rows=read_rows(path)
    def timed(call):
        if device.type=='cuda': torch.cuda.synchronize(device)
        start=time.perf_counter()
        result=call()
        if device.type=='cuda': torch.cuda.synchronize(device)
        return result,time.perf_counter()-start

    (p,q),decision_seconds=timed(lambda: decision_probs(dm,rows,device,args.batch_size))
    args.report_dir.mkdir(parents=True,exist_ok=False)
    base,baseline_seconds=timed(lambda: guided_predict(model,rows,codec,merges,specials,device,p,q,alpha=0,batch_size=args.batch_size))
    timings={'decision_seconds':decision_seconds,'baseline_seconds':baseline_seconds}

    def timed_guidance(mode,alpha):
        preds,seconds=timed(lambda: guided_predict(model,rows,codec,merges,specials,device,p,q,mode,alpha,args.batch_size))
        timings[f'{mode}_{alpha:g}_seconds']=seconds
        return preds
    if args.text is not None:
        mode,alpha=cal['selected']['mode'],cal['selected']['alpha']
        out=timed_guidance(mode,alpha)
        record={'input':rows[0],'baseline':base[0],'guided':out[0],'mode':mode,'alpha':alpha,
                'timings':timings,'decision_skill_prob':dict(zip(SKILLS,p[0].tolist())),'decision_category_prob':dict(zip(CATEGORIES,q[0].tolist()))}
        (args.report_dir/'prediction.json').write_text(json.dumps(record,indent=2))
        print(json.dumps(record,indent=2)); print('Dry run only; no execution.'); return
    records=[]; base_stats=metrics(rows,base,base)
    def report(mode,alpha,preds):
        r={'mode':mode,'alpha':alpha,**metrics(rows,preds,base)}
        assert r['fixed']-r['regressed']==r['exact']-base_stats['exact']
        records.append(r)
        path=args.report_dir/f'{mode}_{alpha:g}.jsonl'
        path.write_text(''.join(json.dumps({**row,'prediction':pr,'baseline':b,'exact_ok':pr==row['target']})+'\n' for row,pr,b in zip(rows,preds,base)),encoding='utf-8')
        print(f'{mode:8} alpha={alpha:g} | Exact {r["exact"]}/{len(rows)} {r["exact_rate"]:.2%} | Skill {r["skill"]/len(rows):.2%} | Macro {r["macro"]:.2%} | Fixed {r["fixed"]} | Regressed {r["regressed"]} | Both {r["paired_exact"]}/{r["paired_total"]} | Missed stop {r["missed_stop"]}/{r["stop_total"]} | Unexpected {r["non_no_action_on_no_action"]} | Arm unavailable {r["unavailable_arm_predictions"]}',flush=True)
        return r
    baseline=report('baseline',0.,base)
    if args.calibrate:
        for mode in ('category','skill'):
            for alpha in (0.25,0.5,1.,2.):
                report(mode,alpha,timed_guidance(mode,alpha))
        by_mode={m:select([baseline]+[r for r in records if r['mode']==m],baseline) for m in ('category','skill')}
        selected=select(records,baseline)
        cal={'identity':identity,'selected':{k:selected[k] for k in ('mode','alpha')},
             'by_mode':{m:{k:r[k] for k in ('mode','alpha')} for m,r in by_mode.items()},
             'rule':'validation exact nondecreasing; missed_stop/unexpected/unavailable-arm nonincreasing; then maximize exact and macro, prefer smaller alpha; alpha=0 allowed'}
        (args.report_dir/'calibration.json').write_text(json.dumps(cal,indent=2))
    else:
        configs={(r['mode'],r['alpha']) for r in [cal['selected'],*cal['by_mode'].values()]}
        for mode,alpha in sorted(configs):
            if alpha==0: continue
            report(mode,alpha,timed_guidance(mode,alpha))
    y=torch.tensor([SKILLS.index(r['target']['skill']) for r in rows]); cats=torch.tensor(SKILL_CAT)[y]
    decision_stats={'execution_skill_accuracy':p.argmax(1).eq(y).float().mean().item(),
                    'execution_category_accuracy':q.argmax(1).eq(cats).float().mean().item()}
    timings['scope']='Single pass batch wall time with CUDA synchronization; includes host preparation, no warmup, not per-request p50/p95 or Pi latency.'
    summary={'identity':identity,'split':args.split,'parameters':total,'decision_only':decision_stats,'timings':timings,
             'selected':cal['selected'],'candidates':records}
    (args.report_dir/'summary.json').write_text(json.dumps(summary,indent=2))
    print('Decision only:',decision_stats,'| Selected on val:',cal['selected'])
    print('Regression/dev results are not used to select alpha. No physical execution or safety certification.')

if __name__=='__main__': main()
