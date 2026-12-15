"""Isolated SLM intent SFT; validation selects weights, synthetic scores follow validation selection."""
import argparse
from collections import Counter
from dataclasses import replace,asdict
from functools import partial
import importlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader,WeightedRandomSampler
from data.action_codec_v3 import ActionCodec
from data.instruction_dataset import InstructionDataset,collate_instruction
from data.intent_vnext import CONTRACT,SCHEMA,ADAPTER_CONTRACT,AdapterCodec,TAGGED_CONTRACT
from evaluation.action_metrics_v3 import predict,summarize
from model.config import ModelConfig
from tokenizer.bpe import load,encode
from training.train_nimo_v43 import ROOT,digest,read_rows,objective,save


def assess(model,rows,codec,merges,specials,device,batch_size):
    preds=predict(model,rows,codec,merges,specials,encode,device,constrained=True,batch_size=batch_size)
    result=summarize(rows,preds)
    result['macro']=sum(c/n for c,n in result['per_skill'].values())/len(result['per_skill'])
    for source in ('synthetic','legacy_development'):
        subset=[(r,p) for r,p in zip(rows,preds) if r['source']==source]
        if subset:result[source]=summarize([r for r,p in subset],[p for r,p in subset])
    result['missed_stop']=sum(r['target']['skill']=='stop' and p!=r['target'] for r,p in zip(rows,preds))
    result['safety_errors']=result['non_no_action_on_no_action']+result['unavailable_arm_predictions']+result['missed_stop']
    return result,preds


def research_rank(stats):
    positive=[stats['per_skill'][s] for s in ('approach_object','query_visible') if s in stats['per_skill']]
    coverage=sum(c for c,n in positive)/max(1,sum(n for c,n in positive))
    return coverage>=.8,-stats['safety_errors'],(stats['macro']+stats['exact_rate'])/2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--init',type=Path,default=ROOT/'checkpoints/nimo_v43_js00/best.pt')
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--steps',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--defer-test',action='store_true',help='Keep test closed until the composed policy is frozen')
    p.add_argument('--teacher-weight',type=float,default=2.,help='Legacy KL weight at temperature 2')
    p.add_argument('--adapter',action='store_true',help='Train small adapters and new token rows; preserve the frozen base exactly')
    a=p.parse_args()
    if a.out.exists():p.error('Choose a new run directory')
    if min(a.epochs,a.steps,a.batch_size)<1 or not math.isfinite(a.lr) or a.lr<=0 or not math.isfinite(a.teacher_weight) or a.teacher_weight<0:p.error('Invalid training settings')
    random.seed(42);torch.manual_seed(42);torch.set_num_threads(2);device=torch.device(a.device)
    if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(.13)
    meta=json.loads((a.data/'metadata.json').read_text());assert meta['contract']==CONTRACT
    tagged=meta.get('input_contract')==TAGGED_CONTRACT
    if meta.get('input_contract') not in (None,TAGGED_CONTRACT):p.error('Unknown input contract')
    if tagged and (a.adapter or a.teacher_weight!=0):p.error('Tagged full SLM requires --teacher-weight 0; legacy teacher was trained on a different prompt')
    tok=ROOT/'tokenizer'/meta['tokenizer_file'];assert digest(tok)==meta['tokenizer_sha256']
    merges,vocab,specials=load(tok);data_codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'],schema=SCHEMA)
    assert data_codec.manifest==meta['action_tokens']
    codec=AdapterCodec(len(vocab)+len(specials),specials['<EOS>']) if a.adapter else data_codec
    for split in ('train','val','test'):assert digest(a.data/(split+'.jsonl'))==meta['splits'][split]['sha256']
    ck=torch.load(a.init,map_location='cpu',weights_only=True)
    assert ck['tokenizer_sha256']==meta['tokenizer_sha256']
    resume=tagged and ck.get('contract')==TAGGED_CONTRACT
    if ck.get('contract') is not None and not resume:raise ValueError('Initialize from preserved baseline or a compatible tagged checkpoint')
    if resume and ck['action_tokens']!=data_codec.manifest:raise ValueError('Tagged resume vocabulary mismatch')
    module,cls=ck['model_class'].split(':');model_class=getattr(importlib.import_module(module),cls)
    teacher=None
    if not a.adapter and a.teacher_weight>0:
        teacher=model_class(ModelConfig(**ck['config']));teacher.load_state_dict(ck['model'],strict=True)
        teacher=teacher.to(device).eval().requires_grad_(False)
    old_to_new=list(range(ck['config']['vocab_size']))
    for token in ck['action_tokens']:old_to_new[token['id']]=codec.ids[token['field'],token['value']]
    old_to_new=torch.tensor(old_to_new,device=device)
    new_to_old=torch.full((codec.vocab_size,),specials['<PAD>'],device=device,dtype=torch.long)
    new_to_old[old_to_new]=torch.arange(len(old_to_new),device=device)
    config=replace(ModelConfig(**ck['config']),vocab_size=codec.vocab_size)
    if a.adapter:
        from model.intent_adapter import IntentNIMO
        model=IntentNIMO(config);model.base.load_state_dict(ck['model'],strict=True)
        module,cls='model.intent_adapter','IntentNIMO'
    else:
        model=model_class(config)
        state=model.state_dict();source=ck['model'];embedding='embedding.token_embedding.weight'
        for key in state:
            if key not in (embedding,'lm_head.weight'):state[key]=source[key]
        state[embedding][:len(vocab)+len(specials)]=source[embedding][:len(vocab)+len(specials)]
        for token in ck['action_tokens']:state[embedding][codec.ids[token['field'],token['value']]]=source[embedding][token['id']]
        state['lm_head.weight']=state[embedding];model.load_state_dict(state,strict=True);del source,state
    if resume:
        assert all(torch.equal(value,ck['model'][key]) for key,value in model.state_dict().items()),'Tagged warm-start changed weights before training'
    del ck
    parameters=sum(p.numel() for p in model.parameters());assert parameters+77736<5_000_000
    model=model.to(device);bf16=device.type=='cuda' and torch.cuda.is_bf16_supported()
    train=read_rows(a.data/'train.jsonl');val=read_rows(a.data/'val.jsonl')
    indices=list(range(len(train)))
    if a.adapter:
        indices=[i for i,row in enumerate(train) if row['source']=='synthetic']
        train=[train[i] for i in indices]
        val=[row for row in val if row['source']=='synthetic']
    def group(row):
        if row.get('curriculum')=='contrast_v2':return 'contrast',row['target']['skill']
        if row.get('curriculum')=='hard_cases_v1':return ('hard_stop' if row['target']['skill']=='stop' else 'hard_reject' if row['target']['skill']=='no_action' else 'hard_other'),row['target']['skill']
        if row.get('curriculum'):return 'curriculum',row['target']['skill']
        if row.get('family','').startswith('owner_development/'):return 'anchor',row['target']['skill']
        if row['source']=='synthetic':kind='new_target' if row['target']['skill']!='no_action' else 'new_reject'
        else:kind='legacy_semantic' if row.get('legacy_semantic') else 'legacy_template'
        return kind,row['target']['skill']
    counts=Counter(map(group,train));skills=Counter(kind for kind,skill in counts)
    masses={'new_target':.05,'new_reject':.05,'legacy_semantic':.15,'legacy_template':.05,'curriculum':.10,'anchor':.05,'hard_stop':.05,'hard_reject':.10,'hard_other':.05,'contrast':.35}
    weights=[masses[group(r)[0]]/skills[group(r)[0]]/counts[group(r)] for r in train]
    sampler=WeightedRandomSampler(weights,a.steps*a.batch_size,replacement=True,generator=torch.Generator().manual_seed(43))
    records=InstructionDataset(a.data/'train.pt')
    if a.adapter:
        records.rows=[records.rows[i] for i in indices]
        remap=list(range(codec.vocab_size))
        for token in data_codec.manifest:remap[token['id']]=codec.ids[token['field'],token['value']]
        for row in records.rows:
            row['input_ids']=[remap[t] for t in row['input_ids']]
            row['labels']=[remap[t] if t>=0 else t for t in row['labels']]
    dataset=[(*records[i],row['source']=='legacy_development') for i,row in enumerate(train)]
    def collate(batch):
        x,y=collate_instruction([(x,y) for x,y,_ in batch],pad_id=specials['<PAD>'])
        return x,y,torch.tensor([legacy for _,_,legacy in batch])
    loader=DataLoader(dataset,batch_size=a.batch_size,sampler=sampler,collate_fn=collate)
    skill_ids=torch.tensor(codec.allowed([]),device=device)
    groups=[torch.tensor([v for (f,_),v in codec.ids.items() if f==field],device=device) for field in sorted({f for f,_ in codec.ids if f!='skill'})]
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:min(1.,(step+1)/32)*(.1+.9*(1+math.cos(math.pi*min(step/(a.epochs*a.steps),1)))/2))
    contract=TAGGED_CONTRACT if tagged else ADAPTER_CONTRACT if a.adapter else CONTRACT
    a.out.mkdir(parents=True);manifest={'contract':contract,'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
      'weights_continued':resume,'optimizer_resumed':False,
      'decision_sha256':meta.get('decision_sha256'),'input_contract':meta.get('input_contract'),
      'init_sha256':digest(a.init),'metadata_sha256':digest(a.data/'metadata.json'),'parameters':parameters,'brain_parameters_with_reserved_decision':parameters+77736,
      'selection':'Research: >=80% positive-task exact coverage first, then minimum validation safety errors and mean macro/exact. This is not a production acceptance gate.',
      'source_sha256':{str(path.relative_to(ROOT)):digest(path) for path in (Path(__file__),ROOT/'data/intent_vnext.py',ROOT/'data/action_codec_v3.py',ROOT/'evaluation/action_metrics_v3.py',ROOT/'model/intent_adapter.py')},
      'distillation':'Base frozen; no teacher needed' if a.adapter else 'Disabled for tagged input; preserve legacy via supervised replay' if tagged else f'Frozen legacy teacher, temperature2, weight{a.teacher_weight}, only legacy training replay action positions; teacher not deployed.',
      'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
      'adapter_scope':'Three scene/rejection intents only; legacy requests use the frozen base. Routing must be evaluated separately.' if a.adapter else None,
      'sampling_group_mass':masses,
      'scope':'Research only. Reused synthetic/owner sets are regression, not fresh independent accuracy. No production selection or hardware connection.'}
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def checkpoint(epoch,stats):
        return {'contract':contract,'model':model.state_dict(),'config':asdict(config),'model_class':module+':'+cls,
          'tokenizer_file':meta['tokenizer_file'],'tokenizer_sha256':meta['tokenizer_sha256'],'action_tokens':codec.manifest,
          'parameters':parameters,'epoch':epoch,'validation':stats,'manifest':manifest}
    baseline,_=assess(model,val,codec,merges,specials,device,a.batch_size)
    (a.out/'baseline.json').write_text(json.dumps(baseline,indent=2)+'\n');save(a.out/'initial.pt',checkpoint(0,baseline))
    best_key=research_rank(baseline);best_epoch=0
    save(a.out/'best.pt',checkpoint(0,baseline))
    print(json.dumps({'event':'baseline','parameters':parameters,'vocab_size':codec.vocab_size,'stats':baseline}),flush=True)
    for epoch in range(1,a.epochs+1):
        started=time.monotonic();model.train();losses=[]
        for step,(x,y,legacy) in enumerate(loader,1):
            x,y,legacy=x.to(device),y.to(device),legacy.to(device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):
                logits=model(x);loss,*_=objective(logits,y,skill_ids,groups,.25,.5,.01)
                if teacher is not None and legacy.any():
                    with torch.no_grad():targets=teacher(new_to_old[x[legacy]]).float()
                    mask=y[legacy].ne(-100)
                    student=F.log_softmax(logits[legacy][mask].float()/2,dim=-1).index_select(1,old_to_new)
                    loss=loss+(a.teacher_weight*4)*F.kl_div(student,F.softmax(targets[mask]/2,dim=-1),reduction='batchmean')
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();schedule.step();losses.append(float(loss.detach()))
            if step%64==0:print(json.dumps({'event':'step','epoch':epoch,'step':step,'loss':sum(losses[-64:])/len(losses[-64:])}),flush=True)
        stats,_=assess(model,val,codec,merges,specials,device,a.batch_size)
        key=research_rank(stats)
        if key>best_key:best_key=key;best_epoch=epoch;save(a.out/'best.pt',checkpoint(epoch,stats))
        save(a.out/'last.pt',checkpoint(epoch,stats))
        row={'epoch':epoch,'loss':sum(losses)/len(losses),'elapsed_s':time.monotonic()-started,'best_epoch':best_epoch,'stats':stats}
        with (a.out/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps({'event':'epoch',**row}),flush=True)
    best=torch.load(a.out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(best['model'])
    if a.adapter:
        original=torch.load(a.init,map_location='cpu',weights_only=True)
        for name,value in model.base.state_dict().items():torch.testing.assert_close(value.cpu(),original['model'][name],rtol=0,atol=0)
        legacy_codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'])
        legacy_rows=read_rows(ROOT/'data/nimo_v3/nimo_v41_byte/val.jsonl')
        legacy_stats,_=assess(model.base,[{**r,'source':'legacy_development'} for r in legacy_rows],legacy_codec,merges,specials,device,a.batch_size)
        (a.out/'preserved_legacy.json').write_text(json.dumps({'bit_exact_base_weights':True,'stats':legacy_stats},indent=2)+'\n')
    if a.defer_test:
        assert digest(a.init)==manifest['init_sha256']
        print(json.dumps({'event':'complete','best_epoch':best_epoch,'init_unchanged':True,'test_opened':False}),flush=True)
        return
    # No training or selection occurs after opening these test labels.
    test=read_rows(a.data/'test.jsonl');test_stats,preds=assess(model,test,codec,merges,specials,device,a.batch_size)
    (a.out/'synthetic_test.json').write_text(json.dumps({'selected_epoch':best_epoch,'stats':test_stats,'scope':meta['test_scope']},indent=2)+'\n')
    (a.out/'synthetic_predictions.jsonl').write_text(''.join(json.dumps({'text':r['text'],'target':r['target'],'prediction':q})+'\n' for r,q in zip(test,preds)))
    assert digest(a.init)==manifest['init_sha256']
    print(json.dumps({'event':'complete','best_epoch':best_epoch,'synthetic_test':test_stats,'init_unchanged':True,
                      'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None}),flush=True)


if __name__=='__main__':main()
