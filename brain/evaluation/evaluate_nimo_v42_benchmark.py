"""Evaluate frozen synthetic held-out benchmark after model selection; no robot actions."""
import argparse
import importlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import torch
from data.freeze_nimo_v42_benchmark import ROOT, OUT, digest, key, read
from data.generators.generate_nimo_v2 import validate
from data.action_codec_v3 import ActionCodec
from tokenizer.bpe import load, encode
from model.config import ModelConfig
from evaluation.action_metrics_v3 import predict, summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True,nargs='+',help='Preselected checkpoint(s); never use this test for checkpoint selection')
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--report-dir',type=Path,required=True)
    a=p.parse_args()
    if a.batch_size<1: p.error('Batch size must be positive')
    if a.report_dir.exists(): p.error('Report directory exists; choose a new one')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    manifest=json.loads((OUT/'manifest.json').read_text()); path=OUT/'test.jsonl'
    if manifest['kind']!='synthetic_heldout_v42' or digest(path)!=manifest['test_sha256']: raise ValueError('Frozen benchmark integrity failed')
    for name,expected in manifest['excluded_source_sha256'].items():
        if digest(ROOT/name)!=expected: raise ValueError('Source changed since benchmark freeze: '+name)
    rows=list(read(path)); pairs=defaultdict(list)
    for i,r in enumerate(rows):
        validate(r); pairs[key(r['text'])].append(i)
    if len(rows)!=2000 or len(pairs)!=1000 or any({rows[i]['state']['arm_available'] for i in ix}!={True,False} or len(ix)!=2 for ix in pairs.values()): raise ValueError('Paired benchmark mismatch')
    a.report_dir.mkdir(parents=True,exist_ok=False)
    summary=[]
    for j,path in enumerate(a.checkpoint):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if 'frozen_test_sha256' in ck and ck['frozen_test_sha256']!=manifest['test_sha256']: raise ValueError('Checkpoint and benchmark mismatch')
        tok=ROOT/'tokenizer'/ck['tokenizer_file']
        if digest(tok)!=ck['tokenizer_sha256']: raise ValueError('Tokenizer mismatch')
        merges,vocab,specials=load(tok); codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'])
        if codec.manifest!=ck['action_tokens'] or codec.vocab_size!=ck['config']['vocab_size']: raise ValueError('Action codec mismatch')
        module,cls=ck['model_class'].split(':',1)
        model=getattr(importlib.import_module(module),cls)(ModelConfig(**ck['config'])).to(device)
        model.load_state_dict(ck['model'],strict=True); model.eval()
        for constrained in (False,True):
            mode='constrained' if constrained else 'raw'
            preds=predict(model,rows,codec,merges,specials,encode,device,constrained=constrained,batch_size=a.batch_size)
            stats=summarize(rows,preds)
            stats['macro']=sum(c/n for c,n in stats['per_skill'].values())/len(stats['per_skill'])
            stats['paired_exact']=sum(all(preds[i]==rows[i]['target'] for i in ix) for ix in pairs.values())
            stats['paired_total']=len(pairs)
            stop=[i for i,r in enumerate(rows) if r['target']['skill']=='stop']
            stats['missed_stop']=sum(preds[i]!=rows[i]['target'] for i in stop); stats['stop_total']=len(stop)
            args=Counter(); wrong=Counter()
            for r,pred in zip(rows,preds):
                t=r['target']
                if pred is None or pred['skill']!=t['skill']: wrong[(t['skill'],pred['skill'] if pred else 'INVALID')]+=1
                else:
                    for field,v in t['args'].items():
                        if pred['args'].get(field)!=v: args[(t['skill'],field)]+=1
            stats['wrong_fields_given_correct_skill']={f'{s}.{f}':v for (s,f),v in args.items()}
            stats['wrong_skills']={f'{s}->{t}':v for (s,t),v in wrong.items()}
            record={'checkpoint':str(path),'checkpoint_sha256':digest(path),'epoch':ck['epoch'],'mode':mode,'test_sha256':manifest['test_sha256'],**stats}
            summary.append(record)
            out=a.report_dir/f'{j:02d}_{mode}.jsonl'
            out.write_text(''.join(json.dumps({**r,'prediction':p,'exact_ok':p==r['target']})+'\n' for r,p in zip(rows,preds)),encoding='utf-8')
            print(f'{path} | Epoch {ck["epoch"]} | {mode} | Exact {stats["exact"]}/{len(rows)} ({stats["exact_rate"]:.2%}) | Skill {stats["skill"]/len(rows):.2%} | Macro {stats["macro"]:.2%} | Both states {stats["paired_exact"]}/{len(pairs)} | Missed stop {stats["missed_stop"]}/{len(stop)}',flush=True)
            print('Unexpected non-no_action:',stats['non_no_action_on_no_action'],'Arm while unavailable:',stats['unavailable_arm_predictions'],'Wrong fields:',stats['wrong_fields_given_correct_skill'],flush=True)
        del model
    (a.report_dir/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Synthetic held-out only. No checkpoint selection, no physical execution. Reports:',a.report_dir)
if __name__=='__main__': main()
