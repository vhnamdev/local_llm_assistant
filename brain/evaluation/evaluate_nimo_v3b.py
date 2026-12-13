"""Compare raw and grammar-constrained compact decoding; offline only."""
import argparse, hashlib, importlib, json
from pathlib import Path
import torch
from tokenizer.bpe import load, encode
from model.config import ModelConfig
from data.action_codec_v3 import ActionCodec
from data.prepare_nimo_v3 import read_rows
from evaluation.action_metrics_v3 import predict,summarize
ROOT=Path(__file__).resolve().parents[1]
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto'); p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/nimo_v3b_byte/best.pt'); p.add_argument('--split',choices=('train','val'),default='val'); p.add_argument('--text'); p.add_argument('--arm',choices=('true','false'),default='false'); a=p.parse_args()
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    tok=ROOT/'tokenizer'/ck['tokenizer_file']
    if digest(tok)!=ck['tokenizer_sha256']: raise ValueError('Tokenizer mismatch')
    merges,vocab,specials=load(tok); codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'])
    if codec.manifest!=ck['action_tokens'] or codec.vocab_size!=ck['config']['vocab_size']: raise ValueError('Action vocabulary mismatch')
    module,cls=ck['model_class'].split(':',1); model=getattr(importlib.import_module(module),cls)(ModelConfig(**ck['config'])).to(device); model.load_state_dict(ck['model']); model.eval()
    data_dir=ROOT/'data/nimo_v3'/ck['dataset']
    if digest(data_dir/'metadata.json')!=ck['metadata_sha256'] or digest(data_dir/'val.jsonl')!=ck['val_jsonl_sha256']: raise ValueError('Dataset mismatch')
    rows=read_rows(data_dir/f'{a.split}.jsonl') if a.text is None else [{'text':a.text,'state':{'arm_available':a.arm=='true'}}]
    print(f'Device: {device} | Epoch: {ck["epoch"]} | Val loss: {ck["val_loss"]:.6f}')
    for constrained in (False,True):
        mode='constrained' if constrained else 'raw'
        preds=predict(model,rows,codec,merges,specials,encode,device,constrained=constrained)
        print('\n'+mode.upper())
        if a.text is not None:
            print(json.dumps(preds[0],indent=2)); continue
        stats=summarize(rows,preds); n=stats['samples']
        for k in ('valid','skill','exact'):
            print(f'{k}: {stats[k]}/{n} ({stats[k]/n:.2%})')
        for k in ('unavailable_arm_predictions','non_no_action_on_no_action'): print(k,stats[k])
        print('Per-skill exact:',stats['per_skill'])
        macro=sum(c/k for c,k in stats['per_skill'].values())/len(stats['per_skill'])
        print(f'Macro exact: {macro:.2%}')
        active=[i for i,r in enumerate(rows) if r['target']['skill']!='no_action']
        print('Non-no_action exact:',sum(preds[i]==rows[i]['target'] for i in active),'/',len(active))
        from collections import Counter
        print('Predicted skill distribution:',dict(Counter(p['skill'] if p is not None else 'INVALID' for p in preds)))
        unavailable=[i for i,r in enumerate(rows) if r['target']=={'skill':'no_action','args':{'reason':'unavailable'}}]
        print('Unavailable arm rejection:',sum(preds[i]==rows[i]['target'] for i in unavailable),'/',len(unavailable))
        out=a.checkpoint.parent/f'eval_{a.split}_{mode}.jsonl'
        out.write_text(''.join(json.dumps({**r,'prediction':pred,'exact_ok':pred==r['target']})+'\n' for r,pred in zip(rows,preds)),encoding='utf-8'); print('Results:',out)
if __name__=='__main__': main()
