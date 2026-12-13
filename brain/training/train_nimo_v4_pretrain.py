"""Train NIMO from random weights on language, without action-token targets."""
import argparse
import csv
import importlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from model.config import ModelConfig
from data.prepare_nimo_v4_language import digest

ROOT = Path(__file__).resolve().parents[1]


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def lm_loss(model, block, base_size):
    x, y = block[:, :-1].long(), block[:, 1:].long()
    logits = model(x)[..., :base_size]
    return F.cross_entropy(logits.float().reshape(-1,base_size),y.reshape(-1))


@torch.inference_mode()
def evaluate(model, data, device, batch_size, base_size):
    model.eval()
    total = 0.
    for b in data.split(batch_size):
        loss = lm_loss(model,b.to(device),base_size)
        total += loss.item()*len(b)
    return total/len(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data/nimo_v4_language')
    p.add_argument('--reference',type=Path,default=ROOT/'checkpoints/nimo_v3e_100epochs/best.pt',help='Read architecture and vocabulary only, NEVER load its weights')
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=8)
    p.add_argument('--steps-per-epoch',type=int,default=512)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--robot-fraction',type=float,default=.25)
    p.add_argument('--seed',type=int,default=42)
    a = p.parse_args()
    if a.run_dir.exists(): p.error('Run directory exists; use a new one')
    if min(a.epochs,a.patience,a.steps_per_epoch,a.batch_size)<1 or not 0<a.robot_fraction<1 or not math.isfinite(a.lr) or a.lr<=0:
        p.error('Invalid settings')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    torch.manual_seed(a.seed); random.seed(a.seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(a.seed)
    bf16=device.type=='cuda' and torch.cuda.is_bf16_supported()
    meta=json.loads((a.data_dir/'metadata.json').read_text())
    ref=torch.load(a.reference,map_location='cpu',weights_only=True)
    for name in ('tokenizer_sha256','action_tokens','tokenizer_file'):
        if ref[name]!=meta[name]: raise ValueError(f'Reference mismatch: {name}')
    if digest(ROOT/'tokenizer'/meta['tokenizer_file'])!=meta['tokenizer_sha256']:
        raise ValueError('Tokenizer hash mismatch')
    config=ModelConfig(**ref['config'])
    if config.vocab_size!=meta['vocab_size'] or config.context_length!=meta['context_length']:
        raise ValueError('Reference config mismatch')
    module,cls=ref['model_class'].split(':',1)
    model_class=ref['model_class']
    del ref
    model=getattr(importlib.import_module(module),cls)(config).to(device)
    # Do not call load_state_dict: random weights are intentional.
    base=meta['base_size']; block_size=meta['block_size']
    def get(name):
        path=a.data_dir/f'{name}.pt'
        if digest(path)!=meta['tensor_sha256'][name]: raise ValueError(f'Corpus hash mismatch: {name}')
        t=torch.load(path,map_location='cpu',weights_only=True)
        if t.ndim!=2 or t.size(1)!=block_size+1 or len(t)==0 or t.min().item()<0 or t.max().item()>=base:
            raise ValueError(f'Invalid corpus tensor: {name}')
        return t
    dd,robot,val=(get(n) for n in ('dialogue_train','robot_train','dialogue_val'))
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.01)
    max_steps=a.epochs*a.steps_per_epoch
    warmup=min(256,max(1,max_steps//20))
    def lr_scale(s):
        if s<warmup: return (s+1)/warmup
        progress=min(1.,(s-warmup)/max(1,max_steps-warmup))
        return .1+.9*(1+math.cos(math.pi*progress))/2
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
    rng=torch.Generator().manual_seed(a.seed+1)
    a.run_dir.mkdir(parents=True,exist_ok=False)
    (a.run_dir/'run_config.json').write_text(json.dumps({**vars(a),'data_dir':str(a.data_dir),'reference':str(a.reference),'run_dir':str(a.run_dir),
        'reference_sha256':digest(a.reference),'corpus_metadata_sha256':digest(a.data_dir/'metadata.json'),'initialization':'random','model_config':asdict(config)},indent=2))
    def checkpoint(epoch,loss):
        return {'model':model.state_dict(),'config':asdict(config),'model_class':model_class,
                'tokenizer_file':meta['tokenizer_file'],'tokenizer_sha256':meta['tokenizer_sha256'],'action_tokens':meta['action_tokens'],
                'epoch':epoch,'val_lm_loss':loss,'stage':'v4_language_pretraining','initialization':'random',
                'corpus_metadata_sha256':digest(a.data_dir/'metadata.json')}
    initial=evaluate(model,val,device,a.batch_size,base)
    best=initial; best_epoch=0; bad=0
    save(a.run_dir/'best.pt',checkpoint(0,initial))
    # Same random initialization for the scratch instruction-control run.
    save(a.run_dir/'random_init.pt',checkpoint(0,initial))
    with (a.run_dir/'metrics.csv').open('w',newline='') as f:
        csv.writer(f).writerow(['epoch','train_lm_loss','val_lm_loss','val_ppl','lr','seconds'])
        csv.writer(f).writerow([0,'',initial,math.exp(min(700,initial)),optimizer.param_groups[0]['lr'],0])
    print(f'Device: {device} | BF16: {bf16} | Parameters: {sum(p.numel() for p in model.parameters()):,}')
    print(f'Random initialization | base vocab {base} | block {block_size} | initial val LM loss {initial:.6f}')
    print('Action tokens are not supervised in this stage. No V3 weights loaded.',flush=True)
    for epoch in range(1,a.epochs+1):
        start=time.perf_counter(); model.train(); total=0.
        for step in range(1,a.steps_per_epoch+1):
            nrobot=int(torch.rand(a.batch_size,generator=rng).lt(a.robot_fraction).sum().item())
            ndialogue=a.batch_size-nrobot
            b=torch.cat([dd[torch.randint(len(dd),(ndialogue,),generator=rng)],robot[torch.randint(len(robot),(nrobot,),generator=rng)]],dim=0).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):
                loss=lm_loss(model,b,base)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step(); scheduler.step(); total+=loss.item()
            if step==1 or step%20==0 or step==a.steps_per_epoch:
                print(f'Epoch {epoch}/{a.epochs} | Step {step}/{a.steps_per_epoch} | LM loss {loss.item():.4f} | LR {optimizer.param_groups[0]["lr"]:.3e}',flush=True)
        v=evaluate(model,val,device,a.batch_size,base)
        if not math.isfinite(v): raise RuntimeError('Nonfinite val loss')
        if v<best-1e-5:
            best=v; best_epoch=epoch; bad=0
            save(a.run_dir/'best.pt',checkpoint(epoch,v))
        else: bad+=1
        save(a.run_dir/'last.pt',checkpoint(epoch,v))
        ppl=math.exp(min(700,v))
        with (a.run_dir/'metrics.csv').open('a',newline='') as f:
            csv.writer(f).writerow([epoch,total/a.steps_per_epoch,v,ppl,optimizer.param_groups[0]['lr'],time.perf_counter()-start])
        print(f'Epoch {epoch} | Train LM loss {total/a.steps_per_epoch:.6f} | Val LM loss {v:.6f} | PPL {ppl:.3f} | Best epoch {best_epoch} | Patience {bad}/{a.patience}',flush=True)
        if bad>=a.patience:
            print('Early stopping'); break
    print(f'Best epoch {best_epoch} | Val LM loss {best:.6f} | {a.run_dir / "best.pt"}')


if __name__=='__main__':
    main()
