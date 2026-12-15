"""Freeze predicted Decision tags, then compress inputs for the tagged SLM contract."""
import argparse
from collections import Counter
import json
import random
from pathlib import Path
import torch
from data.action_codec_v3 import ActionCodec,make_record
from data.intent_vnext import CONTRACT,SCHEMA,TAGGED_CONTRACT
from decision.intent_router import load_router,probabilities,SKILLS
from inference.tagged_input import prepare
from tokenizer.bpe import load,encode
from training.train_nimo_v43 import ROOT,read_rows,digest


def alternative_training_texts(rows):
    texts=list(dict.fromkeys(r['text'] for r in rows))
    return random.Random(431).sample(texts,len(texts)//5)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','decision','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--training-alternative-decision',type=Path,help='Use real predictions from this older Decision for 20% of unique training texts only')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');a=p.parse_args()
    if a.out.exists():p.error('Preserve prepared data; choose a new output directory')
    torch.set_num_threads(2)
    if a.device=='cuda':torch.cuda.set_per_process_memory_fraction(.10)
    meta=json.loads((a.data/'metadata.json').read_text())
    if meta['contract']!=CONTRACT or meta.get('input_contract'):p.error('Expected untagged intent dataset')
    model,_=load_router(a.decision,a.device)
    names=('train','val','test')+(('regression',) if 'regression' in meta['splits'] else ())
    splits={name:read_rows(a.data/(name+'.jsonl')) for name in names}
    for name in splits:
        if digest(a.data/(name+'.jsonl'))!=meta['splits'][name]['sha256']:raise ValueError('Dataset hash mismatch')
    texts=list(dict.fromkeys(r['text'] for rows in splits.values() for r in rows))
    raw=[{'text':t,'state':{'arm_available':False}} for t in texts]
    p_tags=probabilities(model,raw,a.device,batch_size=128)
    tags={text:SKILLS[i] for text,i in zip(texts,p_tags.argmax(-1).tolist())}
    del model,p_tags,raw
    alternate={};alternate_sha=None
    if a.training_alternative_decision:
        alternate_sha=digest(a.training_alternative_decision)
        selected=alternative_training_texts(splits['train'])
        previous,_=load_router(a.training_alternative_decision,a.device)
        p_old=probabilities(previous,[{'text':t,'state':{'arm_available':False}} for t in selected],a.device,batch_size=128)
        alternate={text:SKILLS[i] for text,i in zip(selected,p_old.argmax(-1).tolist())}
        del previous,p_old
    print(json.dumps({'stage':'tags_frozen','unique_texts':len(tags),'decision_sha256':digest(a.decision)}),flush=True)
    merges,vocab,specials=load(ROOT/'tokenizer'/meta['tokenizer_file'])
    codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'],schema=SCHEMA)
    a.out.mkdir(parents=True)
    output={**meta,'input_contract':TAGGED_CONTRACT,'decision_sha256':digest(a.decision),'decision_checkpoint':str(a.decision.resolve()),
            'base_metadata_sha256':digest(a.data/'metadata.json'),'source_sha256':digest(Path(__file__)),
            'parser_sha256':digest(ROOT/'inference/tagged_input.py'),'tag_origin':'Predicted from original full text by frozen Decision models, never gold targets',
            'training_alternative_decision_sha256':alternate_sha,'training_alternative_unique_texts':len(alternate),
            'training_tag_disagreements':sum(tag!=tags[text] for text,tag in alternate.items()),
            'test_scope':meta['test_scope'],'splits':{}}
    for name,rows in splits.items():
        prepared=[{**r,**prepare(r['text'],alternate.get(r['text'],tags[r['text']]) if name=='train' else tags[r['text']]),
                   'decision_tag_source':'alternative' if name=='train' and r['text'] in alternate else 'current'} for r in rows]
        records=[make_record(r,codec,merges,specials,encode) for r in prepared]
        f=a.out/(name+'.jsonl');f.write_text(''.join(json.dumps(r)+'\n' for r in prepared))
        if name in ('train','val'):torch.save(records,a.out/(name+'.pt'))
        output['splits'][name]={'samples':len(rows),'sha256':digest(f),'max_length':max(len(r['input_ids']) for r in records),
                               'parser_status':dict(Counter(r['parser_status'] for r in prepared)),
                               'mean_original_chars':sum(len(r['text']) for r in rows)/len(rows),
                               'mean_compact_chars':sum(len(r['text']) for r in prepared)/len(rows)}
        print(json.dumps({'stage':'prepared','split':name,**output['splits'][name]}),flush=True)
    if a.training_alternative_decision and digest(a.training_alternative_decision)!=alternate_sha:raise ValueError('Alternative Decision changed during preparation')
    if digest(a.decision)!=output['decision_sha256']:raise ValueError('Decision changed during data preparation')
    (a.out/'metadata.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':main()
