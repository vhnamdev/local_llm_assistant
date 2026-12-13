"""V3a: controlled compact-action experiment on identical V2 samples."""
import argparse, hashlib, json
from pathlib import Path
import torch
from tokenizer.bpe import load, encode, decode
from data.action_codec_v3 import ActionCodec, make_record, make_prefix
from data.generators.generate_nimo_v2 import validate
from data.instruction_dataset import IGNORE_INDEX
ROOT=Path(__file__).resolve().parents[1]

def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset', choices=('nimo_v2',), default='nimo_v2'); a=p.parse_args()
    source=ROOT/'data'/a.dataset
    out=ROOT/'data'/'nimo_v3'/a.dataset; out.mkdir(parents=True,exist_ok=True)
    tok=ROOT/'tokenizer/nimo_v2_1024.json'
    merges,vocab,specials=load(tok)
    codec=ActionCodec(len(vocab)+len(specials),specials['<EOS>'])
    meta={'vocab_size':codec.vocab_size,'context_length':256,'tokenizer_file':tok.name,'tokenizer_sha256':hashlib.sha256(tok.read_bytes()).hexdigest(),'special_tokens':specials,'action_tokens':codec.manifest,'dataset':a.dataset,'splits':{}}
    # No test access: reserve the V2 test split for the final experiment.
    for split in ('train','val'):
        rows=read_rows(source/f'{split}.jsonl'); records=[]
        for row in rows:
            validate(row)
            prefix=make_prefix(row,merges,specials,encode)
            assert all(0<=i<len(vocab)+len(specials) for i in prefix)
            rec=make_record(row,codec,merges,specials,encode)
            assert [i for i in rec['labels'] if i!=IGNORE_INDEX]==codec.encode_action(row['target'])
            assert all(y==x or y==IGNORE_INDEX for y,x in zip(rec['labels'][:-1],rec['input_ids'][1:]))
            records.append(rec)
        torch.save(records,out/f'{split}.pt')
        # Snapshot the exact rows used by evaluation, independent of source edits.
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        meta['splits'][split]={'samples':len(records),'supervised_tokens':sum(sum(i!=IGNORE_INDEX for i in r['labels']) for r in records),'max_sequence_length':max(len(r['input_ids']) for r in records)}
        print(split,meta['splits'][split])
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('Base vocabulary:',len(vocab)+len(specials),'Action tokens:',len(codec.ids),'Total vocabulary:',codec.vocab_size)
    print('Compact dataset alignment + action roundtrip: PASS')
    print('Output:',out)
if __name__=='__main__': main()
