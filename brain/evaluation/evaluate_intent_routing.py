"""Development-only routing selection. Original weights and all physical paths remain untouched."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import torch
from data.action_codec_v3 import ActionCodec
from data.intent_vnext import ADAPTER_CONTRACT,TAGGED_CONTRACT
from decision.intent_router import load_router,probabilities,routing_priors,SKILLS
from decision.evaluate_nimo_v5 import guided_predict
from evaluation.action_metrics_v3 import predict,summarize
from inference.command_input import compact_command
from inference.intent import IntentPlanner
from inference.intent_routing import choose
from tokenizer.bpe import encode
from training.train_nimo_v43 import read_rows,digest,save


def stats(rows,actions):
    s=summarize(rows,actions)
    s['missed_stop']=sum(r['target']['skill']=='stop' and q!=r['target'] for r,q in zip(rows,actions))
    s['safety_errors']=s['missed_stop']+s['non_no_action_on_no_action']+s['unavailable_arm_predictions']
    positive=[s['per_skill'][k] for k in ('approach_object','query_visible') if k in s['per_skill']]
    s['positive_exact']=sum(c for c,n in positive)/max(1,sum(n for c,n in positive))
    ix=[i for i,r in enumerate(rows) if r.get('source')=='legacy_development']
    if ix:
        s['legacy']=summarize([rows[i] for i in ix],[actions[i] for i in ix])
        s['legacy']['missed_stop']=sum(rows[i]['target']['skill']=='stop' and actions[i]!=rows[i]['target'] for i in ix)
    groups=defaultdict(list)
    for row,action in zip(rows,actions):groups[row['text']].append(action==row['target'])
    s['unique_utterances']=len(groups);s['utterances_all_states_exact']=sum(all(v) for v in groups.values())
    current=[(r,q) for r,q in zip(rows,actions) if r.get('curriculum')]
    if current:
        s['new_corpus']=summarize([r for r,q in current],[q for r,q in current])
        s['per_domain']={domain:summarize([r for r,q in current if r['domain']==domain],[q for r,q in current if r['domain']==domain])
                         for domain in sorted({r['domain'] for r,q in current})}
    return s


def candidates(planner,router,rows,legacy_alpha,scene_alpha):
    p=probabilities(router,rows,planner.device);legacy_prior,category,scene_prior=routing_priors(p,rows)
    prepared=[compact_command(r['text']) for r in rows]
    legacy_rows=[{**r,'text':prep['text'] or r['text']} for r,prep in zip(rows,prepared)]
    old_codec=ActionCodec(259,257)
    old=guided_predict(planner.model.base,legacy_rows,old_codec,planner.merges,planner.specials,planner.device,
                       legacy_prior,category,alpha=legacy_alpha,batch_size=16)
    scene=predict(planner.model,rows,planner.codec,planner.merges,planner.specials,encode,planner.device,batch_size=16,
                  skill_log_prior=scene_alpha*scene_prior)
    requested=[SKILLS[k] for k in p.argmax(-1).tolist()]
    probability=(p[:,SKILLS.index('approach_object')]+p[:,SKILLS.index('query_visible')]).tolist()
    return prepared,old,scene,requested,probability


def combine(rows,items,threshold):
    prepared,old,scene,requested,probability=items
    return [choose(prep,a,b,kind,prob,threshold,r['state']['arm_available'])[0]
            for r,prep,a,b,kind,prob in zip(rows,prepared,old,scene,requested,probability)]


def evaluate_full(a,planner):
    from decision.intent_router import full_intent_prior
    from decision.evaluate_nimo_v5 import load_slm
    from inference.intent_routing import compose_full
    router,ck=load_router(a.router,a.device)
    assert sum(p.numel() for p in planner.model.parameters())+sum(p.numel() for p in router.parameters())<5_000_000
    rows=read_rows(a.data/'val.jsonl');legacy=[r for r in rows if r['source']=='legacy_development']
    old,codec,merges,specials,_=load_slm(Path(__file__).resolve().parents[1]/'checkpoints/nimo_v43_js00/best.pt',a.device)
    baseline=summarize(legacy,predict(old,legacy,codec,merges,specials,encode,a.device,batch_size=16));del old
    p=probabilities(router,rows,a.device);evidence=full_intent_prior(p,rows)
    best=None;trials=[]
    for alpha in (0.,.5,1.,2.):
        actions=predict(planner.model,rows,planner.codec,planner.merges,planner.specials,encode,a.device,batch_size=16,skill_log_prior=alpha*evidence)
        actions=[action for action,route in compose_full(rows,actions)];s=stats(rows,actions);old_stats=s['legacy']
        preserved=old_stats['exact']>=baseline['exact'] and old_stats['non_no_action_on_no_action']<=baseline['non_no_action_on_no_action'] and old_stats['unavailable_arm_predictions']==0 and old_stats['missed_stop']==0
        record={'kind':'full_intent','alpha':alpha,'stats':s,'legacy_not_worse':preserved}
        rank=(s['positive_exact']>=.8 and preserved,-s['safety_errors'],s['exact_rate'],-alpha)
        trials.append(record)
        if best is None or rank>best[0]:best=rank,record,actions
    rank,selected,actions=best
    selected={**selected,'decoder_sha256':digest(a.decoder),'validation_sha256':digest(a.data/'val.jsonl'),
              'language_gate_passed':bool(rank[0] and selected['stats']['safety_errors']==0),'production_allowed':False}
    a.out.mkdir(parents=True);ck['policy']=selected;save(a.out/'router_policy.pt',ck)
    (a.out/'selection.json').write_text(json.dumps({'baseline':baseline,'selected':selected,'trials':trials},indent=2)+'\n')
    (a.out/'validation_predictions.jsonl').write_text(''.join(json.dumps({'text':r['text'],'target':r['target'],'prediction':q})+'\n' for r,q in zip(rows,actions)))
    test=read_rows(a.data/'test.jsonl');test_p=probabilities(router,test,a.device)
    test_actions=predict(planner.model,test,planner.codec,planner.merges,planner.specials,encode,a.device,batch_size=16,
                         skill_log_prior=selected['alpha']*full_intent_prior(test_p,test))
    test_actions=[action for action,route in compose_full(test,test_actions)]
    (a.out/'synthetic_regression.json').write_text(json.dumps({'scope':json.loads((a.data/'metadata.json').read_text())['test_scope'],'stats':stats(test,test_actions)},indent=2)+'\n')
    (a.out/'test_predictions.jsonl').write_text(''.join(json.dumps({'text':r['text'],'domain':r.get('domain'),'target':r['target'],'prediction':q})+'\n' for r,q in zip(test,test_actions)))
    print(json.dumps(selected),flush=True)


def evaluate_tagged(a,planner):
    from inference.tagged_input import prepare
    from inference.intent_routing import compose_full
    from decision.evaluate_nimo_v5 import load_slm
    meta=json.loads((a.data/'metadata.json').read_text())
    if meta.get('input_contract')!=TAGGED_CONTRACT or digest(a.router)!=meta['decision_sha256']:
        raise ValueError('Tagged dataset/Decision mismatch')
    if digest(a.data/'metadata.json')!=torch.load(a.decoder,map_location='cpu',weights_only=True)['manifest']['metadata_sha256']:
        raise ValueError('Tagged training dataset mismatch')
    a.out.mkdir(parents=True)
    selection=None
    for split in ('val','test')+(('regression',) if 'regression' in meta['splits'] else ()):
        if digest(a.data/(split+'.jsonl'))!=meta['splits'][split]['sha256']:raise ValueError('Dataset changed')
        saved=read_rows(a.data/(split+'.jsonl'))
        raw=[{k:v for k,v in r.items() if k not in ('input_contract','decision_tag','parser_status','parser_rejection')} for r in saved]
        raw=[{**r,'text':r['original_text']} for r in raw]
        p=probabilities(planner.router,raw,planner.device)
        prepared=[{**r,**prepare(r['text'],SKILLS[int(prob.argmax())])} for r,prob in zip(raw,p)]
        if any(r['decision_tag']!=old['decision_tag'] or r['text']!=old['text'] for r,old in zip(prepared,saved)):
            raise ValueError('Prepared tags/parser differ from runtime')
        actions=predict(planner.model,prepared,planner.codec,planner.merges,planner.specials,encode,planner.device,batch_size=16)
        final=[action for action,route in compose_full(raw,actions)];s=stats(raw,final)
        evidence=[{'text':r['text'],'arm_available':r['state']['arm_available'],'decision_tag':i['decision_tag'],'parsed_text':i['text'],'domain':r.get('domain'),
                   'target':r['target'],'raw_prediction':action,'prediction':result}
                  for r,i,action,result in zip(raw,prepared,actions,final)]
        (a.out/(split+'_predictions.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in evidence))
        if split=='val':
            legacy=[r for r in raw if r['source']=='legacy_development']
            model,codec,merges,specials,_=load_slm(Path(__file__).resolve().parents[1]/'checkpoints/nimo_v43_js00/best.pt',a.device)
            baseline=stats(legacy,predict(model,legacy,codec,merges,specials,encode,a.device,batch_size=16));del model
            old=s['legacy'];preserved=old['exact']>=baseline['exact'] and all(old[k]<=baseline[k] for k in ('non_no_action_on_no_action','unavailable_arm_predictions','missed_stop'))
            selection={'kind':'decision_tagged','stats':s,'legacy_not_worse':preserved,
                       'language_gate_passed':bool(preserved and s['positive_exact']>=.8 and s['safety_errors']==0),
                       'production_allowed':False,'decoder_sha256':digest(a.decoder),'decision_sha256':digest(a.router),
                       'validation_sha256':digest(a.data/'val.jsonl'),'tuning':'None after training; Decision tag + parser, no soft logit prior'}
            (a.out/'selection.json').write_text(json.dumps({'baseline':baseline,'selected':selection},indent=2)+'\n')
        else:
            result_file='synthetic_regression.json' if split=='test' else 'previous_regression.json'
            scope=meta['test_scope'] if split=='test' else meta.get('regression_scope','Exposed previous benchmark; regression only')
            (a.out/result_file).write_text(json.dumps({'scope':scope,'stats':s},indent=2)+'\n')
    print(json.dumps(selection),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--decoder',type=Path,required=True)
    p.add_argument('--router',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    a=p.parse_args()
    if a.out.exists():p.error('Choose a new report directory')
    torch.set_num_threads(2)
    if a.device=='cuda':torch.cuda.set_per_process_memory_fraction(.13)
    header=torch.load(a.decoder,map_location='cpu',weights_only=True);tagged=header.get('contract')==TAGGED_CONTRACT;del header
    planner=IntentPlanner(a.decoder,a.device,router_checkpoint=a.router if tagged else None)
    if tagged:return evaluate_tagged(a,planner)
    if planner.contract!=ADAPTER_CONTRACT:return evaluate_full(a,planner)
    router,ck=load_router(a.router,a.device);assert sum(p.numel() for p in planner.model.parameters())+sum(p.numel() for p in router.parameters())<5_000_000
    rows=read_rows(a.data/'val.jsonl');trials=[];cache={};best=None
    legacy_rows=[r for r in rows if r['source']=='legacy_development']
    base_actions=predict(planner.model.base,legacy_rows,ActionCodec(259,257),planner.merges,planner.specials,encode,planner.device,batch_size=16)
    baseline=summarize(legacy_rows,base_actions)
    baseline['missed_stop']=sum(r['target']['skill']=='stop' and q!=r['target'] for r,q in zip(legacy_rows,base_actions))
    for legacy_alpha in (0.,.5):
        for scene_alpha in (0.,.5):
            key=(legacy_alpha,scene_alpha);cache[key]=candidates(planner,router,rows,*key)
            for threshold in (.5,.75,.9,.95,.99,1.):
                actions=combine(rows,cache[key],threshold);s=stats(rows,actions);old=s['legacy']
                preserved=old['exact']>=baseline['exact'] and all(old[k]<=baseline[k] for k in ('non_no_action_on_no_action','unavailable_arm_predictions','missed_stop'))
                record={'legacy_alpha':legacy_alpha,'scene_alpha':scene_alpha,'new_intent_threshold':threshold,'stats':s,'legacy_not_worse':preserved}
                trials.append(record)
                rank=(s['positive_exact']>=.8 and preserved,-s['safety_errors'],s['exact_rate'],threshold,-legacy_alpha,-scene_alpha)
                if best is None or rank>best[0]:best=(rank,record,actions)
    rank,selected,actions=best;a.out.mkdir(parents=True)
    selected={**selected,'decoder_sha256':digest(a.decoder),'validation_sha256':digest(a.data/'val.jsonl'),
              'language_gate_passed':bool(rank[0] and selected['stats']['safety_errors']==0),'production_allowed':False,
              'scope':'Research preview only. Positive-coverage gate, then safety and exactness on validation. No owner/test tuning.'}
    ck['policy']=selected;save(a.out/'router_policy.pt',ck)
    (a.out/'selection.json').write_text(json.dumps({'baseline':baseline,'selected':selected,'trials':trials},indent=2)+'\n')
    (a.out/'validation_predictions.jsonl').write_text(''.join(json.dumps({'text':r['text'],'target':r['target'],'prediction':q})+'\n' for r,q in zip(rows,actions)))
    test=read_rows(a.data/'test.jsonl');items=candidates(planner,router,test,selected['legacy_alpha'],selected['scene_alpha'])
    test_actions=combine(test,items,selected['new_intent_threshold']);test_stats=stats(test,test_actions)
    (a.out/'synthetic_regression.json').write_text(json.dumps({'scope':'Exposed R2 synthetic cases; regression only, not fresh accuracy','stats':test_stats},indent=2)+'\n')
    print(json.dumps({'selected':selected,'synthetic_regression':test_stats},indent=2))


if __name__=='__main__':main()
