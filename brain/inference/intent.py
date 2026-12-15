"""Opt-in nimo.intent.v1 research inference; no production planner or motor connection."""
from pathlib import Path
import torch
from data.action_codec_v3 import ActionCodec
from data.intent_vnext import CONTRACT,SCHEMA,ADAPTER_CONTRACT,AdapterCodec,TAGGED_CONTRACT
from evaluation.action_metrics_v3 import predict
from model.config import ModelConfig
from model.nimo import NIMO
from tokenizer.bpe import load,encode
from training.train_nimo_v43 import ROOT,digest


class IntentPlanner:
    def __init__(self,checkpoint,device='cpu',*,router_checkpoint=None):
        ck=torch.load(Path(checkpoint),map_location='cpu',weights_only=True)
        kinds={CONTRACT:'model.nimo:NIMO',ADAPTER_CONTRACT:'model.intent_adapter:IntentNIMO',TAGGED_CONTRACT:'model.nimo:NIMO'}
        if ck.get('contract') not in kinds or ck.get('model_class')!=kinds[ck['contract']]:raise ValueError('Expected isolated intent-v1 checkpoint')
        self.contract=ck['contract']
        if ck['tokenizer_file']!='nimo_v3b_byte.json':raise ValueError('Unsupported intent tokenizer')
        tok=ROOT/'tokenizer'/ck['tokenizer_file']
        if digest(tok)!=ck['tokenizer_sha256']:raise ValueError('Tokenizer hash mismatch')
        self.merges,vocab,self.specials=load(tok)
        self.codec=AdapterCodec(len(vocab)+len(self.specials),self.specials['<EOS>']) if self.contract==ADAPTER_CONTRACT else ActionCodec(len(vocab)+len(self.specials),self.specials['<EOS>'],schema=SCHEMA)
        if self.codec.manifest!=ck['action_tokens'] or self.codec.vocab_size!=ck['config']['vocab_size']:raise ValueError('Intent contract mismatch')
        config=ModelConfig(**ck['config'])
        if config!=ModelConfig(vocab_size=self.codec.vocab_size):raise ValueError('Unsupported intent architecture')
        self.device=torch.device(device)
        if self.contract==ADAPTER_CONTRACT:
            from model.intent_adapter import IntentNIMO
            self.model=IntentNIMO(config)
        else:self.model=NIMO(config)
        self.model.load_state_dict(ck['model'],strict=True)
        if sum(p.numel() for p in self.model.parameters())+77736>=5_000_000:raise ValueError('Brain budget exceeded')
        self.model=self.model.to(self.device).eval()
        self.router=None;self.policy=None;self.last_route='scene_raw';self.last_input=None
        if self.contract==TAGGED_CONTRACT and router_checkpoint is None:raise ValueError('Tagged SLM requires its frozen Decision checkpoint')
        if router_checkpoint is not None:
            from decision.intent_router import load_router
            self.router,router_ck=load_router(router_checkpoint,self.device)
            self.policy=router_ck.get('policy')
            if self.contract==TAGGED_CONTRACT:
                if digest(Path(router_checkpoint))!=ck['manifest']['decision_sha256']:raise ValueError('Tagged Decision hash mismatch')
            else:
                if not self.policy or self.policy.get('decoder_sha256')!=digest(Path(checkpoint)):raise ValueError('Missing or mismatched routing selection policy')
                if (self.policy.get('kind')=='full_intent')!=(self.contract==CONTRACT):raise ValueError('Routing policy architecture mismatch')
            if sum(p.numel() for p in self.model.parameters())+sum(p.numel() for p in self.router.parameters())>=5_000_000:raise ValueError('Combined brain budget exceeded')

    def predict(self,text,arm_available=False):
        if not isinstance(text,str) or not text.strip() or type(arm_available) is not bool:raise ValueError('Expected nonempty text and boolean arm state')
        rows=[{'text':text,'state':{'arm_available':arm_available}}]
        if self.router is not None:return self._routed(rows)
        return predict(self.model,rows,self.codec,self.merges,self.specials,encode,self.device,batch_size=1)[0]

    def _routed(self,rows):
        from decision.intent_router import probabilities,routing_priors,SKILLS
        from decision.evaluate_nimo_v5 import guided_predict
        from inference.command_input import compact_command
        from inference.intent_routing import choose,reject
        p=probabilities(self.router,rows,self.device)
        if self.contract==TAGGED_CONTRACT:
            from inference.tagged_input import prepare
            from inference.intent_routing import compose_full
            self.last_input=prepare(rows[0]['text'],SKILLS[int(p[0].argmax())])
            tagged_rows=[{**rows[0],**self.last_input}]
            actions=predict(self.model,tagged_rows,self.codec,self.merges,self.specials,encode,self.device,batch_size=1)
            result,trace=compose_full(rows,actions)[0];self.last_route='decision_tagged/'+trace
            return result
        prior,category,scene_prior=routing_priors(p,rows)
        if self.contract==CONTRACT:
            from decision.intent_router import full_intent_prior
            from inference.intent_routing import compose_full
            actions=predict(self.model,rows,self.codec,self.merges,self.specials,encode,self.device,batch_size=1,
                            skill_log_prior=self.policy['alpha']*full_intent_prior(p,rows))
            result,self.last_route=compose_full(rows,actions)[0]
            return result
        prep=compact_command(rows[0]['text']);old_rows=[{**rows[0],'text':prep['text'] or rows[0]['text']}]
        old=guided_predict(self.model.base,old_rows,ActionCodec(259,self.specials['<EOS>']),self.merges,self.specials,self.device,
                           prior,category,alpha=self.policy['legacy_alpha'],batch_size=1)[0]
        kind=SKILLS[int(p.argmax(-1)[0])]
        new_probability=float(p[0,SKILLS.index('approach_object')]+p[0,SKILLS.index('query_visible')])
        scene=reject()
        if kind in ('approach_object','query_visible') and new_probability>self.policy['new_intent_threshold']:
            scene=predict(self.model,rows,self.codec,self.merges,self.specials,encode,self.device,batch_size=1,
                          skill_log_prior=self.policy['scene_alpha']*scene_prior)[0]
        result,self.last_route=choose(prep,old,scene,kind,new_probability,self.policy['new_intent_threshold'],rows[0]['state']['arm_available'])
        return result

    def predict_legacy(self,text,arm_available=False):
        if self.contract!=ADAPTER_CONTRACT:raise ValueError('This checkpoint has no preserved legacy branch')
        if not isinstance(text,str) or not text.strip() or type(arm_available) is not bool:raise ValueError('Expected nonempty text and boolean arm state')
        codec=ActionCodec(259,self.specials['<EOS>'])
        rows=[{'text':text,'state':{'arm_available':arm_available}}]
        return predict(self.model.base,rows,codec,self.merges,self.specials,encode,self.device,batch_size=1)[0]
