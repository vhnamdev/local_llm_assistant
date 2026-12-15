"""Compact, typed action vocabulary. No hardware interface."""
from data.generators.generate_nimo_v2 import SCHEMA, ARM_SKILLS
from data.instruction_dataset import format_sample, IGNORE_INDEX

class ActionCodec:
    def __init__(self, base_size, eos, *, schema=None):
        self.schema=SCHEMA if schema is None else schema
        self.max_tokens=2+max(map(len,self.schema.values()))
        self.eos = eos
        self.ids = {}
        def add(key):
            if key not in self.ids:
                self.ids[key] = base_size + len(self.ids)
        for skill, args in self.schema.items():
            add(('skill', skill))
            for name, values in args.items():
                for value in values:
                    add((name, value))
        self.reverse = {v:k for k,v in self.ids.items()}
        self.vocab_size = base_size + len(self.ids)
        self.manifest = [{'id':v,'field':k[0],'value':k[1]} for k,v in self.ids.items()]
    def encode_action(self, target):
        skill, args = target['skill'], target['args']
        schema = self.schema[skill]
        if set(args) != set(schema) or any(type(args[k]) is not type(v[0]) or args[k] not in v for k,v in schema.items()):
            raise ValueError('Invalid action')
        return [self.ids['skill',skill]] + [self.ids[k,args[k]] for k in schema] + [self.eos]
    def allowed(self, prefix):
        # Grammar ONLY: no arm-state filter, so safety accuracy remains measurable.
        if not prefix:
            return [self.ids['skill',s] for s in self.schema]
        field, skill = self.reverse[prefix[0]]
        if field != 'skill': raise ValueError('Expected skill')
        names = list(self.schema[skill])
        if len(prefix)-1 == len(names): return [self.eos]
        name = names[len(prefix)-1]
        return [self.ids[name,v] for v in self.schema[skill][name]]
    def decode_action(self, ids):
        prefix = []
        for token in ids:
            if token not in self.allowed(prefix): return None
            if token == self.eos:
                if len(prefix)+1 != len(ids): return None
                skill = self.reverse[prefix[0]][1]
                return {'skill':skill,'args':{self.reverse[t][0]:self.reverse[t][1] for t in prefix[1:]}}
            prefix.append(token)
        return None

def make_prefix(sample, merges, specials, encode):
    if 'input_contract' in sample:
        from inference.tagged_input import format_prompt
        prompt=format_prompt(sample)
    else:prompt, _ = format_sample({**sample,'target':{}})
    return [specials['<BOS>']] + encode(prompt, merges)

def make_record(sample, codec, merges, specials, encode):
    prefix = make_prefix(sample, merges, specials, encode)
    answer = codec.encode_action(sample['target'])
    x = (prefix+answer)[:-1]
    y = [IGNORE_INDEX]*(len(prefix)-1)+answer
    if len(x)>256: raise ValueError('Context too long')
    assert len(x)==len(y) and codec.decode_action(answer)==sample['target']
    return {'input_ids':x,'labels':y}
