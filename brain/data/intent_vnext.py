"""Versioned research intent vocabulary; never dispatch these targets to legacy motor tools."""
from copy import deepcopy
from data.action_codec_v3 import ActionCodec
from data.generators.generate_nimo_v2 import SCHEMA as LEGACY_SCHEMA,OBJECTS as LEGACY_OBJECTS,COLORS as LEGACY_COLORS

CONTRACT='nimo.intent.v1'
TAGGED_CONTRACT='nimo.intent.decision-tagged.v1'
ADAPTER_CONTRACT='nimo.intent.scene-adapter.v1'
OBJECTS=LEGACY_OBJECTS+('any','bottle','book','box','person','chair')
COLORS=LEGACY_COLORS+('any',)
POSITIONS=('any','left','center','right','nearest','farthest')
SCHEMA=deepcopy(LEGACY_SCHEMA)
for fields in SCHEMA.values():
    if 'object' in fields:fields['object']=OBJECTS
    if 'color' in fields:fields['color']=COLORS
for name in ('approach_object','query_visible'):
    SCHEMA[name]={'object':OBJECTS,'color':COLORS,'position':POSITIONS}


class AdapterCodec(ActionCodec):
    """Append new tokens after all326 legacy IDs so the frozen base needs no remapping."""
    def __init__(self,base_size,eos):
        super().__init__(base_size,eos,schema=SCHEMA)
        order=list(self.ids);self.ids=dict(ActionCodec(base_size,eos).ids)
        for key in order:
            if key not in self.ids:self.ids[key]=base_size+len(self.ids)
        self.reverse={v:k for k,v in self.ids.items()}
        self.manifest=[{'id':v,'field':k[0],'value':k[1]} for k,v in self.ids.items()]
        self.schema={name:SCHEMA[name] for name in ('no_action','approach_object','query_visible')}
