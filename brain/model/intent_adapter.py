"""Small intent adapters around a frozen NIMO base; the explicit legacy path stays exact."""
from dataclasses import replace
import torch
from torch import nn
from model.nimo import NIMO


class IntentNIMO(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config
        self.base=NIMO(replace(config,vocab_size=326)).requires_grad_(False).eval()
        self.extra=nn.Embedding(config.vocab_size-326,config.embedding_dim)
        nn.init.normal_(self.extra.weight,std=.02)
        self.adapters=nn.ModuleList([nn.Sequential(nn.Linear(config.embedding_dim,8,bias=False),
                                                 nn.Linear(8,config.embedding_dim,bias=False)) for _ in self.base.blocks])
        for adapter in self.adapters:nn.init.zeros_(adapter[1].weight)

    def train(self,mode=True):
        super().train(mode);self.base.eval();return self

    def forward(self,ids):
        if ids.ndim!=2 or ids.dtype!=torch.long or ids.numel()==0:raise ValueError('Expected nonempty token matrix')
        if int(ids.min())<0 or int(ids.max())>=self.config.vocab_size:raise ValueError('Intent token outside vocabulary')
        safe=ids.clamp(max=325)
        x=self.base.embedding(safe)
        delta=self.extra((ids-326).clamp(min=0))-self.base.embedding.token_embedding(safe)
        x=x+torch.where((ids>=326)[...,None],delta,torch.zeros_like(delta))
        for block,adapter in zip(self.base.blocks,self.adapters):
            x=block(x);x=x+adapter(x)
        x=self.base.final_norm(x)
        return torch.cat((self.base.lm_head(x),torch.nn.functional.linear(x,self.extra.weight)),dim=-1)
