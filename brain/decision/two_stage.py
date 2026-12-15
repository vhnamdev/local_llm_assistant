"""PC-only intent experiment: learned execute gate, then conditional action head."""
import torch
from torch import nn
from torch.nn import functional as F
from decision.intent_router import SKILLS
from decision.nimo_v5_model import DecisionModel

REJECT=SKILLS.index('no_action')
ACTION_IDS=tuple(i for i in range(len(SKILLS)) if i!=REJECT)


class TwoStageDecision(DecisionModel):
    def __init__(self):
        super().__init__(skill_count=len(SKILLS))
        self.execute=nn.Linear(64,1)
        nn.init.zeros_(self.execute.weight);nn.init.zeros_(self.execute.bias)

    def parts(self,ids,lengths):
        z=self.encode(ids,lengths);intent=self.intent(z)
        action=intent[:,ACTION_IDS]
        # Zero residual starts from the parent's total action versus rejection mass.
        gate=torch.logsumexp(action,-1)-intent[:,REJECT]+self.execute(z).squeeze(-1)
        return gate,action,self.category(z)

    @staticmethod
    def joint_log_probs(gate,action):
        output=action.new_empty((len(gate),len(SKILLS)))
        output[:,ACTION_IDS]=F.log_softmax(action,-1)+F.logsigmoid(gate)[:,None]
        output[:,REJECT]=F.logsigmoid(-gate)
        return output

    def forward(self,ids,lengths):
        gate,action,category=self.parts(ids,lengths)
        output=self.joint_log_probs(gate,action)
        # The binary gate decides first; action confidence cannot bypass rejection.
        output[:,REJECT]=torch.where(gate>0,output.new_full(gate.shape,float('-inf')),output.new_zeros(gate.shape))
        output[:,ACTION_IDS]=output[:,ACTION_IDS].masked_fill((gate<=0)[:,None],float('-inf'))
        return output,category
