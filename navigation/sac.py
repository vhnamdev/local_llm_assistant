"""USV SAC equations adapted to NIMO observations and explicit terminal flags."""
from collections import deque
from copy import deepcopy
import math

import numpy as np
import torch
from torch.nn import functional as F

from .model import Actor, Critic
from .core import vector, OA_DIM, COORDINATOR_DIM, COORDINATOR_SCHEMA
from .rewards import POLICY, LEGACY, PROFILES
from .control import execution_control

DIMENSIONS = {'pf': (9, 3), 'oa': (OA_DIM, 3), 'coordinator': (COORDINATOR_DIM, 9)}
CONTRACT = 'nimo_mecanum_body_twist_v1'


class SAC:
    def __init__(self, stage, hidden=64, seed=42):
        if stage not in DIMENSIONS or hidden < 1:
            raise ValueError('Invalid stage/hidden dimension')
        self.stage, self.hidden = stage, hidden
        self.reward_profile = POLICY
        self.execution = {'fusion': 'axis', 'control': None}
        self.obs_dim, self.action_dim = DIMENSIONS[stage]
        torch.manual_seed(seed)
        self.actor = Actor(self.obs_dim, self.action_dim, hidden)
        self.q1 = Critic(self.obs_dim, self.action_dim, hidden)
        self.q2 = Critic(self.obs_dim, self.action_dim, hidden)
        self.t1, self.t2 = deepcopy(self.q1), deepcopy(self.q2)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=3e-4)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=3e-4)
        self.log_alpha = torch.tensor(math.log(.2), requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.replay = deque(maxlen=50000)
        self.rng = np.random.default_rng(seed)

    def act(self, observation, evaluate=True):
        state = torch.tensor(vector(observation, self.obs_dim, 'observation'), dtype=torch.float32)[None]
        with torch.no_grad():
            if evaluate:
                mean, _ = self.actor(state)
                action = torch.tanh(mean)
            else:
                action, _, _ = self.actor.sample(state)
        return action[0].numpy().copy()

    def remember(self, observation, action, reward, next_observation, terminated):
        if not math.isfinite(reward) or type(terminated) is not bool:
            raise ValueError('Reward must be finite and termination a boolean')
        action = vector(action, self.action_dim, 'action')
        if (np.abs(action) > 1.000001).any():
            raise ValueError('Replay action outside [-1,1]')
        self.replay.append((vector(observation, self.obs_dim, 'observation'), action, float(reward),
                            vector(next_observation, self.obs_dim, 'next observation'), float(terminated)))

    def update(self, batch_size=64):
        if batch_size < 1:
            raise ValueError('Batch size must be positive')
        if len(self.replay) < batch_size:
            return None
        indices = self.rng.choice(len(self.replay), batch_size, replace=False)
        batch = [self.replay[i] for i in indices]
        states, actions, rewards, next_states, terminals = [torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*batch)]
        with torch.no_grad():
            next_actions, logp, _ = self.actor.sample(next_states)
            target = rewards[:, None] + .99 * (1 - terminals[:, None]) * (
                torch.minimum(self.t1(next_states, next_actions), self.t2(next_states, next_actions))
                - self.log_alpha.exp().detach() * logp)
        q1_loss = F.mse_loss(self.q1(states, actions), target)
        q2_loss = F.mse_loss(self.q2(states, actions), target)
        for opt, loss in ((self.q1_opt, q1_loss), (self.q2_opt, q2_loss)):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        for q in (self.q1, self.q2):
            q.requires_grad_(False)
        new_actions, logp, _ = self.actor.sample(states)
        actor_loss = (self.log_alpha.exp().detach() * logp
                      - torch.minimum(self.q1(states, new_actions), self.q2(states, new_actions))).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        for q in (self.q1, self.q2):
            q.requires_grad_(True)
        alpha_loss = -(self.log_alpha * (logp - self.action_dim).detach()).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            for target_q, q in ((self.t1, self.q1), (self.t2, self.q2)):
                for target_p, p in zip(target_q.parameters(), q.parameters()):
                    target_p.lerp_(p, .005)
        losses = {'critic1': q1_loss.item(), 'critic2': q2_loss.item(),
                  'actor': actor_loss.item(), 'alpha_loss': alpha_loss.item(), 'alpha': self.log_alpha.exp().item()}
        if not all(math.isfinite(v) for v in losses.values()):
            raise FloatingPointError('Nonfinite SAC update')
        return losses

    def save(self, path, *, config, metadata):
        execution_control(self.execution)
        payload = {'contract': CONTRACT, 'stage': self.stage, 'hidden': self.hidden,
                   'execution': self.execution,
                   'reward_profile': self.reward_profile,
                   'config': config, 'metadata': metadata,
                   'actor': self.actor.state_dict(), 'q1': self.q1.state_dict(), 'q2': self.q2.state_dict()}
        if self.stage == 'coordinator':
            payload['observation_schema'] = COORDINATOR_SCHEMA
        with open(path, 'xb') as f:
            torch.save(payload, f)

    @classmethod
    def load(cls, path, stage, config, *, reward_profile=None, execution=None):
        ck = torch.load(path, map_location='cpu', weights_only=True)
        trained_config = dict(ck.get('config', {}))
        trained_config.setdefault('safety_mode', 'predictive')  # explicit historical contract
        if ck.get('contract') != CONTRACT or ck.get('stage') != stage or trained_config != config:
            raise ValueError('Checkpoint stage/action/config contract mismatch; USV weights are incompatible')
        trained_reward = ck.get('reward_profile', LEGACY)
        trained_execution = ck.get('execution', {'fusion': 'axis', 'control': None})
        expected_execution = {'fusion':'axis','control':None} if execution is None else execution
        execution_control(expected_execution)
        if trained_execution != expected_execution:
            raise ValueError('Checkpoint fusion/control contract mismatch; use the recorded execution configuration')
        if stage == 'coordinator' and (ck.get('observation_schema') != COORDINATOR_SCHEMA
                                       or ck['actor']['fc1.weight'].shape[1] != COORDINATOR_DIM):
            raise ValueError('Coordinator observation schema mismatch; retrain for free-sector state v3')
        if stage == 'oa' and ck['actor']['fc1.weight'].shape[1] != OA_DIM:
            raise ValueError('OA observation mismatch; retrain with LiDAR free sectors')
        if trained_reward not in PROFILES or (reward_profile is not None and trained_reward != reward_profile):
            raise ValueError('Checkpoint reward profile mismatch; do not mix legacy and policy-specific training')
        agent = cls(stage, hidden=ck['hidden'])
        agent.reward_profile = trained_reward
        agent.execution = trained_execution
        agent.actor.load_state_dict(ck['actor'], strict=True)
        agent.q1.load_state_dict(ck['q1'], strict=True)
        agent.q2.load_state_dict(ck['q2'], strict=True)
        agent.t1.load_state_dict(ck['q1'])
        agent.t2.load_state_dict(ck['q2'])
        agent.actor.eval().requires_grad_(False)
        return agent
