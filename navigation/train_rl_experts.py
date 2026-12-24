"""Train the three-expert RL (PF, OA, Coordinator) behind the MPC safety layer, one stage at a time.

Same scenes, safety layer and reward as navigation/train_rl_driver.py (the single-policy arm), so the two compare:
  1. PF expert: route + velocity only (7 inputs), obstacle-free scenes, trained from scratch.
  2. OA expert: route + 36 obstacle gaps (43 inputs), cluttered scenes, starts from the MPC-distilled policy,
     reward adds a clearance term.
  3. Coordinator: 43 inputs + both advices, PF/OA frozen, all scenes; per axis scores [PF, OA, STOP].
Every MPC override costs reward. Output experts.npz loads with control.ExpertsPolicy.
Usage: python -m navigation.train_rl_experts OUTDIR [--workers 14] [--seed 0]"""
import argparse, json, time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # learner only; rollouts stay on CPU workers

from .control import ExpertsPolicy, student_observation
from .distill import KINDS, episode, make_tasks, summary
from .model import Critic
from .train_rl_driver import Recorder, STUDENT, transitions

STAGES = {'pf': (7, 2, 64, ('open',)), 'oa': (43, 2, 128, KINDS), 'co': (47, 6, 64, ('open',) + KINDS)}
CLEARANCE = .1  # OA only: reward per tick for keeping up to 0.4 m to the nearest obstacle


class Net(nn.Module):
    """tanh MLP actor with fixed input scaling and a log-std head (same layout as the student)."""
    def __init__(self, n_in, n_out, hidden, mean=None, std=None):
        super().__init__()
        self.register_buffer('mean', torch.zeros(n_in) if mean is None else torch.tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.ones(n_in) if std is None else torch.tensor(std, dtype=torch.float32))
        self.l0, self.l1, self.mu, self.log_std = nn.Linear(n_in, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, n_out), nn.Linear(hidden, n_out)
        with torch.no_grad():
            self.log_std.weight.zero_(); self.log_std.bias.fill_(-1.2)

    def forward(self, x):
        h = torch.tanh(self.l1(torch.tanh(self.l0((x - self.mean) / self.std))))
        return self.mu(h), self.log_std(h).clamp(-5., 0.)

    def sample(self, x):
        mu, log_std = self(x)
        dist = torch.distributions.Normal(mu, log_std.exp())
        u = dist.rsample(); a = torch.tanh(u)
        return a, (dist.log_prob(u) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1, keepdim=True), torch.tanh(mu)

    def export(self, prefix):
        out = {prefix + 'mean': self.mean.cpu().numpy().astype(np.float64), prefix + 'std': self.std.cpu().numpy().astype(np.float64)}
        for i, layer in enumerate((self.l0, self.l1, self.mu)):
            out[f'{prefix}w{i}'] = layer.weight.detach().cpu().numpy().T.astype(np.float64)
            out[f'{prefix}b{i}'] = layer.bias.detach().cpu().numpy().astype(np.float64)
        out[prefix + 'lsw'] = self.log_std.weight.detach().cpu().numpy().T.astype(np.float64)
        out[prefix + 'lsb'] = self.log_std.bias.detach().cpu().numpy().astype(np.float64)
        return out


def from_student():
    d = np.load(STUDENT)
    net = Net(43, 2, 128, d['mean'], d['std'])
    with torch.no_grad():
        for i, layer in enumerate((net.l0, net.l1, net.mu)):
            layer.weight.copy_(torch.tensor(d[f'w{i}'].T)); layer.bias.copy_(torch.tensor(d[f'b{i}']))
        net.log_std.bias.fill_(-2.3)
    return net


class StagePolicy(ExpertsPolicy):
    """Worker-side policy: the stage being trained samples exploration noise; frozen experts act deterministically."""
    def __init__(self, w, stage, rng, explore):
        self.w, self.stage, self.rng, self.explore, self.last, self.weights = w, stage, rng, explore, None, None

    def sampled(self, prefix, x):
        x = np.asarray(x, np.float64)
        z = (x - self.w[prefix + 'mean']) / self.w[prefix + 'std']
        h = np.tanh(np.tanh(z @ self.w[prefix + 'w0'] + self.w[prefix + 'b0']) @ self.w[prefix + 'w1'] + self.w[prefix + 'b1'])
        u = h @ self.w[prefix + 'w2'] + self.w[prefix + 'b2']
        if self.explore:
            u = u + np.exp(np.clip(h @ self.w[prefix + 'lsw'] + self.w[prefix + 'lsb'], -5., 0.)) * self.rng.standard_normal(len(u))
        a = np.tanh(u)
        self.last = (x.astype(np.float32), a.astype(np.float32))
        return a

    def __call__(self, obs):
        if self.stage == 'pf':
            return self.sampled('pf_', obs[:self.PF_INPUTS])
        if self.stage == 'oa':
            return self.sampled('oa_', obs)
        pf, oa = self.net('pf_', obs[:self.PF_INPUTS]), self.net('oa_', obs)
        return self.blend(self.sampled('co_', np.concatenate((obs, pf, oa))), pf, oa)


def init():
    global WORKER
    WORKER = make_tasks()


def rollout(args):
    kind, seed, w, stage, explore = args
    task, mpc = WORKER
    rec = Recorder(mpc, StagePolicy(w, stage, np.random.default_rng(seed + 11), explore))
    result = episode(task, kind, seed, rec)
    result['fallback'] = rec.safe.fallbacks / max(rec.safe.checked, 1)
    rows = transitions(rec.ticks, result['status']) if explore else []
    if stage == 'oa':  # nearest-obstacle gap is the min of the 36 scaled sector ranges (x 3 m)
        rows = [(o, a, r + CLEARANCE * min(3. * float(o[7:].min()), .4) / .4, o2, d) for o, a, r, o2, d in rows]
    if explore:
        result.pop('ticks_ms', None)
    return result, rows


def alone(args):
    kind, seed, w = args
    task, _ = WORKER
    policy = StagePolicy(w, 'co', None, False)

    class Direct:
        def reset(self): pass
        def refine(self, reference, state, route, circles, cfg):
            return np.r_[policy(student_observation(state, route, circles, cfg)) * cfg.max_speed, reference[2]], {'status': 'ok'}
    return episode(task, kind, seed, Direct())


def train_stage(pool, stage, actor, frozen, rounds, episodes, out, log, bc_target=None, seed=0):
    n_in, n_out, _, kinds = STAGES[stage]
    prefix = stage + '_'
    q1, q2, t1, t2 = (Critic(n_in, n_out, 256) for _ in range(4))
    t1.load_state_dict(q1.state_dict()); t2.load_state_dict(q2.state_dict())
    for net in (actor, q1, q2, t1, t2) + ((bc_target,) if bc_target is not None else ()):
        net.to(DEV)
    a_opt, q_opt = torch.optim.Adam(actor.parameters(), 3e-4 if bc_target is None else 1e-4), torch.optim.Adam([*q1.parameters(), *q2.parameters()], 3e-4)
    replay, rng, alpha, best = deque(maxlen=300_000), np.random.default_rng(len(stage) + 1000 * seed), .01, None
    for r in range(rounds):
        started = time.time(); w = {**frozen, **actor.export(prefix)}
        results = pool.map(rollout, [(kinds[i % len(kinds)], 2_000_000 + 10_000_000 * seed + 10_000 * len(log) + r * episodes + i, w, stage, True) for i in range(episodes)])
        new = [t for _, rows in results for t in rows]; replay.extend(new)
        bc = max(.2, 1. - r / 60) if bc_target is not None else 0.
        losses = []
        for _ in range(len(new) // 4 if len(replay) >= 2048 else 0):
            idx = rng.integers(len(replay), size=1024)  # big batches, 1/4 the updates: same samples, fewer GPU launches
            s, act, rew, s2, done = (torch.tensor(np.array(x), dtype=torch.float32, device=DEV) for x in zip(*[replay[i] for i in idx]))
            rew, done = rew[:, None], done[:, None]
            with torch.no_grad():
                a2, logp2, _ = actor.sample(s2)
                target = rew + .98 * (1 - done) * (torch.minimum(t1(s2, a2), t2(s2, a2)) - alpha * logp2)
            q_loss = F.mse_loss(q1(s, act), target) + F.mse_loss(q2(s, act), target)
            q_opt.zero_grad(); q_loss.backward(); q_opt.step()
            if r >= 3:
                new_a, logp, mean_a = actor.sample(s)
                q = torch.minimum(q1(s, new_a), q2(s, new_a))
                a_loss = (alpha * logp - q).mean() / q.abs().mean().detach().clamp(min=1e-3)
                if bc:
                    with torch.no_grad():
                        teacher = bc_target.sample(s)[2]
                    a_loss = a_loss + bc * F.mse_loss(mean_a, teacher)
                a_opt.zero_grad(); a_loss.backward(); a_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_([*t1.parameters(), *t2.parameters()], [*q1.parameters(), *q2.parameters()], .005)
            losses.append(q_loss.detach())
        res = [x for x, _ in results]
        log.append({'stage': stage, 'round': r, 'transitions': len(new), 'complete': sum(x['status'] == 'complete' for x in res),
                    'collision': sum(x['status'] == 'true_collision' for x in res), 'override': round(float(np.mean([x['fallback'] for x in res])), 3),
                    'q_loss': round(float(torch.stack(losses).mean()), 4) if losses else None, 'seconds': round(time.time() - started, 1)})
        print(json.dumps(log[-1]), flush=True)
        if (r + 1) % 20 == 0 or r == rounds - 1:
            w = {**frozen, **actor.export(prefix)}
            res = [x for x, _ in pool.map(rollout, [(kinds[i % len(kinds)], 500_000 + i, w, stage, False) for i in range(20 * len(kinds))], chunksize=2)]
            score = (-sum(x['status'] == 'true_collision' for x in res), sum(x['status'] == 'complete' for x in res), -float(np.mean([x['fallback'] for x in res])))
            log.append({'stage': stage, 'eval_round': r + 1, 'complete': score[1], 'of': len(res), 'collisions': -score[0], 'override': round(-score[2], 3)})
            print(json.dumps(log[-1]), flush=True)
            if best is None or score > best[0]:
                best = (score, {k: v.copy() for k, v in w.items() if k.startswith(prefix)})
    np.savez(out / f'{stage}.npz', **best[1])
    return best[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out'); p.add_argument('--workers', type=int, default=14); p.add_argument('--episodes', type=int, default=28)
    p.add_argument('--rounds', type=int, nargs=3, default=(40, 100, 100), metavar=('PF', 'OA', 'CO')); p.add_argument('--eval', type=int, default=100)
    p.add_argument('--seed', type=int, default=0, help='0 reproduces rl_experts_v2; others shift init, replay sampling and training scenes')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); torch.set_num_threads(4)
    log, frozen = [], {}
    with Pool(a.workers, initializer=init) as pool:
        frozen.update(train_stage(pool, 'pf', Net(7, 2, 64), frozen, a.rounds[0], a.episodes, out, log, seed=a.seed))
        frozen.update(train_stage(pool, 'oa', from_student(), frozen, a.rounds[1], a.episodes, out, log, bc_target=from_student().requires_grad_(False), seed=a.seed))
        frozen.update(train_stage(pool, 'co', Net(47, 6, 64), frozen, a.rounds[2], a.episodes, out, log, seed=a.seed))
        np.savez(out / 'experts.npz', **frozen)
        report = {'training': log}
        for kind in KINDS:
            report.setdefault('experts_with_safety', {})[kind] = summary([x for x, _ in pool.map(rollout, [(kind, 900_000 + i, frozen, 'co', False) for i in range(a.eval)], chunksize=2)])
            report.setdefault('experts_alone', {})[kind] = summary(pool.map(alone, [(kind, 900_000 + i, frozen) for i in range(a.eval)], chunksize=2))
            print(kind, json.dumps(report['experts_with_safety'][kind]), json.dumps(report['experts_alone'][kind]), flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
