"""Train the RL driver behind the MPC safety layer (SAC fine-tuning of the MPC-distilled policy).

The actor has the student's shape (43 -> 128 -> 128 -> 2, tanh) and starts from its weights; SAC then trains it
in the same simulated-LiDAR scenes, with the deployed safety layer in the loop: the MPC checks each RL command
over 2 s and replans (with the RL command as its reference) only when that command is unsafe. Every override costs
reward, so RL learns to drive the way the safety layer accepts. Output npz loads with control.StudentPolicy.
Usage: python -m navigation.train_rl_driver OUTDIR [--rounds 150] [--workers 14]"""
import argparse, json, math, time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # learner only; rollouts stay on CPU workers

from .control import DistilledMPC, StudentPolicy
from .distill import KINDS, episode, make_tasks, summary
from .model import Critic

STUDENT = Path('navigation/runs/distill_v1/student.npz')
PROGRESS, STEP, OVERRIDE, SUCCESS, COLLISION = 3., .02, .3, 5., 20.


class Driver(nn.Module):
    def __init__(self, student):
        super().__init__()
        d = np.load(student)
        self.register_buffer('mean', torch.tensor(d['mean'], dtype=torch.float32))
        self.register_buffer('std', torch.tensor(d['std'], dtype=torch.float32))
        self.l0, self.l1, self.mu = nn.Linear(43, 128), nn.Linear(128, 128), nn.Linear(128, 2)
        self.log_std = nn.Linear(128, 2)
        with torch.no_grad():
            for i, layer in enumerate((self.l0, self.l1, self.mu)):
                layer.weight.copy_(torch.tensor(d[f'w{i}'].T)); layer.bias.copy_(torch.tensor(d[f'b{i}']))
            self.log_std.weight.zero_(); self.log_std.bias.fill_(-2.3)  # start near the student (std ~0.1)

    def forward(self, x):
        h = torch.tanh(self.l1(torch.tanh(self.l0((x - self.mean) / self.std))))
        return self.mu(h), self.log_std(h).clamp(-5., 0.)

    def sample(self, x):
        mu, log_std = self(x)
        dist = torch.distributions.Normal(mu, log_std.exp())
        u = dist.rsample(); a = torch.tanh(u)
        logp = (dist.log_prob(u) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1, keepdim=True)
        return a, logp, torch.tanh(mu)

    def export(self):
        """Deterministic policy in StudentPolicy's npz layout (tanh on every layer)."""
        out = {'mean': self.mean.cpu().numpy().astype(np.float64), 'std': self.std.cpu().numpy().astype(np.float64)}
        for i, layer in enumerate((self.l0, self.l1, self.mu)):
            out[f'w{i}'] = layer.weight.detach().cpu().numpy().T.astype(np.float64); out[f'b{i}'] = layer.bias.detach().cpu().numpy().astype(np.float64)
        out['log_std_w'], out['log_std_b'] = self.log_std.weight.detach().cpu().numpy().T.astype(np.float64), self.log_std.bias.detach().cpu().numpy().astype(np.float64)
        return out


class Policy:
    """NumPy actor for the workers; samples exploration noise in pre-tanh space when `explore`."""
    def __init__(self, w, rng, explore):
        self.w, self.rng, self.explore, self.last = w, rng, explore, None

    def __call__(self, obs):
        x = (np.asarray(obs, np.float64) - self.w['mean']) / self.w['std']
        h = np.tanh(np.tanh(x @ self.w['w0'] + self.w['b0']) @ self.w['w1'] + self.w['b1'])
        u = h @ self.w['w2'] + self.w['b2']
        if self.explore:
            u = u + np.exp(np.clip(h @ self.w['log_std_w'] + self.w['log_std_b'], -5., 0.)) * self.rng.standard_normal(2)
        a = np.tanh(u)
        self.last = (np.asarray(obs, np.float32), a.astype(np.float32))
        return a


class Recorder:
    """Deployed safety layer (DistilledMPC, fallback reference = RL command) plus a transition log."""
    def __init__(self, mpc, policy):
        self.safe, self.policy, self.ticks = DistilledMPC(mpc, policy, fallback_to_proposal=True), policy, []

    def reset(self):
        pass

    def refine(self, reference, state, route, circles, cfg):
        out, info = self.safe.refine(reference, state, route, circles, cfg)
        points = route.points[route.index:]
        remaining = np.linalg.norm(points[0] - state[:2]) + np.linalg.norm(np.diff(points, axis=0), axis=1).sum() if len(points) else 0.
        self.ticks.append((*self.policy.last, not info['student'], float(remaining)))
        return out, info


def transitions(ticks, status):
    rows = []
    for i, (obs, a, override, remaining) in enumerate(ticks):
        last = i == len(ticks) - 1
        if last and status not in ('complete', 'true_collision'):
            break  # truncated: no next observation to bootstrap from
        nxt_remaining = 0. if last else ticks[i + 1][3]
        r = PROGRESS * (remaining - nxt_remaining) - STEP - OVERRIDE * override
        if last:
            r += SUCCESS if status == 'complete' else -COLLISION
        rows.append((obs, a, r, obs if last else ticks[i + 1][0], float(last)))
    return rows


def init():
    global WORKER
    WORKER = make_tasks()


def rollout(args):
    kind, seed, weights, explore = args
    task, mpc = WORKER
    policy = Policy(weights, np.random.default_rng(seed + 11), explore)
    rec = Recorder(mpc, policy)
    result = episode(task, kind, seed, rec)
    result['fallback'] = rec.safe.fallbacks / max(rec.safe.checked, 1)
    result.pop('ticks_ms', None) if explore else None
    return result, (transitions(rec.ticks, result['status']) if explore else [])


def alone(args):
    """RL without the safety layer (ablation): its command goes straight to motor-limit safety."""
    kind, seed, weights = args
    task, _ = WORKER
    policy = Policy(weights, None, False)

    class Direct:
        def reset(self): pass
        def refine(self, reference, state, route, circles, cfg):
            from .control import student_observation
            return np.r_[policy(student_observation(state, route, circles, cfg)) * cfg.max_speed, reference[2]], {'status': 'ok'}
    return episode(task, kind, seed, Direct())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out'); p.add_argument('--workers', type=int, default=14)
    p.add_argument('--rounds', type=int, default=150); p.add_argument('--episodes', type=int, default=28)
    p.add_argument('--eval-every', type=int, default=25); p.add_argument('--eval', type=int, default=100)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0); torch.set_num_threads(8)
    actor, student = Driver(STUDENT), Driver(STUDENT).requires_grad_(False)
    q1, q2 = Critic(43, 2, 256), Critic(43, 2, 256)
    t1, t2 = Critic(43, 2, 256), Critic(43, 2, 256); t1.load_state_dict(q1.state_dict()); t2.load_state_dict(q2.state_dict())
    for net in (actor, student, q1, q2, t1, t2):
        net.to(DEV)
    a_opt, q_opt = torch.optim.Adam(actor.parameters(), 1e-4), torch.optim.Adam([*q1.parameters(), *q2.parameters()], 3e-4)
    alpha, replay, log, best = .01, deque(maxlen=300_000), [], None
    rng = np.random.default_rng(0)

    def weights():
        return {k: v.copy() for k, v in actor.export().items()}

    with Pool(a.workers, initializer=init) as pool:
        for r in range(a.rounds):
            started = time.time(); w = weights()
            jobs = [(KINDS[i % 4], 1_000_000 + r * a.episodes + i, w, True) for i in range(a.episodes)]
            results = pool.map(rollout, jobs)
            new = [t for _, rows in results for t in rows]; replay.extend(new)
            bc = max(.2, 1. - r / 60)  # pull toward the MPC-distilled policy, relaxed over training
            stats = []
            for _ in range(len(new) // 4 if len(replay) >= 2048 else 0):
                idx = rng.integers(len(replay), size=1024)  # big batches, 1/4 the updates: same samples, fewer GPU launches
                s, act, rew, s2, done = (torch.tensor(np.array(x), dtype=torch.float32, device=DEV) for x in zip(*[replay[i] for i in idx]))
                rew, done = rew[:, None], done[:, None]
                with torch.no_grad():
                    a2, logp2, _ = actor.sample(s2)
                    target = rew + .98 * (1 - done) * (torch.minimum(t1(s2, a2), t2(s2, a2)) - alpha * logp2)
                q_loss = F.mse_loss(q1(s, act), target) + F.mse_loss(q2(s, act), target)
                q_opt.zero_grad(); q_loss.backward(); q_opt.step()
                if r >= 3:  # critic warm-up before the actor moves
                    new_a, logp, mean_a = actor.sample(s)
                    q = torch.minimum(q1(s, new_a), q2(s, new_a))
                    with torch.no_grad():
                        teacher = student.sample(s)[2]
                    a_loss = (alpha * logp - q).mean() / q.abs().mean().detach().clamp(min=1e-3) + bc * F.mse_loss(mean_a, teacher)
                    a_opt.zero_grad(); a_loss.backward(); a_opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_([*t1.parameters(), *t2.parameters()], [*q1.parameters(), *q2.parameters()], .005)
                stats.append(q_loss.detach())
            res = [x for x, _ in results]
            row = {'round': r, 'transitions': len(new), 'replay': len(replay), 'bc': round(bc, 2),
                   'complete': sum(x['status'] == 'complete' for x in res), 'collision': sum(x['status'] == 'true_collision' for x in res),
                   'override': round(float(np.mean([x['fallback'] for x in res])), 3),
                   'q_loss': round(float(torch.stack(stats).mean()), 4) if stats else None, 'seconds': round(time.time() - started, 1)}
            log.append(row); print(json.dumps(row), flush=True)
            if (r + 1) % a.eval_every == 0:
                w = weights()
                res = [x for x, _ in pool.map(rollout, [(KINDS[i % 4], 500_000 + i, w, False) for i in range(120)], chunksize=2)]
                score = (sum(x['status'] == 'complete' for x in res), -sum(x['status'] == 'true_collision' for x in res),
                         -float(np.mean([x['fallback'] for x in res])))
                np.savez(out / f'rl_r{r + 1}.npz', **w)
                log.append({'eval_round': r + 1, 'complete_of_120': score[0], 'collisions': -score[1], 'override': round(-score[2], 3)})
                print(json.dumps(log[-1]), flush=True)
                if best is None or (score[1], score[0], score[2]) > (best[1][1], best[1][0], best[1][2]):
                    best = (r + 1, score); np.savez(out / 'rl_driver.npz', **w)
                torch.save({'actor': actor.state_dict(), 'q1': q1.state_dict(), 'q2': q2.state_dict()}, out / 'last.pt')
        # Held-out comparison on the distillation report's seeds (900000+), same scenes as teacher/student there.
        w = dict(np.load(out / 'rl_driver.npz'))
        report = {'selected_round': best[0], 'training': log}
        for kind in KINDS:
            report.setdefault('rl_with_safety', {})[kind] = summary([x for x, _ in pool.map(rollout, [(kind, 900_000 + i, w, False) for i in range(a.eval)], chunksize=2)])
            report.setdefault('rl_alone', {})[kind] = summary(pool.map(alone, [(kind, 900_000 + i, w) for i in range(a.eval)], chunksize=2))
            print(kind, json.dumps(report['rl_with_safety'][kind]), json.dumps(report['rl_alone'][kind]), flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
