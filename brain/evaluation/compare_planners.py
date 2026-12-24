"""Language baselines on the same held-out sentences: grammar, SLM, grammar->SLM (+grounding), few-shot LLMs (Ollama),
the deployed confident SLM, LoRA LLMs (--ft) alone and as fallback when the SLM path abstains.

PYTHONPATH=brain:. python -m evaluation.compare_planners OUTDIR [--per-category 50] [--llm qwen2.5:0.5b qwen3:8b]
Exact match = the whole plan (skills, order, every argument) equals the label. Abstain = no plan ([]/None).
"""
import argparse, json, random, re, time, urllib.request
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import torch

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / 'brain/data/nimo_voice_missions_en_1m_v3/nimo_voice_missions_1m_v3.zip'
SLM = ROOT / 'brain/checkpoints/mission_seq2seq_v3/best.pt'
ADAPTER = ROOT / 'brain/evaluation_reports/ordered_voice_v1/run02/adapter.pt'
OLLAMA = 'http://127.0.0.1:11434/api/chat'


def sample(z, split, per, seed=0):
    rows = [json.loads(l) for l in z.open(split + '.jsonl')]
    by = defaultdict(list)
    for r in rows:
        by[r['category']].append(r)
    rng = random.Random(seed)
    return [r for c in sorted(by) for r in rng.sample(by[c], min(per, len(by[c])))]


def to_dataset(plan):
    """Grammar output -> corpus schema (approach target nested, no bookkeeping keys)."""
    out = []
    for s in plan or []:
        args = {k: v for k, v in s['args'].items()}
        if s['skill'] == 'approach_object':
            args = {'target': {k: v for k, v in args.items() if not (k == 'color' and v == 'any')}}
        out.append({'skill': s['skill'], 'args': args})
    return out


def normal(plan):
    """Ints written as strings by an LLM still count; anything that is not a list of steps is malformed (None)."""
    def fix(v):
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, str) and v.isdigit():
            return int(v)
        return v
    if plan is None:
        return None
    if not isinstance(plan, list) or not all(isinstance(s, dict) and 'skill' in s for s in plan):
        return None
    return [{'skill': s['skill'], 'args': fix(s.get('args') or {})} for s in plan]


def invented(plan, text, fuzzy=False):
    """Target words (colour/object/landmark/clothing) the planner emitted that were never said; fuzzy = the deployed
    grounding, which also accepts a close mishearing (the reported invented_target metric stays literal)."""
    from inference.mission_adapter import heard_like
    heard = set(re.findall(r"[a-z0-9']+", text.casefold()))
    said = (lambda w: heard_like(w, heard)) if fuzzy else heard.__contains__
    bad = []
    def walk(node):
        for k, v in node.items():
            if isinstance(v, dict):
                walk(v)
            elif k in ('color', 'object', 'landmark', 'item') and v != 'any' and not all(map(said, str(v).split())):
                bad.append(v)
    for s in plan or []:
        walk(s['args'])
    return bad


class Grammar:
    def __init__(self):
        from inference.mission_adapter import MissionAdapter
        self.m = MissionAdapter(ADAPTER)
    def __call__(self, text):
        return to_dataset(self.m.plan_corrected(text)[0])


class Slm:
    def __init__(self):
        from training.train_mission_seq2seq import MissionPlanner
        torch.set_num_threads(1)
        self.m = MissionPlanner(SLM)
    def __call__(self, text):
        return self.m.plan(text)


class Hybrid:  # deployed order: grammar first, SLM only when grammar has no plan; SLM output must be grounded
    def __init__(self, grammar, slm, grounding):
        self.g, self.s, self.grounding = grammar, slm, grounding
    def __call__(self, text):
        plan = self.g(text)
        if plan:
            return plan
        plan = self.s(text)
        if self.grounding and plan and invented(plan, text):
            return []
        return plan


class Confident:  # deployed SLM path: grounded, and a low-confidence plan counts as no plan (the robot beeps 'unsure')
    def __init__(self, slm):
        from training.train_mission_seq2seq import CONFIDENT
        self.s, self.floor = slm, CONFIDENT
    def __call__(self, text):
        plan, conf = self.s.m.scored([text])[0]
        return [] if conf < self.floor or plan and invented(plan, text, fuzzy=True) else plan


class Fallback:  # fast path first; the slow LLM only when it abstains, grounded like the deployed path
    def __init__(self, first, second):
        self.first, self.second = first, second
    def __call__(self, text):
        plan = self.first(text)
        if plan:
            return plan
        plan = self.second(text)
        return [] if plan and invented(plan, text) else plan


SYSTEM = """You turn a spoken robot command into a JSON plan for a mobile robot. Reply with {"plan": [...]} only.
Skills and arguments:
- move {direction: forward|backward, distance_cm: int}
- turn {direction: left|right, angle_deg: int}
- approach_object / pick_object / find_object / query_visible {target}
- fetch_object {target, destination: "speaker"}
- place_object {source: "held_object", destination: {object, color?, size?}}
- stop {}, stay {}
target = {object, color?, size?, position?: front|behind|left|right, relation?: {type, landmark}, reference?: pointing|deictic, clothing?: {color, item}}
Steps keep the spoken order. If the sentence is not a direct command now (a question that is not about visibility,
a condition, a negation, a story, something for later), reply {"plan": []}. Examples:"""


class Llm:
    def __init__(self, model, shots):
        self.model = model
        self.messages = [{'role': 'system', 'content': SYSTEM}]
        for r in shots:
            self.messages += [{'role': 'user', 'content': r['text']},
                              {'role': 'assistant', 'content': json.dumps({'plan': r['plan'] or []})}]
    def __call__(self, text):
        body = {'model': self.model, 'stream': False, 'format': 'json', 'think': False, 'keep_alive': '10m',
                'options': {'temperature': 0, 'seed': 0},
                'messages': self.messages + [{'role': 'user', 'content': text}]}
        req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        reply = json.loads(urllib.request.urlopen(req, timeout=120).read())['message']['content']
        try:
            return json.loads(reply).get('plan')
        except (json.JSONDecodeError, AttributeError):
            return None


def score(planner, rows):
    by, ms, out = defaultdict(lambda: [0, 0]), [], []
    t = {'exact': 0, 'abstain': 0, 'malformed': 0, 'false_action': 0, 'negatives': 0, 'invented_target': 0, 'n': len(rows)}
    for r in rows:
        start = time.perf_counter()
        try:
            got = normal(planner(r['text']))
        except Exception:  # an arm must never stop the benchmark; a crash counts as malformed
            got = None
        ms.append(1000 * (time.perf_counter() - start))
        gold = r['plan'] or []
        hit = got == gold
        t['exact'] += hit
        t['malformed'] += got is None
        t['abstain'] += got == []
        t['negatives'] += not gold
        t['false_action'] += (not gold) and bool(got)
        t['invented_target'] += bool(got) and bool(invented(got, r['text']))
        by[r['category']][0] += hit; by[r['category']][1] += 1
        out.append({'id': r['id'], 'hit': hit, 'got': got})
    answered = t['n'] - t['abstain'] - t['malformed']
    right_when_answered = sum(o['hit'] and bool(o['got']) for o in out)
    ms.sort()
    return {**t, 'exact_rate': round(t['exact'] / t['n'], 4),
            'precision_when_acting': round(right_when_answered / max(answered, 1), 4),
            'acted_rate': round(answered / t['n'], 4),
            'ms_median': round(ms[len(ms) // 2], 1), 'ms_p95': round(ms[int(.95 * len(ms))], 1),
            'by_category': {c: round(a / b, 3) for c, (a, b) in sorted(by.items())}}, out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--per-category', type=int, default=50)
    p.add_argument('--llm', nargs='*', default=['qwen2.5:0.5b', 'qwen3:8b'])
    p.add_argument('--shots', type=int, default=2, help='in-context examples per category, from train')
    p.add_argument('--ft', nargs='*', default=[], type=Path, help='LoRA runs from training.finetune_llm_planner')
    p.add_argument('--only-new', action='store_true', help='skip arms already in report.json without loading them')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(CORPUS) as z:
        sets = {'test_heldout_templates': sample(z, 'test', a.per_category),
                'validation_harder_templates': sample(z, 'validation', a.per_category)}
        shots = sample(z, 'train', a.shots, seed=1)
    arms = {}
    if not a.only_new or a.ft:
        grammar, slm = Grammar(), Slm()
    if not a.only_new:
        arms = {'grammar_only': grammar, 'slm_only': slm, 'grammar_then_slm': Hybrid(grammar, slm, False),
                'grammar_then_slm_grounded': Hybrid(grammar, slm, True),
                'slm_grounded_confident': Confident(slm)}
        arms.update({f'llm_{m}_{len(shots)}shot': Llm(m, shots) for m in a.llm})
    for run in a.ft:
        from training.finetune_llm_planner import FinetunedPlanner
        info = json.loads((run / 'run.json').read_text())
        name, llm = f"llm_{info['base'].split('/')[-1]}_lora_{info['rows']}rows", FinetunedPlanner(run).plan
        arms[name] = llm
        arms[f'slm_then_{name}'] = Fallback(slm, llm)
        arms[f'grammar_then_slm_grounded_then_{name}'] = Fallback(Hybrid(grammar, slm, True), llm)
    report = json.loads((a.out / 'report.json').read_text()) if (a.out / 'report.json').exists() else {}
    for name, planner in arms.items():
        for split, rows in sets.items():
            if name in report.get(split, {}):
                continue  # resumable: LLM arms are slow
            res, out = score(planner, rows)
            report.setdefault(split, {})[name] = res
            (a.out / f'{split}__{name.replace(":", "_")}.jsonl').write_text('\n'.join(map(json.dumps, out)))
            (a.out / 'report.json').write_text(json.dumps(report, indent=1))
            print(split, name, json.dumps({k: v for k, v in res.items() if k != 'by_category'}), flush=True)


if __name__ == '__main__':
    main()
