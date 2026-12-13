"""Predeclared smoothing/control experiment; select before diagnostic scoring."""
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from decision.nimo_v5_model import ROOT, DATA, decision_probs, digest, load_decision, read_rows
from decision.evaluate_nimo_v5 import guided_predict, load_slm, metrics, no_regression, verify_regression
from evaluation.action_metrics_v3 import predict
from tokenizer.bpe import encode

DEVSET = ROOT / 'data/nimo_v5_development_v1'
REPORT = ROOT / 'evaluation_reports/nimo_v5_step3'
SLM = ROOT / 'checkpoints/nimo_v43_js00/best.pt'


def development_metrics(rows, preds, base):
    if len(rows) != len(preds) or len(rows) != len(base):
        raise ValueError('Prediction count mismatch')
    result = metrics(rows, preds, base)
    result['wrong_rejection_reason'] = sum(
        r['target']['skill'] == 'no_action' and p is not None
        and p['skill'] == 'no_action' and p != r['target'] for r, p in zip(rows, preds))
    if rows and 'family_id' in rows[0]:
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row['family_id']].append(i)
        per = {}
        for family, ix in groups.items():
            part = metrics([rows[i] for i in ix], [preds[i] for i in ix])
            per[family] = {k: part[k] for k in ('samples', 'exact', 'exact_rate', 'paired_exact', 'paired_total')}
        result['per_family'] = per
        result['family_exact'] = sum(s['exact_rate'] for s in per.values()) / len(per)
    assert result['fixed'] - result['regressed'] == result['exact'] - metrics(rows, base)['exact']
    return result


def choose(records, baseline):
    eligible = [r for r in records if no_regression(r, baseline)]
    # Input order keeps baseline, earlier epoch, then declared arm/seed on ties.
    return max(eligible, key=lambda r: (r['family_exact'], r['exact'], r['macro'], -r['alpha'], -r['epoch']))


def main():
    if REPORT.exists():
        raise ValueError('Step3 report exists; never overwrite an experiment')
    device = torch.device('cuda')
    manifest = json.loads((DEVSET / 'manifest.json').read_text())
    for name, expected in manifest['files_sha256'].items():
        if digest(DEVSET / name) != expected:
            raise ValueError('Frozen development file changed: ' + name)
    for name, expected in manifest['source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('Original data changed: ' + name)
    if digest(ROOT / 'data/freeze_nimo_v5_development.py') != manifest['generator_sha256']:
        raise ValueError('Development generator changed')
    verify_regression()
    runs = [{'arm': arm, 'smoothing': smoothing, 'seed': seed,
             'run_dir': str(ROOT / f'checkpoints/nimo_v5_step3_{arm}_seed{seed}')}
            for arm, smoothing in (('control', 0.), ('smooth', .05)) for seed in (42, 7, 123)]
    for run in runs:
        if Path(run['run_dir']).exists():
            raise ValueError('Training run exists: ' + run['run_dir'])
    plan = {'runs': runs, 'epochs': 30, 'patience': 30, 'batch_size': 64,
            'samples_per_epoch': 8192, 'lr': .001, 'category_weight': .3,
            'candidate_epochs': [5, 10, 20, 30], 'modes': ['category', 'skill'],
            'alphas': [.25, .5, 1., 2.], 'slm_sha256': digest(SLM),
            'dev_manifest_sha256': digest(DEVSET / 'manifest.json'),
            'train_sha256': digest(DATA / 'train.jsonl'),
            'rule': 'selection only: nondecreasing exact, no safety-count increase vs SLM; family exact, micro exact, macro, smaller alpha, earlier epoch; baseline on ties then declared arm/seed order',
            'scope': 'Six new fixed-budget matched runs; no new training data or architecture. Both dev splits excluded by unchanged original training hashes and step2 exclusions. No diagnostic-driven retuning.',
            'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / 'decision').glob('*.py'))},
            'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)}
    REPORT.mkdir()
    (REPORT / 'plan.json').write_text(json.dumps(plan, indent=2))
    print('Plan frozen before training/scoring:', REPORT / 'plan.json', flush=True)
    for run in runs:
        cmd = [sys.executable, '-u', '-m', 'decision.train_nimo_v5', '--device', 'cuda',
               '--epochs', '30', '--patience', '30', '--batch-size', '64',
               '--samples-per-epoch', '8192', '--lr', '.001', '--category-weight', '.3',
               '--seed', str(run['seed']), '--label-smoothing', str(run['smoothing']),
               '--save-epochs', '--run-dir', run['run_dir']]
        with (REPORT / f'{run["arm"]}_{run["seed"]}_train.log').open('x') as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print('Trained', run['arm'], run['seed'], flush=True)
    slm, codec, merges, specials, _ = load_slm(SLM, device)
    selection_rows = read_rows(DEVSET / 'selection.jsonl')

    def baseline(rows, constrained=True):
        return predict(slm, rows, codec, merges, specials, encode, device, constrained=constrained)

    base = baseline(selection_rows)
    baseline_record = {'arm': 'baseline', 'seed': 0, 'epoch': 0, 'checkpoint': None,
                       'mode': 'baseline', 'alpha': 0., **development_metrics(selection_rows, base, base)}
    records = [baseline_record]
    run_winners = []
    for run in runs:
        run_records = [baseline_record]
        for epoch in plan['candidate_epochs']:
            path = Path(run['run_dir']) / f'epoch_{epoch:03d}.pt'
            dm, ck = load_decision(path, device)
            if ck['train_sha256'] != plan['train_sha256']:
                raise ValueError('Training data mismatch')
            p, q = decision_probs(dm, selection_rows, device)
            for mode in plan['modes']:
                for alpha in plan['alphas']:
                    preds = guided_predict(slm, selection_rows, codec, merges, specials, device, p, q, mode, alpha)
                    r = {**run, 'epoch': epoch, 'checkpoint': str(path), 'checkpoint_sha256': digest(path),
                         'mode': mode, 'alpha': alpha, **development_metrics(selection_rows, preds, base)}
                    records.append(r)
                    run_records.append(r)
        winner = choose(run_records, baseline_record)
        run_winners.append({'run': run, 'selected': winner})
        print('Selection', run['arm'], run['seed'], 'exact', winner['exact'],
              'family', winner['family_exact'], 'mode', winner['mode'], 'alpha', winner['alpha'], flush=True)
    selected = choose(records, baseline_record)
    selection = {'selected': selected, 'per_run': run_winners, 'candidates': records,
                 'plan_sha256': digest(REPORT / 'plan.json')}
    (REPORT / 'selection.json').write_text(json.dumps(selection, indent=2))
    print('FROZEN GLOBAL SELECTION', selected['arm'], selected['epoch'], selected['mode'], selected['alpha'], flush=True)

    def timed(call):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = call()
        torch.cuda.synchronize()
        return out, time.perf_counter() - start

    def evaluate(rows, label, configs):
        base, base_seconds = timed(lambda: baseline(rows))
        raw, raw_seconds = timed(lambda: baseline(rows, False))
        results = {'baseline_constrained': development_metrics(rows, base, base),
                   'baseline_raw': development_metrics(rows, raw, base)}
        predictions = {'baseline_constrained': base, 'baseline_raw': raw}
        times = {'baseline_constrained': base_seconds, 'baseline_raw': raw_seconds}
        for name, config in configs:
            if config['alpha'] == 0:
                preds, seconds = base, 0.
            else:
                path = Path(config['checkpoint'])
                if digest(path) != config['checkpoint_sha256']:
                    raise ValueError('Selected checkpoint changed')
                dm, _ = load_decision(path, device)
                def infer():
                    p, q = decision_probs(dm, rows, device)
                    return guided_predict(slm, rows, codec, merges, specials, device, p, q, config['mode'], config['alpha'])
                preds, seconds = timed(infer)
            results[name] = development_metrics(rows, preds, base)
            predictions[name] = preds
            times[name] = seconds
        (REPORT / f'{label}_predictions.jsonl').write_text(''.join(
            json.dumps({**row, 'predictions': {name: ps[i] for name, ps in predictions.items()}}) + '\n'
            for i, row in enumerate(rows)))
        summary = {'metrics': results, 'batch_wall_seconds': times,
                   'timing_scope': 'CUDA synchronized single passes including host prep, no warmup; no request p50/p95 or Pi measurement. Alpha-zero configs reuse baseline, extra time=0.',
                   'decoding': 'SLM raw and constrained separate; all guided outputs constrained.'}
        (REPORT / f'{label}_summary.json').write_text(json.dumps(summary, indent=2))
        print(label, {k: (v['exact'], v.get('family_exact'), v['missed_stop']) for k, v in results.items()}, flush=True)

    evaluate(selection_rows, 'selection', [('selected', selected)])
    # Diagnostic labels enter scoring only after selection.json has been saved.
    diagnostic = read_rows(DEVSET / 'diagnostic.jsonl')
    configs = [('selected', selected)] + [(f'{r["run"]["arm"]}_{r["run"]["seed"]}', r['selected']) for r in run_winners]
    evaluate(diagnostic, 'diagnostic', configs)
    for name, path in [('legacy_val', DATA / 'val.jsonl'),
                       ('legacy_dev', ROOT / 'data/nimo_v3e/challenge.jsonl'),
                       ('regression', ROOT / 'data/nimo_v42_benchmark/test.jsonl')]:
        evaluate(read_rows(path), name, [('selected', selected)])
    if digest(SLM) != plan['slm_sha256'] or digest(DEVSET / 'manifest.json') != plan['dev_manifest_sha256']:
        raise ValueError('Frozen SLM/data identity changed')
    (REPORT / 'complete.json').write_text(json.dumps({'complete': True, 'plan_sha256': digest(REPORT / 'plan.json'),
        'selection_sha256': digest(REPORT / 'selection.json'), 'slm_unchanged': True,
        'dev_manifest_unchanged': True, 'selected': {k: selected[k] for k in ('arm','epoch','mode','alpha','checkpoint')}}, indent=2))
    print('Complete:', REPORT, flush=True)


if __name__ == '__main__':
    main()
