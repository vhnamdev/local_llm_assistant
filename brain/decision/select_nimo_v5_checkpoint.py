"""Select a saved epoch and guidance using legacy validation actions only."""
import argparse
import json
from pathlib import Path

from decision.nimo_v5_model import DATA, decision_probs, digest, get_device, load_decision, read_rows
from decision.evaluate_nimo_v5 import guided_predict, load_slm, metrics, select, verify_regression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--slm', type=Path, default=Path('checkpoints/nimo_v43_js00/best.pt'))
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    if args.report_dir.exists():
        parser.error('Report directory exists; choose a new one')
    checkpoints = sorted(args.run_dir.glob('epoch_*.pt'))
    if not checkpoints:
        parser.error('No saved epochs; train with --save-epochs in a new run directory')
    device = get_device(args.device)
    manifest = verify_regression()
    slm, codec, merges, specials, _ = load_slm(args.slm, device)
    rows = read_rows(DATA / 'val.jsonl')
    base = guided_predict(slm, rows, codec, merges, specials, device, None, None, alpha=0)
    baseline = {'epoch': 0, 'checkpoint': str(checkpoints[0]), 'mode': 'baseline', 'alpha': 0.,
                **metrics(rows, base, base)}
    args.report_dir.mkdir(parents=True, exist_ok=False)
    records = [baseline]
    for path in checkpoints:
        dm, ck = load_decision(path, device)
        if (ck['train_sha256'] != digest(DATA / 'train.jsonl')
                or ck['val_sha256'] != digest(DATA / 'val.jsonl')
                or ck['test_sha256'] != manifest['test_sha256']):
            raise ValueError('Decision checkpoint dataset mismatch: ' + str(path))
        p, q = decision_probs(dm, rows, device)
        epoch_records = []
        for mode in ('category', 'skill'):
            for alpha in (.25, .5, 1., 2.):
                preds = guided_predict(slm, rows, codec, merges, specials, device, p, q, mode, alpha)
                record = {'epoch': ck['epoch'], 'checkpoint': str(path), 'mode': mode,
                          'alpha': alpha, **metrics(rows, preds, base)}
                assert record['fixed'] - record['regressed'] == record['exact'] - baseline['exact']
                epoch_records.append(record)
        records.extend(epoch_records)
        (args.report_dir / f'epoch_{ck["epoch"]:03d}.json').write_text(json.dumps(epoch_records, indent=2))
        best = select(records, baseline)
        print(f'Evaluated epoch {ck["epoch"]} | Best epoch {best["epoch"]} '
              f'{best["mode"]} alpha={best["alpha"]:g} | Exact {best["exact"]}/{len(rows)}', flush=True)
    selected = select(records, baseline)
    summary = {
        'rule': 'Validation only; baseline safety/exact constraints, then exact, macro, smaller alpha; earliest epoch on ties. Alpha zero allowed.',
        'slm_sha256': digest(args.slm), 'val_sha256': digest(DATA / 'val.jsonl'),
        'checkpoint_sha256': digest(selected['checkpoint']),
        'selected': selected, 'candidates': records,
    }
    (args.report_dir / 'selection.json').write_text(json.dumps(summary, indent=2))
    print('Selected:', selected['checkpoint'], selected['mode'], selected['alpha'], flush=True)
    print('No dev/regression labels used. Run original calibration CLI on selected checkpoint before fixed evaluation.')


if __name__ == '__main__':
    main()
