"""Native integration self-check for the experimental SDK thread budget (run on Pi)."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PROBE = '''
import json,sys
from pathlib import Path
from moonshine_voice import Transcriber,ModelArch,MoonshineError
try:
    model=Transcriber(sys.argv[1],ModelArch.MEDIUM_STREAMING)
except MoonshineError as error:
    print(json.dumps({'error':str(error),'error_code':error.error_code}));raise SystemExit(2)
print(json.dumps({'version':model.get_version(),'threads':len(list(Path('/proc/self/task').iterdir()))}))
model.close()
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    records = []
    for value in ('1', '2', '8', '0', '9', 'x', ''):
        env = os.environ.copy(); env['PYTHONPATH'] = str(args.package.resolve())
        env.pop('MOONSHINE_ORT_SINGLE_THREAD', None)
        env['MOONSHINE_ORT_NUM_THREADS'] = value
        result = subprocess.run([sys.executable, '-c', PROBE, str(args.model.resolve())],
                                env=env, text=True, capture_output=True, timeout=30)
        if value in ('1', '2', '8'):
            assert result.returncode == 0, result.stderr
            output = json.loads(result.stdout.strip().splitlines()[-1])
            assert output['version'] == 30000
            assert output['threads'] <= (8 if value in ('1', '2') else 64), output
        else:
            assert result.returncode == 2, (value, result.returncode, result.stderr)
            output = json.loads(result.stdout.strip().splitlines()[-1])
            assert output['error'] and 'version' not in output, output
        records.append({'value': value, 'returncode': result.returncode, **output})
    assert records[0]['threads'] < records[1]['threads'], records
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as f:
        json.dump(records, f, indent=2)
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
