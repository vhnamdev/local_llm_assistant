"""One recorded floor trial on the Pi: WAV or text -> the normal voice mission, plus scans, controller trace and measures.

python -m deployment.floor_trial_pi ID --say "Move forward fifty centimeters." [--wav FILE] [--dry-run]
python -m deployment.floor_trial_pi ID --label '{"contact": false, "measured": "49 cm"}'
Writes ~/nimo/floor_trials/ID/ (command.wav, out.txt, scans.jsonl.gz, trace.jsonl, machine.jsonl, result.json). An ID is never overwritten."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

from navigation.hardware_io import SERVICE, JsonClient

HOME = Path.home() / 'nimo'
TRIALS = HOME / 'floor_trials'


def rotation(h):
    return np.array([[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]])


def points(scan):
    a = np.array(scan['angles'])
    r = np.array([math.nan if v is None or v == 'clear' else v for v in scan['ranges']], float)
    ok = np.isfinite(r) & (r < 5.)
    return r[ok, None] * np.column_stack((np.cos(a[ok]), np.sin(a[ok])))


def raw_pose(scan):
    return np.array([*(np.array(scan['origin']) + scan['state'][:2]), scan['state'][2]])


def scan_motion(first, last, guess):
    """Motion between two scans by ICP, started around `guess`: (forward, left, turn), fit in metres (70% quantile)."""
    from scipy.spatial import cKDTree
    a, b, best = points(first), points(last), (9., None)
    tree = cKDTree(a)
    for dx in (-.2, 0., .2):
        for dy in (-.2, 0., .2):
            t, h = np.array(guess[:2]) + [dx, dy], guess[2]
            for _ in range(30):
                moved = b @ rotation(h).T + t
                d, i = tree.query(moved)
                near = d <= np.quantile(d, .7)
                m, n = moved[near], a[i[near]]
                c = (m - m.mean(0)).T @ (n - n.mean(0))
                dh = math.atan2(c[0, 1] - c[1, 0], c[0, 0] + c[1, 1])
                t, h = rotation(dh) @ (t - m.mean(0)) + n.mean(0), h + dh
            fit = float(np.quantile(d, .7))
            if fit < best[0]:
                best = fit, [float(t[0]), float(t[1]), math.remainder(h, 2 * math.pi)]
    return best[1], best[0]


def body_gap(scan):
    p = np.abs(points(scan)) - [.105, .085]
    return float(np.sort(np.linalg.norm(np.maximum(p, 0.), axis=1))[2]) if len(p) > 2 else math.nan  # third nearest: ignores stray rays


def measure(scans, trace, out):
    first, last = raw_pose(scans[0]), raw_pose(scans[-1])
    odom = [*(rotation(-first[2]) @ (last - first)[:2]), math.remainder(last[2] - first[2], 2 * math.pi)]
    lidar, fit = scan_motion(scans[0], scans[-1], odom)
    lines = [json.loads(line) for line in out.splitlines() if line.startswith('{')]
    plan = next((x for x in lines if 'heard' in x), {})
    states = [r['task']['status'] for r in trace]
    control = [r['task']['navigation'].get('control', {}) for r in trace if r['task'].get('navigation')]
    return {'heard': plan.get('heard'), 'plan': plan.get('plan'), 'mission': lines[-1] if lines else None,
            'motions': [s for s in states if s != 'running'], 'motion_s': round(trace[-1]['time'] - trace[0]['time'], 1) if trace else 0.,
            'odometry_forward_left_turndeg': [round(odom[0], 3), round(odom[1], 3), round(math.degrees(odom[2]), 1)],
            'lidar_forward_left_turndeg': [round(lidar[0], 3), round(lidar[1], 3), round(math.degrees(lidar[2]), 1)], 'lidar_fit_cm': round(100 * fit, 1),
            'min_body_gap_cm': round(100 * min(map(body_gap, scans)), 1),
            'mpc_share': round(float(np.mean([not c.get('student', True) for c in control])), 3) if control else None}


def machine():
    """Whole-board CPU counters, memory in use, temperature and the memory (PSS) of NIMO's own Python processes."""
    ticks = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    memory = {k: int(v.split()[0]) / 1024 for k, v in (line.split(':') for line in Path('/proc/meminfo').read_text().splitlines())}
    pss = 0.
    for process in Path('/proc').glob('[0-9]*'):
        try:
            words = (process / 'cmdline').read_bytes().split(b'\0')
            if int(process.name) != os.getpid() and b'python' in words[0] and any(w.startswith((b'navigation.', b'deployment.', b'eye.', b'ear.')) for w in words):
                pss += int(re.search(r'^Pss:\s+(\d+)', (process / 'smaps_rollup').read_text(), re.M)[1]) / 1024
        except (OSError, TypeError):
            pass  # the process ended or belongs to root
    try:
        temperature = int(Path('/sys/class/thermal/thermal_zone0/temp').read_text()) / 1000
    except OSError:
        temperature = None
    return {'t': time.monotonic(), 'busy': sum(ticks) - ticks[3] - ticks[4], 'total': sum(ticks),
            'ram_used_mib': round(memory['MemTotal'] - memory['MemAvailable']), 'nimo_pss_mib': round(pss), 'temp_c': temperature}


def usage(samples):
    cpu = [100 * (b['busy'] - a['busy']) / max(b['total'] - a['total'], 1) for a, b in zip(samples, samples[1:])]
    return {'cpu_mean_percent': round(100 * (samples[-1]['busy'] - samples[0]['busy']) / max(samples[-1]['total'] - samples[0]['total'], 1), 1),
            'cpu_max_percent': round(max(cpu), 1), 'temp_max_c': max((s['temp_c'] for s in samples if s['temp_c'] is not None), default=None),
            **{f'{k}_max': max(s[k] for s in samples) for k in ('ram_used_mib', 'nimo_pss_mib')}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('id')
    p.add_argument('--say', help='the words that were meant')
    p.add_argument('--wav', type=Path)
    p.add_argument('--dry-run', action='store_true', help='plan and record, no motion')
    p.add_argument('--label', type=json.loads, help='what the person saw; added to an existing trial')
    a = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_]+', a.id):
        raise SystemExit('ID: letters, digits and _ only')
    folder = TRIALS / a.id
    if a.label is not None:
        (folder / 'label.json').write_text(json.dumps(a.label, indent=1))
        return print('label saved')
    if not a.say:
        raise SystemExit('--say is required')
    folder.mkdir(parents=True)
    command = [sys.executable, '-W', 'ignore', '-m', 'deployment.voice_drive_pi']
    if a.wav:
        shutil.copy(a.wav, folder / 'command.wav')
        command += ['--wav', str(folder / 'command.wav')]
    else:
        command += ['--text', a.say]
    client = JsonClient(SERVICE)
    trace = Path((HOME / 'motion-service.dir').read_text().strip()) / 'controller/trace.jsonl'
    offset, scans = trace.stat().st_size, []

    def sample():
        try:
            scans.append({**client.request({'op': 'scan'}), 't': time.monotonic()})
        except ValueError:
            pass  # one dropped sample
    for _ in range(20):
        sample()
        if scans:
            break
        time.sleep(.1)
    else:
        raise SystemExit('No LiDAR sample from the motion service')
    began, machines = time.monotonic(), [machine()]
    with (folder / 'out.txt').open('w') as out:
        mission = subprocess.Popen(command + ([] if a.dry_run else ['--drive']), stdout=out, stderr=subprocess.STDOUT)
        try:
            while mission.poll() is None:
                time.sleep(.25)
                sample()
                if time.monotonic() - machines[-1]['t'] >= 1.:
                    machines.append(machine())
        except BaseException:
            mission.terminate()  # the service stops the wheels when this client goes away
            raise
    total = time.monotonic() - began
    machines.append(machine())
    (folder / 'machine.jsonl').write_text(''.join(json.dumps(m) + '\n' for m in machines))
    time.sleep(.5)
    sample()
    with trace.open('rb') as source:
        source.seek(offset)
        rows = source.read().decode()
    (folder / 'trace.jsonl').write_text(rows)
    with gzip.open(folder / 'scans.jsonl.gz', 'wt') as f:
        f.writelines(json.dumps(s) + '\n' for s in scans)
    text = (folder / 'out.txt').read_text()
    moves = [r for r in map(json.loads, rows.splitlines()) if 'state' in r]
    result = {'trial': a.id, 'unix': round(time.time()), 'meant': a.say, 'input': 'microphone' if a.wav else 'text', 'dry_run': a.dry_run,
              'exit': mission.returncode, 'total_s': round(total, 1), 'load': os.getloadavg()[0], **usage(machines), **measure(scans, moves, text)}
    (folder / 'result.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
