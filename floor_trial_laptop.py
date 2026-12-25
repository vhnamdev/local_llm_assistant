"""Run recorded floor trials from the laptop: its microphone -> NIMO over SSH. Needs only ssh and: pip install sounddevice numpy

python floor_trial_laptop.py [--host pi@raspberrypi.local] [--text] [--dry-run]
Ctrl+C while NIMO moves stops it."""
import argparse
import io
import json
import shlex
import subprocess
import wave

STAGE = '/home/pi/nimo/runs/stationary-20261218-K46lgv'
RUN = f'cd {STAGE} && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={STAGE}/brain:{STAGE}:$HOME/nimo/deps/sherpa_onnx OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ' \
      '$HOME/nimo/.venv/bin/python -W ignore -m deployment.floor_trial_pi '
STOP = "pkill -TERM -f 'deployment[.]voice_drive_pi'"
COMMANDS = [('fwd50', 'Move forward fifty centimeters.'), ('back50', 'Move backward fifty centimeters.'), ('fwd100', 'Move forward one meter.'),
            ('left90', 'Turn left ninety degrees.'), ('right90', 'Turn right ninety degrees.'),
            ('left_fwd', 'Turn left ninety degrees then move forward fifty centimeters.'),
            ('neg_fwd', "Don't move forward fifty centimeters."), ('chat', 'I left my cup on the table.')]


def record(seconds):
    import sounddevice as sd
    print(f'Speak now ({seconds} s) - {sd.query_devices(kind="input")["name"]}', flush=True)
    pcm = sd.rec(seconds * 16000, samplerate=16000, channels=1, dtype='int16')
    sd.wait()
    out = io.BytesIO()
    with wave.open(out, 'wb') as wav:
        wav.setnchannels(1), wav.setsampwidth(2), wav.setframerate(16000)
        wav.writeframes(pcm.astype('<i2').tobytes())
    print('peak level', round(abs(pcm.astype(int)).max() / 32768, 2), '(below 0.05: too quiet)')
    return out.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='pi@raspberrypi.local')
    p.add_argument('--group', default='A', help='A open floor, B one obstacle, C narrow, D dead end, E coloured target, F several steps')
    p.add_argument('--seconds', type=int, default=5)
    p.add_argument('--text', action='store_true', help='no microphone')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    ssh = lambda command, **k: subprocess.run(['ssh', a.host, command], **({} if 'input' in k else {'stdin': subprocess.DEVNULL}), **k)  # else ssh eats typed keys
    while True:
        done = ssh('ls ~/nimo/floor_trials', stdout=subprocess.PIPE, text=True, check=True).stdout.split()
        prefix = ('dry_' if a.dry_run else '') + a.group
        count = lambda name: sum(d.startswith(f'{prefix}_{name}_') for d in done)
        print(f'\nGroup {a.group}')
        for i, (name, say) in enumerate(COMMANDS, 1):
            print(f'  {i}  {say:66s} done {count(name)}')
        choice = input('Number, another sentence, or q: ').strip()
        if choice.lower() == 'q':
            return
        if not choice:
            continue
        name, say = COMMANDS[int(choice) - 1] if choice.isdigit() and 0 < int(choice) <= len(COMMANDS) else ('other', choice)
        n = 1
        while f'{prefix}_{name}_{n}' in done:
            n += 1
        trial, data = f'{prefix}_{name}_{n}', None
        if not a.text:
            input(f'Say: "{say}"   Enter to record ')
            data = record(a.seconds)
            if input('Enter to send, r to discard: ').strip():
                continue
        remote = f'{RUN}{trial} --say {shlex.quote(say)}' + (' --dry-run' if a.dry_run else '')
        if data:
            remote = f'f=$(mktemp) && cat > $f && {remote} --wav $f; s=$?; rm -f $f; exit $s'
        try:
            reply = ssh(remote, stdout=subprocess.PIPE, **({'input': data} if data else {}))
        except KeyboardInterrupt:
            ssh(STOP)
            print('STOPPED')
            continue
        if reply.returncode:
            print('Trial failed; see the message above')
            continue
        r = json.loads(reply.stdout.decode().strip().splitlines()[-1])
        for key in ('heard', 'plan', 'mission', 'motions', 'odometry_forward_left_turndeg', 'lidar_forward_left_turndeg', 'min_body_gap_cm', 'total_s'):
            print(f'  {key}: {r[key]}')
        if a.dry_run:
            continue
        label = {'contact': input('Did it touch anything? y/N ').strip().lower() == 'y',
                 'measured': input('Measured distance/angle (tape, blank if not measured): ').strip() or None,
                 'note': input('Note (blank if none): ').strip() or None}
        ssh(f'{RUN}{trial} --label {shlex.quote(json.dumps(label))}', check=True)


if __name__ == '__main__':
    main()
