"""Exercise deployed modules with local fixtures; never opens a motor transport."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a new report path; existing evidence is preserved')
    root = Path(__file__).resolve().parents[1]
    report = {'architecture': platform.machine(), 'motor_backend': None, 'checks': {}}

    def check(name, function):
        started = time.monotonic()
        try:
            result = function()
            report['checks'][name] = {'ok': True, 'result': result}
        except Exception as error:
            report['checks'][name] = {'ok': False, 'error': str(error)}
        report['checks'][name]['seconds'] = time.monotonic() - started
        print(name, json.dumps(report['checks'][name]), flush=True)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n')

    def identities():
        manifest = json.loads((root / 'deployment_manifest.json').read_text())
        for relative, expected in manifest['files'].items():
            # Native setup replaces the PC build manifest with ARM evidence.
            if relative == 'ear/build_manifest.json':
                continue
            actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f'Transfer identity mismatch: {relative}')
        return {'verified_files': len(manifest['files']) - ('ear/build_manifest.json' in manifest['files'])}

    check('transfer_hashes', identities)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from inference.navigation import LanguagePlanner, LanguageNavigation
    from inference.rust_skills import RustSkills
    from inference.run_navigation import simulate
    from navigation.tasks import load_motion_bundle
    planner = None

    def language():
        nonlocal planner
        planner = LanguagePlanner(hybrid=True)
        cases = [('Go forward 100 cm.', {'skill': 'move', 'args': {'direction': 'forward', 'distance_cm': 100}}),
                 ('Turn left 90 degrees.', {'skill': 'turn', 'args': {'direction': 'left', 'angle_deg': 90}})]
        results = []
        for text, expected in cases:
            started = time.monotonic()
            action = planner.predict(text)
            if action != expected:
                raise ValueError(f'{text}: unexpected action {action}')
            results.append({'text': text, 'action': action, 'seconds': time.monotonic() - started})
        return results

    check('slm_decision', language)

    def rust():
        bridge = RustSkills()
        result = bridge.dispatch({'skill': 'move', 'args': {'direction': 'forward', 'distance_cm': 100}}, False)
        if result != {'kind': 'move', 'distance_m': 1.}:
            raise ValueError(f'Unexpected Rust metric command: {result}')
        return result

    check('rust_skills_tools', rust)

    def numerical_navigation():
        from navigation.core import advance_kinematics, motor_limits
        tasks, _ = load_motion_bundle(root / 'navigation/runs/control_campaign_v4/candidate_bundle.json')
        state = np.zeros(6)
        tasks.navigate_to([1., 0.], state, [], now=time.monotonic())
        timings = []
        for _ in range(300):
            now = time.monotonic()
            command, info = tasks.command(state, [], stamp=now, now=now, perception_valid=True)
            timings.append(1000 * (time.monotonic() - now))
            if info['status'] == 'complete':
                return {'final_state': state.tolist(), 'steps': len(timings),
                        'mean_control_ms': float(np.mean(timings)), 'max_control_ms': max(timings),
                        'slm_included': False, 'feedback': 'synthetic numerical state'}
            if info['status'] != 'running':
                raise ValueError(f'Numerical navigation failed: {info}')
            state, _, gap = advance_kinematics(state, motor_limits(command, state[3:], tasks.config), [], tasks.config)
            if gap <= 0:
                raise ValueError('Numerical collision')
        raise ValueError('Numerical navigation did not complete within300 steps')

    check('rl_mpc_fresh_feedback', numerical_navigation)

    def navigation():
        tasks, _ = load_motion_bundle(root / 'navigation/runs/control_campaign_v4/candidate_bundle.json')
        if planner is None:
            raise ValueError('Language model unavailable')
        runtime = LanguageNavigation(planner, tasks)
        result = simulate(runtime, 'Go forward 100 cm.')
        if result['terminal_reason'] != 'complete' or result['collision']:
            raise ValueError(json.dumps(result))
        return result

    check('slm_rust_rl_mpc_simulation', navigation)

    def eye():
        import cv2
        from eye.detector import YoloDetector
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        detector = YoloDetector()
        frame = cv2.imread(str(root / 'eye/examples/street.jpg'))
        results = []
        for size in (640, 960):
            detector.detect(frame, size)
            samples = []
            for _ in range(3):
                started = time.monotonic()
                boxes = detector.detect(frame, size)
                samples.append(1000 * (time.monotonic() - started))
                if not len(boxes) or not np.isfinite(boxes).all():
                    raise ValueError('Missing or invalid detections on bundled fixture')
            results.append({'size': size, 'boxes': len(boxes), 'mean_ms': float(np.mean(samples)),
                            'samples_ms': samples})
        return {'fixture_only': True, 'passes': results, 'forward_calls': detector.network_calls}

    check('eye_cpu_fixture', eye)

    def ear():
        from ear.whisper_cpp import WhisperCppEar
        result = WhisperCppEar().transcribe(root / 'ear/vendor/whisper.cpp/samples/jfk.wav')
        if 'country' not in result['text'].lower():
            raise ValueError(f'Unexpected fixture transcription: {result}')
        return result

    check('ear_native_file', ear)

    def mouth():
        from mouth.player import SOUNDS, NAMES
        manifest = json.loads((SOUNDS / 'manifest.json').read_text())
        if set(manifest['sounds']) != NAMES:
            raise ValueError('Sound registry mismatch')
        for entry in manifest['sounds'].values():
            if hashlib.sha256((SOUNDS / entry['file']).read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('Sound identity mismatch')
        subprocess.run(['aplay', '-q', '-D', 'null', str(SOUNDS / 'happy.wav')], check=True, timeout=5)
        return {'sounds': len(NAMES), 'alsa_null_decode': True, 'physical_speaker_tested': False}

    check('mouth_assets_alsa', mouth)
    if not all(item['ok'] for item in report['checks'].values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
