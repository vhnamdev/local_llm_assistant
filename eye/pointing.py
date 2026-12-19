"""Stationary English speech + pointing preview, in source image pixels."""
import argparse
import json
import math
import re
import tempfile
import time
import wave
from pathlib import Path

import cv2
import numpy as np

from .detector import DEFAULT_RUNTIME_WEIGHTS, YoloDetector
from ear.zipformer import ZipformerEar

REQUEST = re.compile(r'(?:nimo,? )?(?:please )?(?:go|move) (?:there|over there)(?: please)?')


def pointing_ray(landmarks, shape):
    height, width = shape[:2]
    points = np.array([(p.x * width, p.y * height) for p in landmarks])
    wrist, knuckle, joint, tip = points[[0, 5, 6, 8]]
    base, end = joint - knuckle, tip - joint
    length = np.linalg.norm(end)
    if length < 0.025 * min(width, height) or np.dot(base, end) < 0.85 * np.linalg.norm(base) * length:
        return None
    # Require the other fingers to be folded toward the palm.
    for middle, finger_tip in [(10, 12), (14, 16), (18, 20)]:
        if np.linalg.norm(points[finger_tip] - wrist) > np.linalg.norm(points[middle] - wrist):
            return None
    return tip, end / length


def decide(text, hands, objects, shape):
    transcript = ' '.join(text.lower().split()).rstrip('.!?')
    if not REQUEST.fullmatch(transcript):
        return {'status': 'no_request'}, None
    if len(hands) != 1 or (ray := pointing_ray(hands[0].landmark, shape)) is None:
        return {'status': 'clarify', 'message': 'Please point again with one index finger.'}, None
    tip, direction = ray
    reach = math.hypot(*shape[:2])
    side = np.array([-direction[1], direction[0]]) * reach * math.tan(math.radians(5))
    far = tip + direction * reach
    cone = np.array([tip, far + side, far - side], dtype=np.float32)
    candidates = []
    for index, obj in enumerate(objects):
        x0, y0, x1, y1 = obj['box']
        # A detection covering the pointing fingertip cannot be resolved as a
        # separate destination in this single view.
        if x0 <= tip[0] <= x1 and y0 <= tip[1] <= y1:
            continue
        rect = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        if cv2.intersectConvexConvex(cone, rect)[0] > 0:
            candidates.append(index)
    overlay_ray = [tip.tolist(), far.tolist()]
    if len(candidates) == 1:
        return {'status': 'selected', 'target': objects[candidates[0]]}, overlay_ray
    message = 'Which object do you mean?' if candidates else 'Please point closer to the object.'
    return {'status': 'clarify', 'message': message, 'candidate_ids': candidates}, overlay_ray


def inspect(frame, transcript, detector, tracker):
    # Both measurements are computed from the same source frame.
    detected = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    objects = []
    for x0, y0, x1, y1, confidence, cls in detector.detect(frame, 640):
        label = detector.names[int(cls)]
        if label != 'person':
            objects.append(dict(id=len(objects), label=label, confidence=float(confidence),
                                box=[float(v) for v in (x0, y0, x1, y1)]))
    hands = detected.multi_hand_landmarks or []
    result, ray = decide(transcript, hands, objects, frame.shape)
    return dict(transcript=transcript, hands=len(hands), objects=objects, ray=ray, **result)


def annotate(frame, report):
    canvas = frame.copy()
    for obj in report['objects']:
        x0, y0, x1, y1 = np.rint(obj['box']).astype(int)
        chosen = report.get('target', {}).get('id') == obj['id']
        color = (50, 215, 50) if chosen else (100, 150, 190)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 4 if chosen else 1)
        cv2.putText(canvas, f"{obj['label']} #{obj['id']}", (x0, max(20, y0-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
    if report['ray']:
        a, b = np.rint(report['ray']).astype(int)
        cv2.line(canvas, tuple(a), tuple(b), (255, 160, 20), 2)
    cv2.putText(canvas, report.get('message', report['status']), (10, canvas.shape[0]-12),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 3)
    cv2.putText(canvas, report.get('message', report['status']), (10, canvas.shape[0]-12),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
    return canvas


def capture(camera_id, path):
    import sounddevice as sd
    camera = cv2.VideoCapture(camera_id)
    try:
        if not camera.read()[0]:
            raise ValueError('Camera unavailable')
        input('Hold your pointing pose. Press Enter, then speak for up to 3 seconds. ')
        pcm = sd.rec(48000, samplerate=16000, channels=1, dtype='int16')
        start = time.monotonic()
        while True:
            ok, frame = camera.read()
            if not ok:
                raise ValueError('Camera frame unavailable')
            if time.monotonic() - start >= 1.5:
                break
        if time.monotonic() - start >= 3:
            raise ValueError('Camera frame arrived after the recording')
        sd.wait()
        with wave.open(str(path), 'wb') as out:
            out.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            out.writeframes(pcm.astype('<i2', copy=False).tobytes())
        return frame
    finally:
        sd.stop()
        camera.release()


def main():
    import mediapipe as mp
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--camera', type=int, help='Capture one frame during a 3-second microphone recording')
    parser.add_argument('--wav', type=Path, help='PCM16 mono 16 kHz speech paired with --image')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--weights', type=Path, default=DEFAULT_RUNTIME_WEIGHTS)
    parser.add_argument('--asr-model', type=Path, default=Path('ear/models/comparison/zipformer_online_int8'))
    args = parser.parse_args()
    if bool(args.image) != bool(args.wav):
        parser.error('--image and --wav must be supplied together')
    if args.output.exists():
        parser.error('--output must be a new directory')
    with tempfile.TemporaryDirectory() as tmp:
        audio = args.wav or Path(tmp)/'request.wav'
        frame = cv2.imread(str(args.image)) if args.image else capture(args.camera, audio)
        if frame is None:
            parser.error('Unreadable image')
        ear = ZipformerEar(args.asr_model)
        try:
            heard = ear.transcribe(audio)['text']
        finally:
            ear.close()
        detector = YoloDetector(args.weights, threads=1)
        with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2) as tracker:
            report = inspect(frame, heard, detector, tracker)
        args.output.mkdir(parents=True)
        if not cv2.imwrite(str(args.output/'preview.jpg'), annotate(frame, report)):
            raise OSError('Cannot save annotated preview')
        result = json.dumps(report, indent=2)
        (args.output/'result.json').write_text(result+'\n')
        print(result)


if __name__ == '__main__':
    main()
