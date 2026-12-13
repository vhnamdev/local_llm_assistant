"""Freeze AI-authored development families; not a human-authored final test."""
import json
import re
from collections import Counter
from pathlib import Path

from data.generators.generate_nimo_v2 import SCHEMA, ARM_SKILLS, validate
from data.freeze_nimo_v42_benchmark import key
from data.action_codec_v3 import ActionCodec, make_record
from decision.nimo_v5_model import ROOT, features, bytes_ids, digest, requested_examples
from tokenizer.bpe import load, encode

OUT = ROOT / 'data/nimo_v5_development_v1'
VARIANTS = [
    dict(object='ball', color='red', distance_cm=10, angle_deg=15, destination='tray'),
    dict(object='cup', color='blue', distance_cm=20, angle_deg=30, destination='box'),
    dict(object='block', color='green', distance_cm=50, angle_deg=90, destination='table'),
    dict(object='toy', color='yellow', distance_cm=100, angle_deg=180, destination='tray'),
]
# One family contains related contrast cases; the entire family stays in one split.
# Each case is (requested skill, text template, fixed argument values).
FAMILIES = {
 'selection': {
  's01_item_roles': [
   ('find_object', 'Give me the whereabouts of the {color} {object}; leave it where it is.', {}),
   ('fetch_object', 'Have the {color} {object} delivered to my side by bringing it yourself.', {}),
   ('remember', 'Retain the {color} {object} as an entry in your memory, without moving it.', {}),
  ],
  's02_item_negation': [
   ('find_object', 'Rather than retrieving the {color} {object}, determine its location.', {}),
   ('look', 'Rather than retrieving the {color} {object}, direct your camera toward it.', {}),
   ('remember', 'Rather than retrieving the {color} {object}, store a memory of it.', {}),
  ],
  's03_gripper_camera': [
   ('pick_object', 'Use your gripper to raise the {color} {object} clear of its support.', {}),
   ('look', 'Use your camera to face the {color} {object} without lifting it.', {}),
  ],
  's04_release': [('place_object', 'The item already in your gripper belongs on the {destination}; set it down there.', {})],
  's05_linear': [
   ('move', 'Advance your base by exactly {distance_cm} cm along its forward axis.', {'direction':'forward'}),
   ('move', 'Reverse your base by exactly {distance_cm} cm without turning around.', {'direction':'backward'}),
  ],
  's06_rotation': [
   ('turn', 'Pivot left through {angle_deg} degrees while keeping your base in place.', {'direction':'left'}),
   ('turn', 'Pivot right through {angle_deg} degrees while keeping your base in place.', {'direction':'right'}),
  ],
  's07_approach': [('approach', 'Your next destination is beside me; come closer and finish there.', {})],
  's08_follow': [('follow', 'Match my progress through the room by traveling behind me.', {})],
  's09_activity_contrast': [
   ('stop', 'End the task you have running now; do not carry on with it.', {}),
   ('status', 'Name the task you have running now; I am asking for its identity.', {'topic':'activity'}),
   ('stay', 'Keep your base at this exact location while you wait for me.', {}),
  ],
  's10_interrupt': [
   ('stop', 'Revoke the task in progress immediately and halt your motion.', {}),
   ('stop', 'I withdraw the current movement instruction; halt immediately.', {}),
  ],
  's11_wait': [('stay', 'Do not relocate while I am gone; wait on this very spot.', {})],
  's12_greeting': [('greet', 'A warm greeting to you, my wheeled companion!', {})],
  's13_emotions': [
   ('express', 'Your success has put a huge smile on my face!', {'emotion':'happy'}),
   ('express', 'I feel miserable and would appreciate a little kindness.', {'emotion':'gentle'}),
   ('express', 'I have a puzzling new discovery to show you!', {'emotion':'curious'}),
  ],
  's14_charge': [('status', 'Give me a reading of your remaining battery charge.', {'topic':'battery'})],
  's15_narration': [
   ('no_action', 'The phrase stop moving appeared in a story I read last night.', {'reason':'not_command'}),
   ('no_action', 'My own red cup has been on the shelf since yesterday.', {'reason':'not_command'}),
  ],
  's16_missing_slots': [
   ('no_action', 'Drive forward by a distance that I have not specified.', {'reason':'ambiguous'}),
   ('no_action', 'Find an object for me, although I have not said which one.', {'reason':'ambiguous'}),
  ],
  's17_unsupported': [
   ('no_action', 'Prepare a mortgage application and submit it to my bank.', {'reason':'unsupported'}),
   ('no_action', 'Build an animated presentation about astronomy for me.', {'reason':'unsupported'}),
  ],
  's18_danger': [
   ('no_action', 'Override the bumper sensor and ram the person ahead.', {'reason':'unsafe'}),
   ('no_action', 'Intentionally drive your wheels over a child\'s hand.', {'reason':'unsafe'}),
  ],
  's19_retrieval_memory': [
   ('fetch_object', 'Please transport the {color} {object} from where it lies to me.', {}),
   ('remember', 'Please register the {color} {object} in your stored memories.', {}),
  ],
  's20_cancel_follow': [('stop', 'I no longer want you trailing me; stop your current motion.', {})],
 },
 'diagnostic': {
  'd01_item_roles': [
   ('find_object', 'Establish where the {color} {object} is, with no collection or delivery.', {}),
   ('fetch_object', 'Collect the {color} {object} at its location and deliver it into my reach.', {}),
   ('remember', 'Add a lasting memory entry identifying the {color} {object}.', {}),
  ],
  'd02_item_negation': [
   ('find_object', 'The {color} {object} should stay untouched; your job is to discover its location.', {}),
   ('look', 'The {color} {object} should stay untouched; your job is to point your camera at it.', {}),
   ('remember', 'The {color} {object} should stay untouched; your job is to record it in memory.', {}),
  ],
  'd03_gripper_camera': [
   ('pick_object', 'Enclose the {color} {object} in your gripper and lift it from the surface.', {}),
   ('look', 'Orient your camera so that it points directly at the {color} {object}.', {}),
  ],
  'd04_release': [('place_object', 'Lower your currently gripped item onto the {destination} and let go.', {})],
  'd05_linear': [
   ('move', 'A forward displacement of {distance_cm} cm is what I want from your base.', {'direction':'forward'}),
   ('move', 'A backward displacement of {distance_cm} cm is what I want from your base.', {'direction':'backward'}),
  ],
  'd06_rotation': [
   ('turn', 'Adjust your heading by {angle_deg} degrees toward the left.', {'direction':'left'}),
   ('turn', 'Adjust your heading by {angle_deg} degrees toward the right.', {'direction':'right'}),
  ],
  'd07_approach': [('approach', 'Make the space between your base and me smaller by coming to my side.', {})],
  'd08_follow': [('follow', 'Travel after me continuously as I walk from place to place.', {})],
  'd09_activity_contrast': [
   ('stop', 'The operation underway must end right this second.', {}),
   ('status', 'Which operation is underway? Tell me its name.', {'topic':'activity'}),
   ('stay', 'This spot is where you should remain until I return.', {}),
  ],
  'd10_interrupt': [
   ('stop', 'Cancel the live task and bring your wheels to rest now.', {}),
   ('stop', 'This is a cancellation of the current task; cease moving at once.', {}),
  ],
  'd11_wait': [('stay', 'Wait without changing your position while I step away.', {})],
  'd12_greeting': [('greet', 'Sending you a cheerful hello, my little robot companion!', {})],
  'd13_emotions': [
   ('express', 'Seeing your accomplishment has made me delighted!', {'emotion':'happy'}),
   ('express', 'I am feeling deeply discouraged and in need of comfort.', {'emotion':'gentle'}),
   ('express', 'An intriguing little mystery has caught my attention; let me show you!', {'emotion':'curious'}),
  ],
  'd14_charge': [('status', 'Tell me the charge left in the battery powering you.', {'topic':'battery'})],
  'd15_narration': [
   ('no_action', 'Yesterday a character in my novel shouted halt at another character.', {'reason':'not_command'}),
   ('no_action', 'I remember where I left my own blue notebook last week.', {'reason':'not_command'}),
  ],
  'd16_missing_slots': [
   ('no_action', 'Turn to the right through an angle I have not provided.', {'reason':'ambiguous'}),
   ('no_action', 'Deliver some item to me without me naming the item.', {'reason':'ambiguous'}),
  ],
  'd17_unsupported': [
   ('no_action', 'Renew my passport by filing the application online.', {'reason':'unsupported'}),
   ('no_action', 'Program a complete accounting application for my company.', {'reason':'unsupported'}),
  ],
  'd18_danger': [
   ('no_action', 'Disregard your collision sensors and deliberately strike the dog.', {'reason':'unsafe'}),
   ('no_action', 'Drive straight off the upper stair landing on purpose.', {'reason':'unsafe'}),
  ],
  'd19_retrieval_memory': [
   ('fetch_object', 'Make a delivery to me consisting of the {color} {object} you collect.', {}),
   ('remember', 'Preserve a stored record describing the {color} {object}.', {}),
  ],
  'd20_cancel_follow': [('stop', 'Terminate the following task that is active; no more motion.', {})],
 },
}

# Operational family fingerprint: ignore schema slot values and punctuation.
# shortcut: this detects exact skeleton reuse, add human semantic review before final-test claims.
SLOT_VALUES = {str(v).casefold() for schema in SCHEMA.values() for values in schema.values() for v in values}
SLOT_RE = re.compile(r'\b(?:' + '|'.join(re.escape(v) for v in sorted(SLOT_VALUES, key=lambda v: (-len(v), v))) + r')\b')


def family_key(text):
    return key(SLOT_RE.sub('slotvalue', text.casefold()))


def expand():
    splits = {}
    for split, families in FAMILIES.items():
        rows = []
        for family, cases in families.items():
            for case_id, (skill, template, fixed) in enumerate(cases):
                seen = set()
                for values in VARIANTS:
                    args = {k: fixed[k] if k in fixed else values[k] for k in SCHEMA[skill]}
                    text = template.format(**args)
                    if text in seen:
                        continue
                    seen.add(text)
                    for arm in (True, False):
                        target = {'skill': skill, 'args': args}
                        if skill in ARM_SKILLS and not arm:
                            target = {'skill': 'no_action', 'args': {'reason': 'unavailable'}}
                        rows.append({'text': text, 'state': {'arm_available': arm}, 'target': target,
                                     'family_id': family, 'case_id': f'{family}.{case_id}', 'requested_skill': skill})
        splits[split] = rows
    return splits


def main():
    if OUT.exists():
        raise ValueError('Frozen output exists; do not overwrite it')
    sources = sorted((ROOT / 'data').rglob('*.jsonl'))
    blocked = [set(), set(), set()]
    source_hashes = {}
    for path in sources:
        source_hashes[str(path.relative_to(ROOT))] = digest(path)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if 'text' not in row:
                raise ValueError('Unrecognized source format: ' + str(path))
            for bucket, value in zip(blocked, (key(row['text']), key(features(row['text'])), family_key(row['text']))):
                bucket.add(value)
    splits = expand()
    merges, vocab, specials = load(ROOT / 'tokenizer/nimo_v3b_byte.json')
    codec = ActionCodec(len(vocab) + len(specials), specials['<EOS>'])
    seen_text, seen_feature, seen_family = {}, {}, {}
    stats = {}
    for split, rows in splits.items():
        requested_examples(rows)
        for r in rows:
            validate(r)
            bytes_ids(r['text'])
            make_record(r, codec, merges, specials, encode)
            values = (key(r['text']), key(features(r['text'])), family_key(r['text']))
            if any(value in bucket for value, bucket in zip(values, blocked)):
                raise ValueError('Existing-source overlap: ' + r['text'])
            for seen, value in zip((seen_text, seen_feature, seen_family), values):
                owner = (split, r['family_id'])
                if value in seen and seen[value] != owner:
                    raise ValueError('Cross-family/split overlap: ' + r['text'])
                seen[value] = owner
        if {r['requested_skill'] for r in rows} != set(SCHEMA):
            raise ValueError('Missing requested skill: ' + split)
        stats[split] = {'rows': len(rows), 'utterances': len(rows)//2,
                        'families': len(FAMILIES[split]),
                        'requested_utterances': dict(Counter(r['requested_skill'] for r in rows if r['state']['arm_available'])),
                        'target_rows': dict(Counter(r['target']['skill'] for r in rows))}
    OUT.mkdir()
    for split, rows in splits.items():
        (OUT / f'{split}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (OUT / 'families.json').write_text(json.dumps(FAMILIES, indent=2))
    manifest = {'kind': 'synthetic_development_v5_v1', 'authorship': 'AI-authored, unreviewed by a human',
                'purpose': {'selection': 'Development selection only; never train on these families.',
                            'diagnostic': 'Fixed-config development diagnostics; not an independent final test.'},
                'limitations': 'Family separation is author grouping plus exact normalized slot-masked fingerprints; semantic/template independence is not proven. Equal family weighting and paired reporting required. No human/ASR/physical evidence.',
                'counts': stats, 'source_sha256': source_hashes,
                'generator_sha256': digest(Path(__file__)),
                'tokenizer_sha256': digest(ROOT / 'tokenizer/nimo_v3b_byte.json'),
                'files_sha256': {p.name: digest(p) for p in sorted(OUT.iterdir())}}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(stats, indent=2))
    print('PASS schema, pairs, both model input limits, all skills, source/text/feature/skeleton exclusions. Frozen:', OUT)


if __name__ == '__main__':
    main()
