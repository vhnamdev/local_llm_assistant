"""Frozen development integrity: python -m unittest data.test_nimo_v5_development."""
import json
import unittest

from data.freeze_nimo_v5_development import OUT, family_key
from data.freeze_nimo_v42_benchmark import key
from data.generators.generate_nimo_v2 import SCHEMA
from decision.nimo_v5_model import ROOT, digest, features, requested_examples


class DevelopmentTests(unittest.TestCase):
    def test_slot_fingerprint(self):
        self.assertEqual(family_key('Locate the red ball!'), family_key('Locate the blue cup.'))
        self.assertEqual(family_key('Go forward 10 cm.'), family_key('Go backward 100 cm.'))
        self.assertNotEqual(family_key('Find the red ball.'), family_key('Remember the red ball.'))

    def test_frozen_files_and_sources_unchanged(self):
        manifest = json.loads((OUT / 'manifest.json').read_text())
        self.assertEqual(manifest['kind'], 'synthetic_development_v5_v1')
        for name, expected in manifest['files_sha256'].items():
            self.assertEqual(digest(OUT / name), expected, name)
        self.assertEqual(digest(ROOT / 'data/freeze_nimo_v5_development.py'), manifest['generator_sha256'])
        for name, expected in manifest['source_sha256'].items():
            self.assertEqual(digest(ROOT / name), expected, name)

    def test_split_pairs_and_separation(self):
        all_keys = []
        families = []
        for split in ('selection', 'diagnostic'):
            rows = [json.loads(line) for line in (OUT / f'{split}.jsonl').read_text().splitlines()]
            self.assertEqual(len(requested_examples(rows)), 81)
            self.assertEqual({r['requested_skill'] for r in rows}, set(SCHEMA))
            families.append({r['family_id'] for r in rows})
            self.assertEqual(len(families[-1]), 20)
            all_keys.append([{fn(r['text']) for r in rows}
                             for fn in (key, lambda text: key(features(text)), family_key)])
        self.assertFalse(families[0] & families[1])
        for left, right in zip(*all_keys):
            self.assertFalse(left & right)


if __name__ == '__main__':
    unittest.main()
