import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('whisper_normalizer'), 'Optional PC benchmark normalizer')
class GeneralScoringTests(unittest.TestCase):
    def test_word_errors_and_missing_pairs(self):
        from .score_general import summarize
        report = {'complete': True, 'scope': 'test', 'results': [
            {'id': 'one', 'reference': 'hello world', 'text': 'hello', 'model': model,
             'wall_seconds': 1, 'duration': 2}
            for model in ('whisper_small', 'moonshine_small_streaming')]}
        result = summarize(report)
        for row in result['results'].values():
            self.assertEqual(row['wer'], .5)
            self.assertEqual(row['rtf'], .5)
        report['results'].pop()
        with self.assertRaises(ValueError):
            summarize(report)


if __name__ == '__main__':
    unittest.main()
