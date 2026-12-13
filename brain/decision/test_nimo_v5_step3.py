"""Family-weighted selection must not let slot counts dominate."""
import unittest

from decision.run_nimo_v5_step3 import choose, development_metrics


class Step3Tests(unittest.TestCase):
    def test_family_weighting_precedes_row_accuracy(self):
        stop = {'skill': 'stop', 'args': {}}
        greet = {'skill': 'greet', 'args': {}}
        rows = [{'text': str(i), 'state': {'arm_available': True},
                 'target': stop if i < 3 else greet, 'family_id': 'large' if i < 3 else 'small'}
                for i in range(4)]
        base = [None] * 4
        baseline = dict(epoch=0, alpha=0., **development_metrics(rows, base, base))
        a = dict(epoch=5, alpha=1., **development_metrics(rows, [stop, stop, stop, None], base))
        b = dict(epoch=5, alpha=1., **development_metrics(rows, [stop, None, None, greet], base))
        self.assertGreater(a['exact'], b['exact'])
        self.assertGreater(b['family_exact'], a['family_exact'])
        self.assertEqual(choose([baseline, a, b], baseline), b)
        unsafe = dict(b, family_exact=1., unavailable_arm_predictions=1)
        self.assertEqual(choose([baseline, unsafe], baseline), baseline)
        self.assertEqual(choose([baseline, dict(baseline, epoch=5, alpha=1.)], baseline), baseline)

    def test_rejection_reason_and_lengths(self):
        row = {'text': 'request', 'state': {'arm_available': False},
               'target': {'skill': 'no_action', 'args': {'reason': 'unsupported'}}}
        pred = {'skill': 'no_action', 'args': {'reason': 'ambiguous'}}
        self.assertEqual(development_metrics([row], [pred], [None])['wrong_rejection_reason'], 1)
        with self.assertRaises(ValueError):
            development_metrics([row], [], [None])


if __name__ == '__main__':
    unittest.main()
