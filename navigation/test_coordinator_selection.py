import unittest

from .improve_coordinator import choose


class SelectionTests(unittest.TestCase):
    def test_safety_and_baseline_tie(self):
        baseline = {'successes': 50, 'collisions': 0, 'name': 'baseline'}
        tied = {**baseline, 'name': 'new'}
        unsafe = {'successes': 60, 'collisions': 1}
        regressed = {'successes': 49, 'collisions': 0}
        self.assertIs(choose([baseline, tied, unsafe, regressed]), baseline)
        better = {'successes': 51, 'collisions': 0}
        self.assertIs(choose([baseline, better]), better)


if __name__ == '__main__':
    unittest.main()
