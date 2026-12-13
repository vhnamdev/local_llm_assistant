import unittest

from inference.command_input import compact_command


class CommandInputTests(unittest.TestCase):
    def test_polite_metric_commands_preserve_exact_physical_value(self):
        cases = [
            ('Hello Nimo, could you please move forward one hundred centimeters for me?', 'move forward 100 centimeters', 'move', {'direction': 'forward', 'distance_cm': 100}),
            ('Please drive backwards half a meter, please.', 'move backward 50 centimeters', 'move', {'direction': 'backward', 'distance_cm': 50}),
            ('I would like you to go 0.2 metres forward.', 'move forward 20 centimeters', 'move', {'direction': 'forward', 'distance_cm': 20}),
            ('Nimo, please rotate to the right by ninety degrees.', 'turn right 90 degrees', 'turn', {'direction': 'right', 'angle_deg': 90}),
            ('Could you turn 45 degrees to your left for me?', 'turn left 45 degrees', 'turn', {'direction': 'left', 'angle_deg': 45}),
        ]
        for text, expected, skill, args in cases:
            with self.subTest(text=text):
                result = compact_command(text)
                self.assertEqual(result['text'], expected)
                self.assertEqual(result['expected_action'], {'skill': skill, 'args': args})
                self.assertEqual(result['original'], text)

    def test_never_extracts_unconditional_motion_from_complex_text(self):
        for text in ('do not move forward 100 centimeters',
                     "don't move forward 100 centimeters", 'never turn left 90 degrees',
                     'if the path is clear, move forward 100 centimeters',
                     'move forward 100 centimeters and then turn left 90 degrees',
                     'he said "move forward 100 centimeters"',
                     'move forward 100 centimeters, no, backward 50 centimeters',
                     'I used to move forward 100 centimeters',
                     'could you please not move forward 100 centimeters',
                     'move forward -50 centimeters', 'move forward 50',
                     'move forward 100 centimeters very very slowly'):
            with self.subTest(text=text):
                self.assertEqual(compact_command(text)['status'], 'blocked')
        self.assertEqual(compact_command('turn your camera toward the red ball and move forward 100 centimeters')['status'], 'blocked')

    def test_no_rounding_or_silent_truncation(self):
        for text in ('move forward 0.21 meters', 'move forward 500 centimeters', 'turn left 17 degrees'):
            self.assertEqual(compact_command(text)['rejection'], 'unsupported')
        for text in ('', None, 'x' * 16385):
            with self.assertRaises(ValueError):
                compact_command(text)

    def test_other_skills_keep_content_and_emergency_stop_stays_explicit(self):
        self.assertEqual(compact_command('Please find the red cup for me.')['text'], 'find the red cup')
        self.assertEqual(compact_command('Please turn your camera toward the red ball.')['text'], 'turn your camera toward the red ball')
        self.assertEqual(compact_command('Please emergency stop!')['expected_action'], {'skill': 'stop', 'args': {}})
        self.assertNotEqual(compact_command('do not stop')['text'], 'stop')
        self.assertEqual(compact_command('Please say very very good for me.')['text'], 'say very very good')


if __name__ == '__main__':
    unittest.main()
