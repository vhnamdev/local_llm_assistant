import unittest
from unittest.mock import Mock

from ear.ssh_audio import AudioSession


class ShortCommandIntegrationTests(unittest.TestCase):
    def test_short_text_reaches_slm_but_original_is_kept_and_confirmation_remains(self):
        motion = Mock()
        session = AudioSession(motion=motion)
        session.planner = Mock()
        session.planner.predict.return_value = {'skill': 'move', 'args': {'direction': 'forward', 'distance_cm': 100}}
        text = 'Hello Nimo, could you please move forward one hundred centimeters for me?'
        result = session.plan(text)
        session.planner.predict.assert_called_once_with('move forward 100 centimeters', False)
        self.assertEqual(result['language_input']['original'], text)
        self.assertEqual(result['confirmation'], 'forward 100cm')
        self.assertEqual(result['status'], 'awaiting_confirmation')
        motion.request.assert_not_called()

    def test_ambiguous_or_negated_motion_does_not_load_slm_or_create_pending_motion(self):
        session = AudioSession(motion=Mock())
        for text in ('please do not move forward 100 centimeters',
                     'move forward 100 centimeters then turn right 90 degrees',
                     'if ready, turn right 90 degrees'):
            result = session.plan(text)
            self.assertEqual(result['action']['skill'], 'no_action')
            self.assertEqual(result['language_input']['status'], 'blocked')
            self.assertIsNone(session.pending)
            self.assertIsNone(session.planner)
        session.motion.request.assert_not_called()

    def test_model_cannot_change_preserved_direction_or_magnitude(self):
        for args in ({'direction': 'backward', 'distance_cm': 100},
                     {'direction': 'forward', 'distance_cm': 50}):
            session = AudioSession(motion=Mock())
            session.planner = Mock()
            session.planner.predict.return_value = {'skill': 'move', 'args': args}
            result = session.plan('please move forward one hundred centimeters')
            self.assertEqual(result['action'], {'skill': 'no_action', 'args': {'reason': 'ambiguous'}})
            self.assertEqual(result['language_input']['rejection'], 'prediction_mismatch')
            self.assertIsNone(session.pending)
            session.motion.request.assert_not_called()

    def test_unparsed_input_cannot_create_movement_even_when_model_guesses(self):
        cases = [
            ('50 centimeters', {'skill': 'move', 'args': {'direction': 'backward', 'distance_cm': 50}}),
            ('ninety degrees', {'skill': 'turn', 'args': {'direction': 'right', 'angle_deg': 90}}),
            ('not forward fifty centimeters', {'skill': 'move', 'args': {'direction': 'forward', 'distance_cm': 50}}),
            ('Sorry, back work fit is centimetres.', {'skill': 'move', 'args': {'direction': 'backward', 'distance_cm': 50}}),
            ('hello', {'skill': 'turn', 'args': {'direction': 'left', 'angle_deg': 30}}),
        ]
        for text, guessed_action in cases:
            with self.subTest(text=text):
                session = AudioSession(motion=Mock())
                session.planner = Mock()
                session.planner.predict.return_value = guessed_action
                result = session.plan(text)
                self.assertEqual(result['action'], {'skill': 'no_action', 'args': {'reason': 'ambiguous'}})
                self.assertEqual(result['language_input']['rejection'], 'unverified_motion')
                self.assertIsNone(session.pending)
                session.motion.request.assert_not_called()

    def test_rejected_fragment_invalidates_an_older_confirmation(self):
        session = AudioSession(motion=Mock())
        session.planner = Mock()
        session.planner.predict.return_value = {'skill': 'move', 'args': {'direction': 'backward', 'distance_cm': 50}}
        valid = session.plan('move backward 50 centimeters')
        rejected = session.plan('50 centimeters')
        self.assertEqual(rejected['status'], 'no_action')
        self.assertIsNone(session.pending)
        with self.assertRaises(ValueError):
            session.handle({'kind': 'confirm', 'token': valid['token'], 'confirmation': valid['confirmation']})
        session.motion.request.assert_not_called()


if __name__ == '__main__':
    unittest.main()
