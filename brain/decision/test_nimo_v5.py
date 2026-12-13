"""Small contract checks; run from brain: python -m unittest decision.test_nimo_v5."""
import io
import unittest
from types import SimpleNamespace

import torch

from decision.nimo_v5_model import (
    ROOT, SKILLS, CATEGORIES, ARM_IDS, ARM_CAT, REJECT_ID, DecisionModel,
    bytes_ids, features, pad, parameter_count, project_capability,
)
from decision.train_nimo_v5 import deduplicate
from decision.evaluate_nimo_v5 import guided_predict, metrics, prior, select
from data.action_codec_v3 import ActionCodec
from evaluation.action_metrics_v3 import predict
from tokenizer.bpe import load, encode


class DecisionTests(unittest.TestCase):
    def test_features_and_limits(self):
        self.assertEqual(features(' Find  the RED BALL. '), 'find the <item>.')
        self.assertEqual(features('Do not stop!'), 'do not stop!')
        for text in ('', 'x' * 257):
            with self.assertRaises(ValueError):
                bytes_ids(text)
        self.assertEqual(len(bytes_ids('x' * 256)), 256)
        with self.assertRaises(ValueError):
            deduplicate([('Find red ball', 0), ('find blue cup', 1)])

    def test_model_gradient_padding_and_roundtrip(self):
        torch.manual_seed(42)
        model = DecisionModel()
        self.assertEqual(parameter_count(model), 77736)
        ids, lengths = pad([bytes_ids('Stop!'), bytes_ids('Find the red ball.')])
        a, b = model(ids, lengths)
        (a.square().mean() + b.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        model.eval()
        with torch.no_grad():
            alone = model(ids[:1, :5], lengths[:1])
            batch = model(ids, lengths)
            for x, y in zip(alone, batch):
                torch.testing.assert_close(x[0], y[0], atol=1e-6, rtol=1e-5)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = DecisionModel().eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        for x, y in zip(batch, restored(ids, lengths)):
            torch.testing.assert_close(x, y)

    def test_capability_projection(self):
        p = torch.ones(2, len(SKILLS)) / len(SKILLS)
        q = torch.ones(2, len(CATEGORIES)) / len(CATEGORIES)
        x, y = project_capability(p, q, [True, False])
        torch.testing.assert_close(x.sum(1), torch.ones(2))
        torch.testing.assert_close(y.sum(1), torch.ones(2))
        torch.testing.assert_close(x[0], p[0])
        self.assertTrue((x[1, ARM_IDS] == 0).all())
        self.assertEqual(y[1, ARM_CAT], 0)
        self.assertGreater(x[1, REJECT_ID], p[1, REJECT_ID])
        for mode in ('category', 'skill'):
            self.assertTrue(torch.isfinite(prior(x, y, mode)).all())

    def test_fusion_changes_skill_and_preserves_grammar(self):
        merges, vocab, specials = load(ROOT / 'tokenizer/nimo_v3b_byte.json')
        codec = ActionCodec(len(vocab) + len(specials), specials['<EOS>'])

        class ToySLM(torch.nn.Module):
            config = SimpleNamespace(context_length=256)

            def forward(self, x):
                logits = torch.zeros(*x.shape, codec.vocab_size)
                logits[:, :, codec.ids['skill', 'greet']] = 2
                logits[:, :, codec.ids['skill', 'stop']] = 1
                return logits

        model = ToySLM()
        rows = [{'text': 'Stop!', 'state': {'arm_available': False},
                 'target': {'skill': 'stop', 'args': {}}}]
        p = torch.zeros(1, len(SKILLS))
        p[0, SKILLS.index('stop')] = 1
        q = torch.ones(1, len(CATEGORIES)) / len(CATEGORIES)
        base = predict(model, rows, codec, merges, specials, encode, 'cpu')
        self.assertEqual(base[0]['skill'], 'greet')
        self.assertEqual(guided_predict(model, rows, codec, merges, specials,
                                       'cpu', p, q, alpha=0), base)
        guided = guided_predict(model, rows, codec, merges, specials,
                                'cpu', p, q, alpha=2)
        self.assertEqual(guided, [rows[0]['target']])
        baseline = dict(mode='baseline', alpha=0, **metrics(rows, base, base))
        candidate = dict(mode='skill', alpha=2, **metrics(rows, guided, base))
        self.assertEqual(candidate['fixed'] - candidate['regressed'],
                         candidate['exact'] - baseline['exact'])
        self.assertEqual(select([baseline, candidate], baseline), candidate)
        tied = {**candidate, 'alpha': 1}
        self.assertEqual(select([candidate, tied], baseline), tied)
        unsafe = {**candidate, 'unavailable_arm_predictions': 1}
        self.assertEqual(select([baseline, unsafe], baseline), baseline)

    def test_checkpoint_selection_uses_full_actions_and_safety(self):
        baseline = dict(epoch=0, exact=10, macro=.8, alpha=0,
                        missed_stop=0, non_no_action_on_no_action=0,
                        unavailable_arm_predictions=0)
        early = dict(baseline, epoch=3, exact=11, alpha=.5)
        later = dict(early, epoch=9)
        self.assertEqual(select([baseline, early, later], baseline), early)
        higher_macro = dict(early, epoch=4, macro=.9)
        self.assertEqual(select([early, higher_macro], baseline), higher_macro)
        for key in ('missed_stop', 'non_no_action_on_no_action', 'unavailable_arm_predictions'):
            bad = dict(early, exact=12, **{key: 1})
            self.assertEqual(select([baseline, bad], baseline), baseline)


if __name__ == '__main__':
    unittest.main()
