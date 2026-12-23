"""Checks milestone 2 on the real GPT-2 small: python -m unittest -v"""

import unittest

import torch

from generate import generate_steps, load_model
from logit_lens import layer_guesses, watch_layers
from test_generate import SENTENCES


class LogitLensTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, cls.model = load_model()

    def watch(self):
        outputs, hooks = watch_layers(self.model)
        for hook in hooks:
            self.addCleanup(hook.remove)
        return outputs

    def test_watching_does_not_change_the_output(self):
        ids = [self.tokenizer.encode(s) for s in SENTENCES]
        without = [list(generate_steps(self.model, i, 20)) for i in ids]
        outputs = self.watch()
        watched = []
        for i in ids:
            steps = []
            for top5 in generate_steps(self.model, i, 20):
                layer_guesses(self.model, outputs)
                steps.append(top5)
            watched.append(steps)
        # Exactly equal, probabilities included.
        self.assertEqual(watched, without)

    def test_last_layer_guess_is_the_models_own_answer(self):
        outputs = self.watch()
        for sentence in SENTENCES:
            ids = self.tokenizer.encode(sentence)
            for step, top5 in enumerate(generate_steps(self.model, ids, 20), 1):
                with self.subTest(sentence, step=step):
                    token, p = layer_guesses(self.model, outputs)[-1]
                    self.assertEqual(token, top5[0][0])
                    self.assertAlmostEqual(p, top5[0][1], places=5)

    def test_every_layer_matches_a_separate_calculation(self):
        ids = self.tokenizer.encode(SENTENCES[0])
        outputs = self.watch()
        next(generate_steps(self.model, ids, 1))
        guesses = layer_guesses(self.model, outputs)
        self.assertEqual(len(guesses), 12)

        # Transformers' own record of the layers, without our hooks. It starts
        # with the input to layer 1 and has already applied ln_f to the last.
        with torch.inference_mode():
            states = self.model(
                torch.tensor([ids], device=self.model.device), output_hidden_states=True
            ).hidden_states[1:]
        ln_f = self.model.transformer.ln_f
        for number, (state, (token, p)) in enumerate(zip(states, guesses), 1):
            with self.subTest(layer=number):
                row = state[0, -1].double()
                if number < 12:
                    row = row - row.mean()
                    row = row / (row.pow(2).mean() + ln_f.eps).sqrt()
                    row = row * ln_f.weight.double() + ln_f.bias.double()
                scores = self.model.lm_head.weight.double() @ row
                by_hand = (scores - scores.max()).exp()
                by_hand = by_hand / by_hand.sum()
                self.assertEqual(token, by_hand.argmax().item())
                self.assertAlmostEqual(p, by_hand.max().item(), places=4)


if __name__ == "__main__":
    unittest.main()
