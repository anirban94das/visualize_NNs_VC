"""Checks milestone 1 on the real GPT-2 small: python -m unittest -v"""

import unittest

import torch

from generate import generate_steps, load_model

SENTENCES = [
    "The capital of France is",
    "My favourite food is",
    "She opened the door and",
]


class GenerateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, cls.model = load_model()

    def test_same_tokens_as_transformers_own_generate(self):
        for sentence in SENTENCES:
            with self.subTest(sentence):
                ids = self.tokenizer.encode(sentence)
                inputs = torch.tensor([ids], device=self.model.device)
                expected = self.model.generate(
                    inputs,
                    attention_mask=torch.ones_like(inputs),
                    max_new_tokens=20,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )[0, len(ids):].tolist()
                ours = [top5[0][0] for top5 in generate_steps(self.model, ids, 20)]
                self.assertEqual(ours, expected)

    def test_probabilities_match_a_separate_calculation(self):
        ids = self.tokenizer.encode(SENTENCES[0])
        top5 = next(generate_steps(self.model, ids, 1))
        with torch.inference_mode():
            scores = self.model(torch.tensor([ids], device=self.model.device)).logits[0, -1]
        by_hand = scores.double().exp() / scores.double().exp().sum()
        self.assertAlmostEqual(by_hand.sum().item(), 1.0, places=6)
        best = by_hand.sort(descending=True)
        self.assertEqual([t for t, _ in top5], best.indices[:5].tolist())
        for (_, p), q in zip(top5, best.values[:5].tolist()):
            self.assertAlmostEqual(p, q, places=5)


if __name__ == "__main__":
    unittest.main()
