"""The from-scratch GPT: shapes, causality, and the two attention paths."""

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "part1_scratch_gpt"))
from model import GPT, GPTConfig  # noqa: E402


def small(**overrides) -> GPT:
    torch.manual_seed(0)
    config = dict(block_size=16, vocab_size=11, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    return GPT(GPTConfig(**(config | overrides))).eval()


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.tokens = torch.randint(0, 11, (3, 12), generator=torch.Generator().manual_seed(1))

    def test_shapes_with_and_without_targets(self):
        model = small()
        logits, loss = model(self.tokens, self.tokens)
        self.assertEqual(logits.shape, (3, 12, 11))
        self.assertEqual(loss.shape, ())
        logits, loss = model(self.tokens)
        self.assertEqual(logits.shape, (3, 1, 11))
        self.assertIsNone(loss)

    def test_a_later_token_cannot_change_an_earlier_prediction(self):
        for explicit in (False, True):
            model = small(explicit_attention=explicit)
            changed = self.tokens.clone()
            changed[:, 7] = (changed[:, 7] + 1) % 11
            before, _ = model(self.tokens, self.tokens)
            after, _ = model(changed, changed)
            torch.testing.assert_close(before[:, :7], after[:, :7])
            self.assertFalse(torch.allclose(before[:, 7:], after[:, 7:]))

    def test_explicit_and_fused_attention_agree(self):
        model = small()
        fused, _ = model(self.tokens, self.tokens)
        explicit, _ = model(self.tokens, self.tokens, store_attn=True)
        torch.testing.assert_close(fused, explicit, atol=1e-5, rtol=1e-4)
        attention = model.transformer.h[0].attn.last_attn_probs
        torch.testing.assert_close(attention.sum(-1), torch.ones(3, 2, 12))
        self.assertEqual(float(attention.triu(1).abs().max()), 0.0)

    def test_embeddings_are_tied_and_the_published_size_is_right(self):
        model = GPT(GPTConfig())
        self.assertIs(model.transformer.wte.weight, model.lm_head.weight)
        self.assertEqual(model.num_parameters(), 10_672_512)
        self.assertEqual(model.num_parameters(non_embedding=False), 10_770_816)

    def test_untrained_loss_is_near_uniform(self):
        # Not the inputs as targets: tied embeddings make a model favour its own input.
        targets = torch.randint(0, 11, self.tokens.shape, generator=torch.Generator().manual_seed(99))
        _, loss = small()(self.tokens, targets)
        self.assertAlmostEqual(loss.item(), math.log(11), delta=0.15)

    def test_generation_keeps_the_prompt_and_can_pass_the_block_size(self):
        out = small().generate(self.tokens, max_new_tokens=10, top_k=3)
        self.assertEqual(out.shape, (3, 22))
        self.assertTrue(torch.equal(out[:, :12], self.tokens))


if __name__ == "__main__":
    unittest.main()
