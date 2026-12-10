import unittest

import torch

from model import CausalSelfAttention, GPTConfig, MiniGPT


class MiniGPTTests(unittest.TestCase):
    def test_default_configuration_and_output_dimensions(self) -> None:
        config = GPTConfig(vocab_size=25)
        model = MiniGPT(config)
        token_ids = torch.randint(0, config.vocab_size, (2, 8))

        logits = model(token_ids)

        self.assertEqual(config.embedding_dim, 64)
        self.assertEqual(config.num_heads, 4)
        self.assertEqual(config.num_layers, 2)
        self.assertEqual(config.context_length, 32)
        self.assertEqual(logits.shape, (2, 8, config.vocab_size))

    def test_attention_cannot_use_future_tokens(self) -> None:
        config = GPTConfig(
            vocab_size=10,
            embedding_dim=16,
            num_heads=4,
            num_layers=1,
            context_length=4,
            dropout=0.0,
        )
        attention = CausalSelfAttention(config)
        attention.eval()
        original = torch.randn(1, 4, config.embedding_dim)
        changed_future = original.clone()
        changed_future[:, 3, :] += 100

        original_output = attention(original)
        changed_output = attention(changed_future)

        self.assertTrue(
            torch.allclose(
                original_output[:, :3, :],
                changed_output[:, :3, :],
                atol=1e-6,
            )
        )

    def test_probabilities_are_normalized(self) -> None:
        model = MiniGPT(GPTConfig(vocab_size=12, dropout=0.0))
        token_ids = torch.randint(0, 12, (2, 5))

        probabilities = model.next_token_probabilities(token_ids)

        self.assertEqual(probabilities.shape, (2, 12))
        self.assertTrue(
            torch.allclose(
                probabilities.sum(dim=-1),
                torch.ones(2),
                atol=1e-6,
            )
        )

    def test_rejects_context_longer_than_configured_limit(self) -> None:
        model = MiniGPT(
            GPTConfig(vocab_size=12, context_length=4, dropout=0.0)
        )

        with self.assertRaises(ValueError):
            model(torch.ones((1, 5), dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
