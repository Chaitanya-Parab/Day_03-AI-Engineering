import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from generate import generate_text, load_checkpoint
from model import GPTConfig, MiniGPT
from tokenizer import WordTokenizer


class ScriptedMiniGPT(MiniGPT):
    def __init__(self, config: GPTConfig, token_ids: list[int]) -> None:
        super().__init__(config)
        self.token_ids = token_ids
        self.step = 0

    def next_token_probabilities(
        self, token_ids: torch.Tensor, temperature: float = 1.0
    ) -> torch.Tensor:
        next_token_id = self.token_ids[self.step]
        self.step += 1
        probabilities = torch.zeros(
            (token_ids.shape[0], self.config.vocab_size),
            device=token_ids.device,
        )
        probabilities[:, next_token_id] = 1.0
        return probabilities


class TextGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = WordTokenizer.from_text("the blue sky , !")
        self.config = GPTConfig(
            vocab_size=self.tokenizer.vocab_size,
            context_length=4,
            num_layers=1,
            dropout=0.0,
        )

    def test_generates_requested_words_and_keeps_punctuation(self) -> None:
        model = ScriptedMiniGPT(
            self.config,
            [
                self.tokenizer.token_to_id[","],
                self.tokenizer.token_to_id["blue"],
                self.tokenizer.token_to_id["!"],
                self.tokenizer.token_to_id["sky"],
            ],
        )

        result = generate_text(
            model,
            self.tokenizer,
            "the",
            num_words=2,
            temperature=0.7,
        )

        self.assertEqual(result, "the, blue! sky")

    def test_unknown_prompt_words_are_preserved_as_unk(self) -> None:
        model = ScriptedMiniGPT(
            self.config,
            [self.tokenizer.token_to_id["blue"]],
        )

        result = generate_text(
            model,
            self.tokenizer,
            "galaxy",
            num_words=1,
        )

        self.assertEqual(result, "<unk> blue")

    def test_rejects_empty_prompt_negative_word_count_and_invalid_temperature(self) -> None:
        model = MiniGPT(self.config)

        with self.assertRaisesRegex(ValueError, "Starting text"):
            generate_text(model, self.tokenizer, "  ")
        with self.assertRaises(ValueError):
            generate_text(model, self.tokenizer, "the", num_words=-1)
        with self.assertRaises(ValueError):
            generate_text(model, self.tokenizer, "the", temperature=0.0)

    def test_loads_checkpoint_and_vocabulary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "mini_gpt.pt"
            original_model = MiniGPT(self.config)
            torch.save(
                {
                    "model_state_dict": original_model.state_dict(),
                    "config": asdict(self.config),
                    "vocabulary": list(self.tokenizer.vocabulary),
                },
                checkpoint_path,
            )

            restored_model, restored_tokenizer = load_checkpoint(
                checkpoint_path,
                device="cpu",
            )

        self.assertFalse(restored_model.training)
        self.assertEqual(restored_tokenizer.vocabulary, self.tokenizer.vocabulary)


if __name__ == "__main__":
    unittest.main()
